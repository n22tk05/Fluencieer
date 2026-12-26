"""Resumable HTTP Range asset downloader with mandatory SHA-256 verification (§5.4).

Features:
- Streams to `<dest>.part` via `httpx.AsyncClient`
- Resumes interrupted downloads using `Range: bytes=<offset>-`
- Verifies incremental `hashlib.sha256` against pinned 64-hex digest in `model_manifest.json`
- Deletes corrupted `.part` files and raises `ChecksumMismatchError` on mismatch
- Atomic `os.replace()` on success + Zip-Slip-safe archive extraction for runtime bundles
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, Field, field_validator

from app.core.config import ServerConfig
from app.core.diagnostics import DiagnosticsBuffer

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CHUNK_SIZE = 256 * 1024  # 256 KiB streaming chunks


class ChecksumMismatchError(RuntimeError):
    """Raised when a downloaded file's SHA-256 does not match the pinned manifest digest."""


class ManifestValidationError(ValueError):
    """Raised when a manifest entry lacks a valid 64-hex SHA-256 digest or safe path."""


class AssetSpec(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    group: Literal["runtime", "llm", "translator"]
    target_root: Literal["bin", "models"]
    relative_path: str = Field(min_length=1)
    url: str = Field(min_length=8)
    size_bytes: int = Field(ge=1)
    sha256: str = Field(min_length=1)
    extract_to: str | None = None
    required_file: str | None = None

    @field_validator("url")
    @classmethod
    def _require_https(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("Asset download URL must use https://")
        return value


class AssetManifest(BaseModel):
    schema_version: int
    updated_at: str
    assets: list[AssetSpec]

    @classmethod
    def from_file(cls, path: Path) -> "AssetManifest":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    asset_id: str
    downloaded_bytes: int
    total_bytes: int
    resumed_from_bytes: int
    status: Literal["verified_existing", "downloading", "verifying", "extracting", "completed"]


ProgressCallback = Callable[[DownloadProgress], Awaitable[None]]


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file using streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_sha256_hex(digest: str, asset_id: str) -> str:
    lowered = digest.strip().lower()
    if not _SHA256_RE.fullmatch(lowered):
        raise ManifestValidationError(
            f"Asset {asset_id!r} does not have a valid pinned 64-hex SHA-256 digest"
        )
    return lowered


def _safe_resolve_under(base_dir: Path, relative_path: str) -> Path:
    base_resolved = base_dir.resolve()
    target = (base_resolved / relative_path).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise ManifestValidationError(
            f"Path traversal detected for relative_path={relative_path!r}"
        ) from exc
    return target


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract zip archive via staging directory while rejecting any Zip-Slip entries."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".extract_", dir=str(dest_resolved)))
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                member_dest = (staging_dir / member.filename).resolve()
                try:
                    member_dest.relative_to(staging_dir.resolve())
                except ValueError as exc:
                    raise ManifestValidationError(
                        f"Zip-Slip entry rejected: {member.filename!r}"
                    ) from exc
            zf.extractall(staging_dir)

        for item in staging_dir.rglob("*"):
            rel = item.relative_to(staging_dir)
            final_item = (dest_resolved / rel).resolve()
            if item.is_dir():
                final_item.mkdir(parents=True, exist_ok=True)
            else:
                final_item.parent.mkdir(parents=True, exist_ok=True)
                os.replace(item, final_item)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _hash_prefix_file(path: Path) -> hashlib._Hash:
    hasher = hashlib.sha256()
    with path.open("rb") as prev:
        while prev_chunk := prev.read(CHUNK_SIZE):
            hasher.update(prev_chunk)
    return hasher


class AssetDownloader:
    """Downloads and verifies first-run runtime & model assets against `model_manifest.json`."""

    def __init__(
        self,
        config: ServerConfig,
        diagnostics: DiagnosticsBuffer,
        *,
        manifest: AssetManifest | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._diagnostics = diagnostics
        self._manifest = manifest or AssetManifest.from_file(config.manifest_path)
        self._external_client = client

    def _target_root(self, spec: AssetSpec) -> Path:
        return self._config.bin_dir if spec.target_root == "bin" else self._config.model_dir

    def target_path(self, spec: AssetSpec) -> Path:
        return _safe_resolve_under(self._target_root(spec), spec.relative_path)

    def is_asset_present(self, spec: AssetSpec) -> bool:
        """Check whether an asset is already installed (e.g., dev `sandbox-test/` or unpacked)."""
        root = self._target_root(spec)
        if spec.required_file:
            req = _safe_resolve_under(root, spec.required_file)
            if req.is_file():
                return True
        dest = self.target_path(spec)
        return dest.is_file()

    def missing_assets(self) -> list[AssetSpec]:
        return [spec for spec in self._manifest.assets if not self.is_asset_present(spec)]

    async def ensure_asset(
        self,
        spec: AssetSpec,
        *,
        on_progress: ProgressCallback | None = None,
        verify_existing: bool = True,
    ) -> Path:
        """Ensure a single asset exists locally and matches its pinned SHA-256."""
        root = self._target_root(spec)
        root.mkdir(parents=True, exist_ok=True)

        # If archive-based asset already has its extracted required_file (e.g. dev sandbox-test)
        if spec.required_file:
            req = _safe_resolve_under(root, spec.required_file)
            if req.is_file():
                if on_progress is not None:
                    await on_progress(
                        DownloadProgress(
                            asset_id=spec.id,
                            downloaded_bytes=spec.size_bytes,
                            total_bytes=spec.size_bytes,
                            resumed_from_bytes=spec.size_bytes,
                            status="verified_existing",
                        )
                    )
                return req

        expected_sha = _validate_sha256_hex(spec.sha256, spec.id)
        dest = self.target_path(spec)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if dest.is_file():
            existing_ok = (not verify_existing) or (
                await asyncio.to_thread(compute_sha256, dest) == expected_sha
            )
            if existing_ok:
                if on_progress is not None:
                    await on_progress(
                        DownloadProgress(
                            asset_id=spec.id,
                            downloaded_bytes=dest.stat().st_size,
                            total_bytes=spec.size_bytes,
                            resumed_from_bytes=dest.stat().st_size,
                            status="verified_existing",
                        )
                    )
                return dest
            # Existing final file is corrupted; remove and re-download
            dest.unlink()

        part_path = dest.with_name(dest.name + ".part")
        if self._external_client is not None:
            await self._download_resumable(
                self._external_client, spec, expected_sha, part_path, dest, on_progress
            )
        else:
            async with httpx.AsyncClient(
                follow_redirects=True,
                timeout=httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=10.0),
            ) as client:
                await self._download_resumable(
                    client, spec, expected_sha, part_path, dest, on_progress
                )

        if spec.extract_to is not None:
            if on_progress is not None:
                await on_progress(
                    DownloadProgress(
                        asset_id=spec.id,
                        downloaded_bytes=spec.size_bytes,
                        total_bytes=spec.size_bytes,
                        resumed_from_bytes=0,
                        status="extracting",
                    )
                )
            extract_dir = _safe_resolve_under(root, spec.extract_to)
            await asyncio.to_thread(_safe_extract_zip, dest, extract_dir)
            dest.unlink(missing_ok=True)
            if spec.required_file:
                final_ref = _safe_resolve_under(root, spec.required_file)
                if not final_ref.is_file():
                    raise FileNotFoundError(
                        f"Extracted archive for {spec.id!r} missing required file {spec.required_file!r}"
                    )
                dest = final_ref

        if on_progress is not None:
            await on_progress(
                DownloadProgress(
                    asset_id=spec.id,
                    downloaded_bytes=spec.size_bytes,
                    total_bytes=spec.size_bytes,
                    resumed_from_bytes=0,
                    status="completed",
                )
            )
        return dest

    async def _download_resumable(
        self,
        client: httpx.AsyncClient,
        spec: AssetSpec,
        expected_sha: str,
        part_path: Path,
        dest_path: Path,
        on_progress: ProgressCallback | None,
    ) -> None:
        existing_size = part_path.stat().st_size if part_path.is_file() else 0
        headers: dict[str, str] = {}
        if existing_size > 0:
            headers["Range"] = f"bytes={existing_size}-"

        async with client.stream("GET", spec.url, headers=headers) as resp:
            if resp.status_code == 416 and existing_size > 0:
                # Server says existing .part is already >= full file; verify hash directly
                actual_sha = await asyncio.to_thread(compute_sha256, part_path)
                if actual_sha == expected_sha:
                    os.replace(part_path, dest_path)
                    self._diagnostics.record(
                        "ASSET_DOWNLOAD_COMPLETE",
                        download_mb=round(existing_size / (1024 * 1024), 2),
                    )
                    return
                part_path.unlink(missing_ok=True)
                self._diagnostics.record(
                    "ASSET_CHECKSUM_FAILED", error_code="SHA256_MISMATCH", http_status=416
                )
                raise ChecksumMismatchError(
                    f"Corrupted partial file for {spec.id!r}: expected {expected_sha}, got {actual_sha}"
                )

            resp.raise_for_status()

            content_range = resp.headers.get("Content-Range", "")
            range_matches = (
                not content_range
                or content_range.startswith(f"bytes {existing_size}-")
            )
            if resp.status_code == 206 and existing_size > 0 and range_matches:
                resumed_from = existing_size
                mode = "ab"
                hasher = await asyncio.to_thread(_hash_prefix_file, part_path)
                downloaded = existing_size
            else:
                # Server ignored Range, returned 200 OK, or returned mismatched Content-Range
                resumed_from = 0
                mode = "wb"
                hasher = hashlib.sha256()
                downloaded = 0

            with part_path.open(mode) as out_fh:
                async for chunk in resp.aiter_bytes(chunk_size=CHUNK_SIZE):
                    if not chunk:
                        continue
                    out_fh.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if on_progress is not None:
                        await on_progress(
                            DownloadProgress(
                                asset_id=spec.id,
                                downloaded_bytes=downloaded,
                                total_bytes=spec.size_bytes,
                                resumed_from_bytes=resumed_from,
                                status="downloading",
                            )
                        )

        if on_progress is not None:
            await on_progress(
                DownloadProgress(
                    asset_id=spec.id,
                    downloaded_bytes=downloaded,
                    total_bytes=spec.size_bytes,
                    resumed_from_bytes=resumed_from,
                    status="verifying",
                )
            )

        actual_sha = hasher.hexdigest()
        if actual_sha != expected_sha:
            part_path.unlink(missing_ok=True)
            self._diagnostics.record(
                "ASSET_CHECKSUM_FAILED",
                error_code="SHA256_MISMATCH",
            )
            raise ChecksumMismatchError(
                f"SHA-256 mismatch for {spec.id!r}: expected {expected_sha}, got {actual_sha}"
            )

        os.replace(part_path, dest_path)
        self._diagnostics.record(
            "ASSET_DOWNLOAD_COMPLETE",
            download_mb=round(downloaded / (1024 * 1024), 2),
        )

    async def ensure_all(
        self,
        *,
        on_progress: ProgressCallback | None = None,
        verify_existing: bool = True,
    ) -> dict[str, Path]:
        """Ensure every asset in the manifest is present and SHA-256 verified."""
        resolved: dict[str, Path] = {}
        for spec in self._manifest.assets:
            resolved[spec.id] = await self.ensure_asset(
                spec,
                on_progress=on_progress,
                verify_existing=verify_existing,
            )
        return resolved
