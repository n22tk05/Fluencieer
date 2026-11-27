"""Unit tests for resumable SHA-256 AssetDownloader (§5.4)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest

from app.config import ServerConfig
from app.diagnostics import DiagnosticsBuffer
from app.downloader import (
    AssetDownloader,
    AssetManifest,
    AssetSpec,
    ChecksumMismatchError,
    DownloadProgress,
)


@pytest.mark.asyncio
async def test_resumable_range_download_and_atomic_replace(tmp_path: Path) -> None:
    payload = b"Fluencieer-Model-Chunk-" * 4096
    expected_sha = hashlib.sha256(payload).hexdigest()

    spec = AssetSpec(
        id="test-model",
        group="llm",
        target_root="models",
        relative_path="test.gguf",
        url="https://example.invalid/test.gguf",
        size_bytes=len(payload),
        sha256=expected_sha,
    )
    manifest = AssetManifest(schema_version=1, updated_at="2026-11-27", assets=[spec])
    cfg = ServerConfig(bin_dir=tmp_path / "bin", model_dir=tmp_path / "models")
    diag = DiagnosticsBuffer()

    # Pre-seed an interrupted .part file with the first 1024 bytes
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    part_path = models_dir / "test.gguf.part"
    part_path.write_bytes(payload[:1024])

    seen_ranges: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("Range")
        seen_ranges.append(rng)
        assert rng == "bytes=1024-"
        return httpx.Response(206, content=payload[1024:])

    events: list[DownloadProgress] = []

    async def on_progress(ev: DownloadProgress) -> None:
        events.append(ev)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        dl = AssetDownloader(cfg, diag, manifest=manifest, client=client)
        final_path = await dl.ensure_asset(spec, on_progress=on_progress)

    assert seen_ranges == ["bytes=1024-"]
    assert final_path.is_file()
    assert final_path.read_bytes() == payload
    assert not part_path.exists()
    assert any(ev.status == "downloading" and ev.resumed_from_bytes == 1024 for ev in events)
    assert events[-1].status == "completed"


@pytest.mark.asyncio
async def test_corrupted_sha256_is_rejected_and_part_deleted(tmp_path: Path) -> None:
    good_payload = b"authentic-weights" * 100
    bad_payload = b"corrupted-weights" * 100
    expected_sha = hashlib.sha256(good_payload).hexdigest()

    spec = AssetSpec(
        id="corrupt-model",
        group="llm",
        target_root="models",
        relative_path="corrupt.gguf",
        url="https://example.invalid/corrupt.gguf",
        size_bytes=len(good_payload),
        sha256=expected_sha,
    )
    manifest = AssetManifest(schema_version=1, updated_at="2026-11-27", assets=[spec])
    cfg = ServerConfig(bin_dir=tmp_path / "bin", model_dir=tmp_path / "models")
    diag = DiagnosticsBuffer()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=bad_payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        dl = AssetDownloader(cfg, diag, manifest=manifest, client=client)
        with pytest.raises(ChecksumMismatchError):
            await dl.ensure_asset(spec)

    assert not (tmp_path / "models" / "corrupt.gguf").exists()
    assert not (tmp_path / "models" / "corrupt.gguf.part").exists()
    assert diag.summary()["counters"].get("ERR:SHA256_MISMATCH") == 1
