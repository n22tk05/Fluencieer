"""Pre-meeting GitHub Issue/PR context fetcher (FR-4, Phase 5).

Egress Allowlist contract:
- Called ONLY during Pre-Meeting setup (never during an active live call).
- Connects strictly to `https://api.github.com/repos/{owner}/{repo}/issues/{number}`
  and `/comments?per_page=25` (no git diffs, <= 5s timeout).
- Optional Personal Access Token (PAT) resolved from OS Keychain (`keyring`) or
  `GITHUB_TOKEN` / `GH_TOKEN` environment variable (never logged or returned).
- Strips fenced code blocks, HTML tags/comments, raw URLs, 40-char commit SHAs,
  and bot comments so downstream TF-IDF/LLM summarization stays crisp and clean.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

from app.diagnostics import DiagnosticsBuffer
from app.runtime_log import log_event

GITHUB_API_BASE = "https://api.github.com"
GITHUB_TIMEOUT_SEC = 5.0
MAX_COMMENTS = 25
MAX_OUTPUT_CHARS = 12000

_GITHUB_PATH_RE = re.compile(
    r"^/(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/(?P<repo>[A-Za-z0-9_.-]{1,100})/(?P<kind>issues|pull)/(?P<number>[1-9]\d{0,9})/?$"
)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`\n]{1,80})`")
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_RAW_URL_RE = re.compile(r"https?://\S+")
_COMMIT_SHA_RE = re.compile(r"\b[0-9a-f]{40}\b", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class ParsedGitHubRef:
    owner: str
    repo: str
    kind: str  # "issue" | "pr"
    number: int


@dataclass(frozen=True, slots=True)
class GitHubFetchResult:
    ok: bool
    repo: str = ""
    kind: str = ""
    number: int = 0
    title: str = ""
    state: str = ""
    labels: tuple[str, ...] = ()
    comment_count: int = 0
    notes: str = ""
    latency_ms: float = 0.0
    error_code: str = ""
    message_vi: str = ""
    fallback_paste: bool = False


def resolve_github_token() -> str | None:
    """Resolve optional GitHub PAT from OS Keychain -> GITHUB_TOKEN -> GH_TOKEN."""
    try:
        import keyring

        stored = keyring.get_password("fluencieer", "github_pat")
        if stored and stored.strip():
            return stored.strip()
    except Exception:
        pass
    for env_name in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return None


def parse_github_url(url: str) -> ParsedGitHubRef | None:
    """Parse strictly `https://github.com/{owner}/{repo}/(issues|pull)/{number}`."""
    raw = url.strip()
    if not raw:
        return None
    try:
        parsed = urlparse(raw)
    except ValueError:
        return None
    if parsed.scheme != "https" or parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        return None
    match = _GITHUB_PATH_RE.fullmatch(parsed.path)
    if not match:
        return None
    owner = match.group("owner")
    repo = match.group("repo")
    if repo in {".", ".."} or ".." in repo:
        return None
    kind = "pr" if match.group("kind") == "pull" else "issue"
    return ParsedGitHubRef(
        owner=owner,
        repo=repo,
        kind=kind,
        number=int(match.group("number")),
    )


def clean_github_markdown(text: str) -> str:
    """Strip code blocks, HTML, raw URLs, and 40-char SHAs while keeping spoken-friendly prose."""
    if not text:
        return ""
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    out = _CODE_FENCE_RE.sub(" ", out)
    out = _HTML_COMMENT_RE.sub(" ", out)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _HTML_TAG_RE.sub(" ", out)
    out = _RAW_URL_RE.sub("", out)
    out = _COMMIT_SHA_RE.sub("", out)
    out = _INLINE_CODE_RE.sub(r"\1", out)
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in out.split("\n")]
    out = "\n".join(ln for ln in lines if ln)
    out = _MULTI_NEWLINE_RE.sub("\n\n", out).strip()
    return out


def _is_bot_comment(comment: dict[str, Any]) -> bool:
    user = comment.get("user")
    if not isinstance(user, dict):
        return False
    user_type = str(user.get("type") or "").strip().lower()
    login = str(user.get("login") or "").strip().lower()
    return user_type == "bot" or login.endswith("[bot]")


def _format_github_notes(
    ref: ParsedGitHubRef,
    issue_data: dict[str, Any],
    comments_data: list[dict[str, Any]],
) -> tuple[str, str, str, tuple[str, ...], int]:
    title = str(issue_data.get("title") or "").strip()
    state = str(issue_data.get("state") or "").strip()
    raw_labels = issue_data.get("labels") or []
    labels: list[str] = []
    if isinstance(raw_labels, list):
        for item in raw_labels:
            if isinstance(item, dict) and item.get("name"):
                labels.append(str(item["name"]).strip())
            elif isinstance(item, str) and item.strip():
                labels.append(item.strip())

    body = clean_github_markdown(str(issue_data.get("body") or ""))
    kind_label = "PR" if ref.kind == "pr" else "Issue"
    header = f"GitHub {kind_label} #{ref.number} ({ref.owner}/{ref.repo}): {title}"
    if state:
        header += f" [{state}]"

    sections: list[str] = [header]
    if labels:
        sections.append(f"Labels: {', '.join(labels[:10])}")
    if body:
        sections.append(f"Description:\n{body}")

    comment_lines: list[str] = []
    for comment in comments_data[:MAX_COMMENTS]:
        if not isinstance(comment, dict) or _is_bot_comment(comment):
            continue
        raw_user = comment.get("user")
        author = str(raw_user.get("login") if isinstance(raw_user, dict) else "contributor").strip() or "contributor"
        cleaned = clean_github_markdown(str(comment.get("body") or ""))
        if not cleaned:
            continue
        comment_lines.append(f"- {author}: {cleaned[:600]}")

    if comment_lines:
        sections.append("Discussion:\n" + "\n".join(comment_lines))

    full_notes = "\n\n".join(sections).strip()
    if len(full_notes) > MAX_OUTPUT_CHARS:
        full_notes = full_notes[:MAX_OUTPUT_CHARS].rstrip()
    return full_notes, title, state, tuple(labels), len(comment_lines)


def _error_for_status(status_code: int) -> tuple[str, str]:
    if status_code == 401:
        return (
            "GITHUB_UNAUTHORIZED",
            "GitHub token không hợp lệ hoặc đã hết hạn (401). Bạn có thể bấm Dán thủ công bên dưới.",
        )
    if status_code == 403:
        return (
            "GITHUB_FORBIDDEN",
            "Không có quyền truy cập repo private hoặc đã chạm giới hạn GitHub API (403). Bấm Dán thủ công để tiếp tục ngay.",
        )
    if status_code == 404:
        return (
            "GITHUB_NOT_FOUND",
            "Không tìm thấy Issue/PR (404) — có thể URL sai hoặc repo đang ở chế độ private. Bấm Dán thủ công để nhập trực tiếp.",
        )
    if status_code == 429:
        return (
            "GITHUB_RATE_LIMITED",
            "GitHub API đang giới hạn tần suất (429). Vui lòng thử lại sau hoặc bấm Dán thủ công.",
        )
    return (
        f"GITHUB_HTTP_{status_code}",
        f"GitHub trả về lỗi HTTP {status_code}. Bạn có thể bấm Dán thủ công để nhập nội dung.",
    )


class GitHubContextFetcher:
    """Fetches and sanitizes a single GitHub Issue or PR for pre-meeting context."""

    def __init__(
        self,
        diagnostics: DiagnosticsBuffer,
        *,
        client: httpx.AsyncClient | None = None,
        timeout_sec: float = GITHUB_TIMEOUT_SEC,
    ) -> None:
        self._diagnostics = diagnostics
        self._external_client = client
        self._timeout_sec = timeout_sec

    async def fetch(self, url: str, *, token: str | None = None) -> GitHubFetchResult:
        ref = parse_github_url(url)
        if ref is None:
            return GitHubFetchResult(
                ok=False,
                error_code="INVALID_GITHUB_URL",
                message_vi=(
                    "URL không hợp lệ. Vui lòng dán đúng link dạng "
                    "https://github.com/owner/repo/issues/123 hoặc /pull/45."
                ),
                fallback_paste=True,
            )

        t0 = time.perf_counter()
        auth_token = token.strip() if token and token.strip() else resolve_github_token()
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "Fluencieer-LocalServer/0.1",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"

        issue_url = f"{GITHUB_API_BASE}/repos/{ref.owner}/{ref.repo}/issues/{ref.number}"
        comments_url = f"{issue_url}/comments?per_page={MAX_COMMENTS}"

        try:
            if self._external_client is not None:
                issue_resp, comments_resp = await self._request_pair(
                    self._external_client, issue_url, comments_url, headers
                )
            else:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(self._timeout_sec),
                    follow_redirects=False,
                ) as client:
                    issue_resp, comments_resp = await self._request_pair(
                        client, issue_url, comments_url, headers
                    )
        except httpx.TimeoutException:
            self._diagnostics.record("GITHUB_FETCH_FAILED", error_code="GITHUB_TIMEOUT")
            return GitHubFetchResult(
                ok=False,
                repo=f"{ref.owner}/{ref.repo}",
                kind=ref.kind,
                number=ref.number,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_code="GITHUB_TIMEOUT",
                message_vi="Quá thời gian chờ GitHub API (5 giây). Bạn có thể bấm Dán thủ công để tiếp tục ngay.",
                fallback_paste=True,
            )
        except httpx.HTTPError:
            self._diagnostics.record("GITHUB_FETCH_FAILED", error_code="GITHUB_NETWORK_ERROR")
            return GitHubFetchResult(
                ok=False,
                repo=f"{ref.owner}/{ref.repo}",
                kind=ref.kind,
                number=ref.number,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_code="GITHUB_NETWORK_ERROR",
                message_vi="Không thể kết nối tới GitHub API. Kiểm tra mạng hoặc bấm Dán thủ công.",
                fallback_paste=True,
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if issue_resp.status_code != 200:
            code, msg = _error_for_status(issue_resp.status_code)
            self._diagnostics.record(
                "GITHUB_FETCH_FAILED",
                error_code=code,
                http_status=issue_resp.status_code,
            )
            return GitHubFetchResult(
                ok=False,
                repo=f"{ref.owner}/{ref.repo}",
                kind=ref.kind,
                number=ref.number,
                latency_ms=elapsed_ms,
                error_code=code,
                message_vi=msg,
                fallback_paste=True,
            )

        try:
            issue_data = issue_resp.json() if issue_resp.content else {}
        except (ValueError, TypeError):
            self._diagnostics.record("GITHUB_FETCH_FAILED", error_code="GITHUB_INVALID_RESPONSE")
            return GitHubFetchResult(
                ok=False,
                repo=f"{ref.owner}/{ref.repo}",
                kind=ref.kind,
                number=ref.number,
                latency_ms=elapsed_ms,
                error_code="GITHUB_INVALID_RESPONSE",
                message_vi="Phản hồi từ GitHub không đúng định dạng JSON. Bạn có thể bấm Dán thủ công.",
                fallback_paste=True,
            )

        comments_data: list[dict[str, Any]] = []
        if comments_resp is not None and comments_resp.status_code == 200 and comments_resp.content:
            try:
                raw_comments = comments_resp.json()
                if isinstance(raw_comments, list):
                    comments_data = raw_comments
            except (ValueError, TypeError):
                comments_data = []

        notes, title, state, labels, comment_count = _format_github_notes(
            ref, issue_data if isinstance(issue_data, dict) else {}, comments_data
        )
        self._diagnostics.record("GITHUB_FETCH_OK", ttft_ms=elapsed_ms)
        log_event(
            "PREP/GITHUB",
            "fetched issue/pr context",
            repo=f"{ref.owner}/{ref.repo}",
            number=ref.number,
            comments=comment_count,
            chars=len(notes),
            latency_ms=elapsed_ms,
        )
        return GitHubFetchResult(
            ok=True,
            repo=f"{ref.owner}/{ref.repo}",
            kind=ref.kind,
            number=ref.number,
            title=title,
            state=state,
            labels=labels,
            comment_count=comment_count,
            notes=notes,
            latency_ms=elapsed_ms,
        )

    async def _request_pair(
        self,
        client: httpx.AsyncClient,
        issue_url: str,
        comments_url: str,
        headers: dict[str, str],
    ) -> tuple[httpx.Response, httpx.Response | None]:
        issue_res, comments_res = await asyncio.gather(
            client.get(issue_url, headers=headers),
            client.get(comments_url, headers=headers),
            return_exceptions=True,
        )
        if isinstance(issue_res, BaseException):
            raise issue_res
        if isinstance(comments_res, BaseException):
            return issue_res, None
        return issue_res, comments_res
