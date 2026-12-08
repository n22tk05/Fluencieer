"""Unit & mock-HTTP tests for pre-meeting GitHub Issue/PR context fetcher (FR-4, Phase 5)."""

from __future__ import annotations

import json
import os

import httpx
import pytest

from app.config import ServerConfig
from app.diagnostics import DiagnosticsBuffer
from app.github_context import (
    GitHubContextFetcher,
    clean_github_markdown,
    parse_github_url,
)


def test_parse_github_url_strict_allowlist() -> None:
    issue = parse_github_url("https://github.com/n22tk05/Fluencieer/issues/1?foo=bar#top")
    assert issue is not None
    assert (issue.owner, issue.repo, issue.kind, issue.number) == ("n22tk05", "Fluencieer", "issue", 1)

    pr = parse_github_url("https://github.com/n22tk05/Fluencieer/pull/42/")
    assert pr is not None
    assert (pr.owner, pr.repo, pr.kind, pr.number) == ("n22tk05", "Fluencieer", "pr", 42)

    # Reject non-GitHub hosts, http://, non-issue paths, and arbitrary API URLs
    assert parse_github_url("http://github.com/n22tk05/Fluencieer/issues/1") is None
    assert parse_github_url("https://evil.example.com/n22tk05/Fluencieer/issues/1") is None
    assert parse_github_url("https://api.github.com/repos/n22tk05/Fluencieer/issues/1") is None
    assert parse_github_url("https://github.com/n22tk05/Fluencieer/commits/main") is None


def test_clean_github_markdown_strips_code_urls_shas_html() -> None:
    raw = (
        "Fixed `OAuth2` login timeout in [auth module](https://github.com/a/b/blob/main/auth.py).\n"
        "```python\nprint('should be stripped')\n```\n"
        "Commit: 0123456789abcdef0123456789abcdef01234567 <!-- hidden --> <img src='x'/>\n"
        "See https://example.com/logs/12345 for details."
    )
    cleaned = clean_github_markdown(raw)
    assert "should be stripped" not in cleaned
    assert "0123456789abcdef0123456789abcdef01234567" not in cleaned
    assert "https://example.com" not in cleaned
    assert "hidden" not in cleaned
    assert "<img" not in cleaned
    assert "OAuth2" in cleaned
    assert "auth module" in cleaned


@pytest.mark.asyncio
async def test_fetch_public_issue_filters_bots_and_formats_notes() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path.endswith("/sub_issues"):
            return httpx.Response(200, content=b"[]")
        if request.url.path.endswith("/sub_issues"):
            return httpx.Response(200, content=b"[]")
        if request.url.path.endswith("/comments"):
            assert request.url.params.get("per_page") == "25"
            payload = [
                {
                    "user": {"login": "dependabot[bot]", "type": "Bot"},
                    "body": "Automated bump message that must be ignored.",
                },
                {
                    "user": {"login": "alice", "type": "User"},
                    "body": "Confirmed latency dropped from 420ms to 180ms after warm prefill.",
                },
            ]
            return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))
        payload = {
            "title": "Add GitHub Issue/PR context fetcher",
            "state": "open",
            "labels": [{"name": "enhancement"}, {"name": "phase-5"}],
            "body": "Fetch title and comments before the meeting.\n```bash\ncurl secret\n```",
        }
        return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))

    diag = DiagnosticsBuffer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        res = await fetcher.fetch("https://github.com/n22tk05/Fluencieer/issues/1")

    assert res.ok is True
    assert res.repo == "n22tk05/Fluencieer"
    assert res.kind == "issue"
    assert res.number == 1
    assert res.comment_count == 1
    assert "Add GitHub Issue/PR context fetcher" in res.notes
    assert "alice: Confirmed latency dropped" in res.notes
    assert "dependabot" not in res.notes
    assert "curl secret" not in res.notes
    assert len(seen_urls) == 3

    print("\n================ FETCHED GITHUB ISSUE ================")
    print(f"Repo    : {res.repo}")
    print(f"Kind    : {res.kind} #{res.number} [{res.state}]")
    print(f"Title   : {res.title}")
    print(f"Labels  : {', '.join(res.labels)}")
    print(f"Comments: {res.comment_count}")
    print("------------------------------------------------------")
    print(res.notes)
    print("======================================================\n")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "expected_code"),
    [
        (401, "GITHUB_UNAUTHORIZED"),
        (403, "GITHUB_FORBIDDEN"),
        (404, "GITHUB_NOT_FOUND"),
        (429, "GITHUB_RATE_LIMITED"),
    ],
)
async def test_fetch_error_codes_return_vietnamese_fallback_paste(
    status_code: int, expected_code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.github_context.resolve_github_token", lambda: None)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, content=b'{"message": "error"}')

    diag = DiagnosticsBuffer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        res = await fetcher.fetch("https://github.com/n22tk05/private-repo/issues/9")

    assert res.ok is False
    assert res.error_code == expected_code
    assert res.fallback_paste is True
    assert "Dán thủ công" in res.message_vi


@pytest.mark.asyncio
async def test_fetch_404_with_pat_reports_repo_no_access(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.github_context.resolve_github_token", lambda: "github_pat_valid_but_wrong_scope")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, content=b'{"message": "Not Found"}')

    diag = DiagnosticsBuffer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        res = await fetcher.fetch("https://github.com/n22tk05/ProfinK/issues")

    assert res.ok is False
    assert res.error_code == "GITHUB_REPO_NO_ACCESS"
    assert "PAT" in res.message_vi
    assert "n22tk05/ProfinK" in res.message_vi
    assert res.fallback_paste is True


def test_parse_github_url_rejects_path_traversal_and_zero_number() -> None:
    assert parse_github_url("https://github.com/../user/issues/1") is None
    assert parse_github_url("https://github.com/owner/../issues/1") is None
    assert parse_github_url("https://github.com/owner/..repo/issues/1") is None
    assert parse_github_url("https://github.com/owner/repo/issues/0") is None


@pytest.mark.asyncio
async def test_fetch_handles_malformed_json_and_timeout_gracefully() -> None:
    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>captive portal</html>")

    diag = DiagnosticsBuffer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_json_handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        res = await fetcher.fetch("https://github.com/n22tk05/Fluencieer/issues/1")

    assert res.ok is False
    assert res.error_code == "GITHUB_INVALID_RESPONSE"
    assert res.fallback_paste is True

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        res2 = await fetcher.fetch("https://github.com/n22tk05/Fluencieer/issues/1")

    assert res2.ok is False
    assert res2.error_code == "GITHUB_TIMEOUT"
    assert res2.fallback_paste is True


@pytest.mark.asyncio
async def test_fetch_private_repo_issue_with_pat_header(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_pat = "github_pat_mock_private_repo_token_123456"
    seen_auth_headers: list[str | None] = []

    def private_repo_handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization")
        seen_auth_headers.append(auth)
        # GitHub returns 404 for private repos when Authorization header is missing/invalid
        if auth != f"Bearer {secret_pat}":
            return httpx.Response(404, content=b'{"message": "Not Found"}')
        if request.url.path.endswith("/sub_issues"):
            return httpx.Response(200, content=b"[]")
        if request.url.path.endswith("/comments"):
            payload = [
                {
                    "user": {"login": "teammate", "type": "User"},
                    "body": "Private repo fix verified on staging.",
                }
            ]
            return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))
        payload = {
            "title": "Private Sprint Ticket: OAuth2 refresh race",
            "state": "open",
            "labels": [{"name": "security"}, {"name": "private"}],
            "body": "Fix token refresh race condition before Friday release.",
        }
        return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))

    diag = DiagnosticsBuffer()
    url = "https://github.com/n22tk05/private-demo-repo/issues/7"

    # 1. Without PAT -> 404 + Vietnamese fallback paste guidance
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr("app.github_context.resolve_github_token", lambda: None)
    async with httpx.AsyncClient(transport=httpx.MockTransport(private_repo_handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        unauth = await fetcher.fetch(url)

    assert unauth.ok is False
    assert unauth.error_code == "GITHUB_NOT_FOUND"
    assert unauth.fallback_paste is True

    # 2. With PAT -> 200 OK, Authorization: Bearer attached, PAT never leaked into notes
    seen_auth_headers.clear()
    monkeypatch.setenv("GITHUB_TOKEN", secret_pat)
    monkeypatch.setattr("app.github_context.resolve_github_token", lambda: secret_pat)
    async with httpx.AsyncClient(transport=httpx.MockTransport(private_repo_handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        authed = await fetcher.fetch(url)

    assert authed.ok is True
    assert len(seen_auth_headers) == 3
    assert all(h == f"Bearer {secret_pat}" for h in seen_auth_headers)
    assert "Private Sprint Ticket: OAuth2 refresh race" in authed.notes
    assert "teammate: Private repo fix verified on staging." in authed.notes
    assert secret_pat not in authed.notes

    print("\n============= FETCHED PRIVATE ISSUE (MOCK) =============")
    print(f"Repo    : {authed.repo}")
    print(f"Kind    : {authed.kind} #{authed.number} [{authed.state}]")
    print(f"Title   : {authed.title}")
    print(f"Labels  : {', '.join(authed.labels)}")
    print(f"Comments: {authed.comment_count}")
    print("--------------------------------------------------------")
    print(authed.notes)
    print("========================================================\n")


@pytest.mark.asyncio
async def test_fetch_live_private_repo_issue(request: pytest.FixtureRequest) -> None:
    """Live test against one or more real private GitHub Issue/PR URLs.

    Pass `--url https://github.com/owner/repo/issues/1` (repeatable or comma-separated)
    and put `GITHUB_TOKEN=github_pat_...` in `local-server/.env` or shell env.
    """
    ServerConfig.from_env()  # Auto-loads local-server/.env (including GITHUB_TOKEN)
    from app.github_context import resolve_github_token

    tok = resolve_github_token()
    tok_hint = f"LOADED (prefix={tok[:11]}..., len={len(tok)})" if tok else "MISSING (no GITHUB_TOKEN / keyring)"
    print(f"\n[GITHUB AUTH] {tok_hint}")
    cli_urls: list[str] = list(request.config.getoption("--url") or [])
    env_raw = os.environ.get("GITHUB_TEST_PRIVATE_ISSUE_URL", "").strip()
    if env_raw:
        cli_urls.append(env_raw)

    urls = [u.strip() for item in cli_urls for u in item.split(",") if u.strip()]
    if not urls:
        pytest.skip("Pass --url https://github.com/<owner>/<repo>/issues/<n> to run live test.")

    diag = DiagnosticsBuffer()
    fetcher = GitHubContextFetcher(diag)

    for url in urls:
        res = await fetcher.fetch(url)
        print(f"\n============= LIVE PRIVATE ISSUE ({url}) =============")
        print(f"OK      : {res.ok} | Latency: {res.latency_ms} ms")
        if res.ok:
            print(f"Repo    : {res.repo}")
            print(f"Kind    : {res.kind} #{res.number} [{res.state}]")
            print(f"Title   : {res.title}")
            print(f"Labels  : {', '.join(res.labels)}")
            print(f"Comments: {res.comment_count}")
            print("------------------------------------------------------")
            print(res.notes)
        else:
            print(f"Error   : {res.error_code} — {res.message_vi}")
        print("======================================================\n")
        assert res.ok is True, f"Failed to fetch {url}: {res.error_code} ({res.message_vi})"


@pytest.mark.asyncio
async def test_fetch_repo_issues_list_url_fetches_all() -> None:
    def list_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/n22tk05/private-demo-repo/issues"
        assert request.url.params.get("state") == "all"
        payload = [
            {
                "number": 1,
                "title": "Add GitHub Issue fetcher",
                "state": "open",
                "labels": [{"name": "enhancement"}],
                "body": "Fetch all issues from the repo issues URL.",
            },
            {
                "number": 2,
                "title": "Add BYOK Gemini key UI",
                "state": "open",
                "labels": [{"name": "phase-6"}],
                "body": "Allow storing Gemini API key in Windows Credential Manager.",
            },
            {
                "number": 3,
                "title": "Some PR that should be excluded from /issues list",
                "state": "open",
                "pull_request": {"url": "https://api.github.com/repos/n22tk05/private-demo-repo/pulls/3"},
                "body": "PR body",
            },
        ]
        return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))

    diag = DiagnosticsBuffer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(list_handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        res = await fetcher.fetch("https://github.com/n22tk05/private-demo-repo/issues")

    assert res.ok is True
    assert res.kind == "issues_list"
    assert res.issue_count == 2
    assert "#1 [open] Add GitHub Issue fetcher" in res.notes
    assert "#2 [open] Add BYOK Gemini key UI" in res.notes
    assert "Some PR that should be excluded" not in res.notes


@pytest.mark.asyncio
async def test_live_fluencieer_issues_context_hints(request: pytest.FixtureRequest) -> None:
    """Fetch real issues from n22tk05/Fluencieer (or --url) and print simulated opponent subtitles with matched context tags."""
    from app.context_manager import ContextManager

    ServerConfig.from_env()
    cli_urls: list[str] = list(request.config.getoption("--url") or [])
    target_url = cli_urls[0].strip() if cli_urls else "https://github.com/n22tk05/Fluencieer/issues"

    diag = DiagnosticsBuffer()
    fetcher = GitHubContextFetcher(diag)
    res = await fetcher.fetch(target_url)

    print(f"\n================ FETCHED REPO ISSUES ({target_url}) ================")
    print(f"OK: {res.ok} | Issues: {res.issue_count} | Latency: {res.latency_ms} ms")
    assert res.ok is True, f"Failed to fetch {target_url}: {res.error_code} ({res.message_vi})"

    cm = ContextManager()
    chunks = cm.ingest_document(res.notes)
    print(f"Indexed chunks: {chunks}\n")

    sample_opponent_questions = [
        "Can we talk about the GitHub issue fetcher we planned for pre-meeting prep?",
        "What about the repetition bug when there are no meeting notes?",
        "How is the 60-minute Dual-Socket soak test going on Google Meet?",
        "Do we still need the BYOK Gemini API key UI in the Side Panel?",
        "By the way, did you have lunch yet?",
    ]

    print("================ SIMULATED OPPONENT SUBTITLES + CONTEXT TAG ================")
    matched_any = False
    for q in sample_opponent_questions:
        hints = cm.retrieve_context_hints(q, max_hints=2)
        if hints:
            matched_any = True
            tag_str = " ".join(f"({h['label']})" for h in hints)
            print(f"[ĐỐI PHƯƠNG] {q} {tag_str}")
            print(f"             └─ Chi tiết: {hints[0]['snippet']}")
        else:
            print(f"[ĐỐI PHƯƠNG] {q}  (không có ngữ cảnh khớp)")
    print("============================================================================\n")
    assert matched_any is True
