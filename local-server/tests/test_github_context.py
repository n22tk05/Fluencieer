"""Unit & mock-HTTP tests for pre-meeting GitHub Issue/PR context fetcher (FR-4, Phase 5)."""

from __future__ import annotations

import json

import httpx
import pytest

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
    assert len(seen_urls) == 2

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
    status_code: int, expected_code: str
) -> None:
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
