"""Unit & mock-HTTP tests for pre-meeting GitHub Issue/PR context fetcher (FR-4, Phase 5)."""

from __future__ import annotations

from datetime import date
import json
import os

import httpx

from _runner import SkipTest, live_test, patch_attr, patch_env, run_file

import app.knowledge.github_context as github_context_mod
from app.core.config import ServerConfig
from app.core.diagnostics import DiagnosticsBuffer
from app.knowledge.github_context import (
    GitHubContextFetcher,
    clean_github_markdown,
    merge_github_notes,
    parse_github_url,
)


def test_parse_github_url_strict_allowlist() -> None:
    issue = parse_github_url("https://github.com/n22tk05/Fluencieer/issues/1?foo=bar#top")
    assert issue is not None
    assert (issue.owner, issue.repo, issue.kind, issue.number) == ("n22tk05", "Fluencieer", "issue", 1)

    pr = parse_github_url("https://github.com/n22tk05/Fluencieer/pull/42/")
    assert pr is not None
    assert (pr.owner, pr.repo, pr.kind, pr.number) == ("n22tk05", "Fluencieer", "pr", 42)

    commits = parse_github_url("https://github.com/n22tk05/Fluencieer/commits/main")
    assert commits is not None
    assert (commits.owner, commits.repo, commits.kind, commits.branch) == (
        "n22tk05",
        "Fluencieer",
        "commits_list",
        "main",
    )

    overview = parse_github_url("https://github.com/n22tk05/Fluencieer")
    assert overview is not None
    assert (overview.owner, overview.repo, overview.kind) == ("n22tk05", "Fluencieer", "repo_overview")

    # Reject non-GitHub hosts, http://, non-supported paths, and arbitrary API URLs
    assert parse_github_url("http://github.com/n22tk05/Fluencieer/issues/1") is None
    assert parse_github_url("https://evil.example.com/n22tk05/Fluencieer/issues/1") is None
    assert parse_github_url("https://api.github.com/repos/n22tk05/Fluencieer/issues/1") is None
    assert parse_github_url("https://github.com/n22tk05/Fluencieer/settings") is None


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

    # Comparison operators (`<=`, `<`, `>=`) must NEVER be eaten as HTML tags!
    metrics = "Confirm GPU VRAM <= 1.8 GB, Host RAM <= 2.4 GB, content script CPU < 5%, and Meet 720p >= 24 fps."
    cleaned_metrics = clean_github_markdown(metrics)
    assert "<= 1.8 GB" in cleaned_metrics
    assert "<= 2.4 GB" in cleaned_metrics
    assert "< 5%" in cleaned_metrics
    assert ">= 24 fps" in cleaned_metrics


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


async def test_fetch_error_codes_return_vietnamese_fallback_paste() -> None:
    cases = [
        (401, "GITHUB_UNAUTHORIZED"),
        (403, "GITHUB_FORBIDDEN"),
        (404, "GITHUB_NOT_FOUND"),
        (429, "GITHUB_RATE_LIMITED"),
    ]
    with patch_attr(github_context_mod, "resolve_github_token", lambda: None):
        for status_code, expected_code in cases:
            def handler(_request: httpx.Request, code: int = status_code) -> httpx.Response:
                return httpx.Response(code, content=b'{"message": "error"}')

            diag = DiagnosticsBuffer()
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                fetcher = GitHubContextFetcher(diag, client=client)
                res = await fetcher.fetch("https://github.com/n22tk05/private-repo/issues/9")

            assert res.ok is False
            assert res.error_code == expected_code
            assert res.fallback_paste is True
            assert "Dán thủ công" in res.message_vi


async def test_fetch_404_with_pat_reports_repo_no_access() -> None:
    with patch_attr(
        github_context_mod, "resolve_github_token", lambda: "github_pat_valid_but_wrong_scope"
    ):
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


async def test_fetch_private_repo_issue_with_pat_header() -> None:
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
    with (
        patch_env("GITHUB_TOKEN", None),
        patch_env("GH_TOKEN", None),
        patch_attr(github_context_mod, "resolve_github_token", lambda: None),
    ):
        async with httpx.AsyncClient(transport=httpx.MockTransport(private_repo_handler)) as client:
            fetcher = GitHubContextFetcher(diag, client=client)
            unauth = await fetcher.fetch(url)

    assert unauth.ok is False
    assert unauth.error_code == "GITHUB_NOT_FOUND"
    assert unauth.fallback_paste is True

    # 2. With PAT -> 200 OK, Authorization: Bearer attached, PAT never leaked into notes
    seen_auth_headers.clear()
    with (
        patch_env("GITHUB_TOKEN", secret_pat),
        patch_attr(github_context_mod, "resolve_github_token", lambda: secret_pat),
    ):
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


@live_test
async def test_fetch_live_private_repo_issue(urls: list[str] | None = None) -> None:
    """Live test against one or more real private GitHub Issue/PR URLs.

    Pass `--url https://github.com/owner/repo/issues/1` (repeatable or comma-separated)
    and put `GITHUB_TOKEN=github_pat_...` in `local-server/.env` or shell env.
    """
    ServerConfig.from_env()  # Auto-loads local-server/.env (including GITHUB_TOKEN)
    from app.knowledge.github_context import resolve_github_token

    tok = resolve_github_token()
    tok_hint = f"LOADED (prefix={tok[:11]}..., len={len(tok)})" if tok else "MISSING (no GITHUB_TOKEN / keyring)"
    print(f"\n[GITHUB AUTH] {tok_hint}")
    cli_urls: list[str] = list(urls or [])
    env_raw = os.environ.get("GITHUB_TEST_PRIVATE_ISSUE_URL", "").strip()
    if env_raw:
        cli_urls.append(env_raw)

    resolved_urls = [u.strip() for item in cli_urls for u in item.split(",") if u.strip()]
    if not resolved_urls:
        raise SkipTest("Pass --url https://github.com/<owner>/<repo>/issues/<n> to run live test.")

    diag = DiagnosticsBuffer()
    fetcher = GitHubContextFetcher(diag)

    for url in resolved_urls:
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


async def test_fetch_github_issues_list_includes_relative_timestamps() -> None:
    def dated_handler(_request: httpx.Request) -> httpx.Response:
        payload = [
            {
                "number": 4,
                "title": "perf(phase-6): 60-minute soak test",
                "state": "open",
                "user": {"login": "n22tk05"},
                "assignees": [{"login": "dev1"}],
                "milestone": {"title": "M2"},
                "created_at": "2026-12-10T09:00:00Z",
                "updated_at": "2026-12-13T18:10:00Z",
                "labels": [{"name": "enhancement"}],
                "body": "Verify 60-minute WSS rotation.",
            },
            {
                "number": 3,
                "title": "fix(branching): prevent repetition",
                "state": "closed",
                "created_at": "2026-12-01T09:00:00Z",
                "updated_at": "2026-12-05T11:30:00Z",
                "closed_at": "2026-12-05T11:30:00Z",
                "labels": [{"name": "bug"}],
                "body": "Enable repeat_penalty.",
            },
            {
                "number": 5,
                "title": "docs(plan): sync status",
                "state": "open",
                "updated_at": "2026-12-14T08:00:00Z",
                "labels": [],
                "body": "Updated today.",
            },
        ]
        return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))

    diag = DiagnosticsBuffer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(dated_handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        res = await fetcher.fetch(
            "https://github.com/n22tk05/Fluencieer/issues",
            today=date(2026, 12, 14),
        )

    assert res.ok is True
    assert "updated 2026-12-13 (yesterday)" in res.notes
    assert "created 2026-12-10 (4 days ago, this week)" in res.notes
    assert "author=@n22tk05" in res.notes
    assert "assignees=@dev1" in res.notes
    assert "milestone=M2" in res.notes
    assert "closed 2026-12-05 (9 days ago, last week)" in res.notes
    assert "updated 2026-12-14 (today)" in res.notes
    print("\n============= FORMATTED ISSUES WITH TIMESTAMPS & METADATA (MOCK) =============")
    print(res.notes)
    print("==============================================================================\n")


def test_merge_github_notes_replaces_stale_same_repo_block_and_keeps_manual_notes() -> None:
    stale = (
        "My custom meeting intro.\n\n"
        "GitHub Issues (n22tk05/Fluencieer) — 6 mục\n\n"
        "### #6 [open] old snapshot\nOld body"
    )
    fresh = (
        "GitHub Issues (n22tk05/Fluencieer) — 7 mục\n\n"
        "### #7 [open] fix(voice): delay | updated 2026-12-14 (today)\n"
        "### #6 [open] new snapshot"
    )
    merged = merge_github_notes(stale, fresh, "n22tk05/Fluencieer")
    assert "My custom meeting intro." in merged
    assert "6 mục" not in merged
    assert merged.count("GitHub Issues (n22tk05/Fluencieer)") == 1
    assert "#7 [open] fix(voice): delay" in merged

    # Repeated re-fetch never stacks duplicates
    merged2 = merge_github_notes(merged, fresh, "n22tk05/Fluencieer")
    assert merged2.count("GitHub Issues (n22tk05/Fluencieer)") == 1


async def test_fetch_recent_10_commits_filters_merges_and_groups_by_date() -> None:
    def commits_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/n22tk05/Fluencieer/commits"
        payload = [
            {
                "commit": {
                    "message": "Merge pull request #9 from feature/test",
                    "author": {"name": "dev", "date": "2026-12-14T12:00:00Z"},
                },
                "author": {"login": "n22tk05"},
            },
            {
                "commit": {
                    "message": "feat(context): add temporal awareness and 950-token kv pinning\n\nDetails...",
                    "author": {"name": "dev", "date": "2026-12-14T10:00:00Z"},
                },
                "author": {"login": "n22tk05"},
            },
            {
                "commit": {
                    "message": "feat(rag): add local CPU semantic embeddings (fastembed)",
                    "author": {"name": "dev", "date": "2026-12-13T18:00:00Z"},
                },
                "author": {"login": "n22tk05"},
            },
        ]
        # Add 10 older commits to verify cap at 10
        for i in range(10):
            payload.append(
                {
                    "commit": {
                        "message": f"fix(core): older patch #{i + 1}",
                        "author": {"name": "dev", "date": "2026-12-05T09:00:00Z"},
                    },
                    "author": {"login": "n22tk05"},
                }
            )
        return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))

    diag = DiagnosticsBuffer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(commits_handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        res = await fetcher.fetch(
            "https://github.com/n22tk05/Fluencieer/commits",
            today=date(2026, 12, 14),
        )

    assert res.ok is True
    assert res.kind == "commits_list"
    assert res.issue_count == 10
    assert "Merge pull request" not in res.notes
    assert "### Commits 2026-12-14 (today)" in res.notes
    assert "### Commits 2026-12-13 (yesterday)" in res.notes
    assert "### Commits 2026-12-05 (9 days ago, last week)" in res.notes
    assert "add temporal awareness" in res.notes
    print("\n============= FORMATTED 10 RECENT COMMITS (MOCK) =============")
    print(res.notes)
    print("==============================================================\n")


async def test_fetch_repo_overview_combines_issues_and_commits() -> None:
    def overview_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/commits"):
            payload = [
                {
                    "commit": {
                        "message": "feat(context): add temporal awareness",
                        "author": {"name": "dev", "date": "2026-12-14T10:00:00Z"},
                    },
                    "author": {"login": "n22tk05"},
                }
            ]
            return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))
        payload = [
            {
                "number": 7,
                "title": "fix(voice): delay",
                "state": "open",
                "updated_at": "2026-12-14T08:00:00Z",
                "labels": [],
                "body": "Fix voice delay.",
            }
        ]
        return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))

    diag = DiagnosticsBuffer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(overview_handler)) as client:
        fetcher = GitHubContextFetcher(diag, client=client)
        res = await fetcher.fetch(
            "https://github.com/n22tk05/Fluencieer",
            today=date(2026, 12, 14),
        )

    assert res.ok is True
    assert res.kind == "repo_overview"
    assert res.issue_count == 1
    assert res.comment_count == 1
    assert "GitHub Repo Overview (n22tk05/Fluencieer)" in res.notes
    assert "### Commits 2026-12-14 (today)" in res.notes
    assert "### #7 [open] fix(voice): delay" in res.notes


@live_test
async def test_live_fluencieer_issues_context_hints(urls: list[str] | None = None) -> None:
    """Fetch full live GitHub issues/PR (with all timestamps, metadata, comments, sub-issues),
    print everything clearly, and test temporal + semantic context hints."""
    from app.memory.context_manager import ContextManager

    ServerConfig.from_env()
    cli_urls: list[str] = list(urls or [])
    target_url = cli_urls[0].strip() if cli_urls else "https://github.com/n22tk05/Fluencieer/issues"

    diag = DiagnosticsBuffer()
    fetcher = GitHubContextFetcher(diag)
    res = await fetcher.fetch(target_url)

    print(f"\n================ FETCHED FULL GITHUB CONTEXT ({target_url}) ================")
    print(f"OK      : {res.ok} | Latency: {res.latency_ms} ms")
    print(f"Repo    : {res.repo} | Kind: {res.kind} | State: {res.state}")
    print(f"Title   : {res.title}")
    print(f"Issues  : {res.issue_count} | Comments: {res.comment_count}")
    print(f"Labels  : {', '.join(res.labels) if res.labels else '(none)'}")
    print("----------------------------------------------------------------------------")
    print(res.notes)
    print("============================================================================\n")
    assert res.ok is True, f"Failed to fetch {target_url}: {res.error_code} ({res.message_vi})"

    cm = ContextManager()
    chunks = cm.ingest_document(res.notes)
    print(f"================ INDEXED CHUNKS & PARSED TIMESTAMPS ({chunks} chunks) ================")
    for idx, ch in enumerate(cm._retriever._chunks, start=1):
        print(
            f"  [{idx}] date={ch.chunk_date} | label={ch.date_label or '(none)'} "
            f"| closed={ch.is_closed} | epic={ch.is_epic} | tokens={ch.token_count}"
        )
        print(f"      heading: {ch.heading}")
    print("\n================ PINNED PREFIX (DAY-ONLY ANCHOR) ================")
    print(cm.build_pinned_prefix())
    print("=================================================================\n")

    sample_opponent_questions = [
        "Can we talk about the GitHub issue fetcher we planned for pre-meeting prep?",
        "What about the repetition bug when there are no meeting notes?",
        "How is the 60-minute Dual-Socket soak test going on Google Meet?",
        "What issue did we update recently or yesterday?",
        "What happened last week on this repo?",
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


if __name__ == "__main__":
    run_file(globals())
