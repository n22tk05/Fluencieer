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
import base64
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from app.core.diagnostics import DiagnosticsBuffer
from app.core.runtime_log import log_event

GITHUB_API_BASE = "https://api.github.com"
GITHUB_TIMEOUT_SEC = 5.0
MAX_COMMENTS = 25
MAX_LIST_ISSUES = 25
MAX_COMMITS = 10
MAX_OUTPUT_CHARS = 16000

_GITHUB_ITEM_PATH_RE = re.compile(
    r"^/(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/(?P<repo>[A-Za-z0-9_.-]{1,100})/(?P<kind>issues|pull)/(?P<number>[1-9]\d{0,9})/?$"
)
_GITHUB_LIST_PATH_RE = re.compile(
    r"^/(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/(?P<repo>[A-Za-z0-9_.-]{1,100})/(?P<kind>issues|pulls)/?$"
)
_GITHUB_COMMITS_PATH_RE = re.compile(
    r"^/(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/(?P<repo>[A-Za-z0-9_.-]{1,100})/commits(?:/(?P<branch>[A-Za-z0-9_.-]{1,100}))?/?$"
)
_GITHUB_REPO_PATH_RE = re.compile(
    r"^/(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/(?P<repo>[A-Za-z0-9_.-]{1,100})(?:/tree/(?P<branch>[A-Za-z0-9_.-]{1,100}))?/?$"
)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`\n]{1,80})`")
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9-]*(?:\s+[^>]*)?/?>")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_RAW_URL_RE = re.compile(r"https?://\S+")
_COMMIT_SHA_RE = re.compile(r"\b[0-9a-f]{40}\b", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class ParsedGitHubRef:
    owner: str
    repo: str
    kind: str  # "issue" | "pr" | "issues_list" | "pulls_list" | "commits_list" | "repo_overview"
    number: int = 0
    branch: str = ""


@dataclass(slots=True)
class _FunnelStats:
    removed_chars: int = 0
    stripped_code_blocks_count: int = 0
    truncated_at_16000: bool = False
    pre_trunc_len: int = 0

    @property
    def raw_chars_before_clean(self) -> int:
        return self.pre_trunc_len + self.removed_chars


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
    issue_count: int = 0
    notes: str = ""
    latency_ms: float = 0.0
    error_code: str = ""
    message_vi: str = ""
    fallback_paste: bool = False
    raw_chars_before_clean: int = 0
    clean_chars: int = 0
    truncated_at_16000: bool = False
    stripped_code_blocks_count: int = 0

    @property
    def clean_notes_text(self) -> str:
        return self.notes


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
    """Parse strictly `https://github.com/{owner}/{repo}/issues[/{num}]` or `/pull/{num}` or `/pulls`."""
    raw = url.strip()
    if not raw:
        return None
    try:
        parsed = urlparse(raw)
    except ValueError:
        return None
    if parsed.scheme != "https" or parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        return None

    item_match = _GITHUB_ITEM_PATH_RE.fullmatch(parsed.path)
    if item_match:
        owner = item_match.group("owner")
        repo = item_match.group("repo")
        if repo in {".", ".."} or ".." in repo:
            return None
        kind = "pr" if item_match.group("kind") == "pull" else "issue"
        return ParsedGitHubRef(
            owner=owner,
            repo=repo,
            kind=kind,
            number=int(item_match.group("number")),
        )

    list_match = _GITHUB_LIST_PATH_RE.fullmatch(parsed.path)
    if list_match:
        owner = list_match.group("owner")
        repo = list_match.group("repo")
        if repo in {".", ".."} or ".." in repo:
            return None
        kind = "pulls_list" if list_match.group("kind") == "pulls" else "issues_list"
        return ParsedGitHubRef(
            owner=owner,
            repo=repo,
            kind=kind,
            number=0,
        )

    commits_match = _GITHUB_COMMITS_PATH_RE.fullmatch(parsed.path)
    if commits_match:
        owner = commits_match.group("owner")
        repo = commits_match.group("repo")
        if repo in {".", ".."} or ".." in repo:
            return None
        branch = str(commits_match.group("branch") or "").strip()
        if ".." in branch:
            return None
        return ParsedGitHubRef(
            owner=owner,
            repo=repo,
            kind="commits_list",
            number=0,
            branch=branch,
        )

    repo_match = _GITHUB_REPO_PATH_RE.fullmatch(parsed.path)
    if repo_match:
        owner = repo_match.group("owner")
        repo = repo_match.group("repo")
        if repo.lower().endswith(".git"):
            repo = repo[:-4]
        if not repo or repo in {".", ".."} or ".." in repo:
            return None
        branch = str(repo_match.group("branch") or "").strip()
        if ".." in branch:
            return None
        return ParsedGitHubRef(
            owner=owner,
            repo=repo,
            kind="repo_overview",
            number=0,
            branch=branch,
        )

    return None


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


def _clean_markdown_tracked(
    text: str,
    stats: _FunnelStats | None = None,
    *,
    max_slice: int | None = None,
) -> str:
    if not text:
        return ""
    if stats is not None:
        stats.stripped_code_blocks_count += len(_CODE_FENCE_RE.findall(text))
    cleaned = clean_github_markdown(text)
    kept = cleaned[:max_slice] if max_slice is not None else cleaned
    if stats is not None:
        stats.removed_chars += max(0, len(text) - len(kept))
    return kept


def _is_bot_comment(comment: dict[str, Any]) -> bool:
    user = comment.get("user")
    if not isinstance(user, dict):
        return False
    user_type = str(user.get("type") or "").strip().lower()
    login = str(user.get("login") or "").strip().lower()
    return user_type == "bot" or login.endswith("[bot]")


def _extract_labels(raw_labels: Any) -> list[str]:
    labels: list[str] = []
    if isinstance(raw_labels, list):
        for item in raw_labels:
            if isinstance(item, dict) and item.get("name"):
                labels.append(str(item["name"]).strip())
            elif isinstance(item, str) and item.strip():
                labels.append(item.strip())
    return labels


def _parse_iso_date(raw: Any) -> date | None:
    """Parse a GitHub ISO-8601 timestamp (e.g. `2026-12-13T14:22:00Z`) into a UTC `date`."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if len(s) < 10:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            return None


def format_relative_date(target: date, today: date | None = None) -> str:
    """Format `target` as `YYYY-MM-DD (human relative)` so small LLMs never do calendar math."""
    ref = today or date.today()
    delta = (ref - target).days
    iso = target.isoformat()
    if delta == 0:
        rel = "today"
    elif delta == 1:
        rel = "yesterday"
    elif 2 <= delta <= 6:
        rel = f"{delta} days ago, this week"
    elif 7 <= delta <= 13:
        rel = f"{delta} days ago, last week"
    elif 14 <= delta <= 27:
        weeks = delta // 7
        rel = f"{weeks} weeks ago"
    elif 28 <= delta <= 59:
        rel = "last month"
    elif delta >= 60:
        months = max(2, delta // 30)
        rel = f"{months} months ago"
    else:
        rel = f"in {-delta}d"
    return f"{iso} ({rel})"


def _format_issue_timeline(item: dict[str, Any], *, today: date | None = None) -> str:
    """Build a compact temporal stamp from GitHub `closed_at` / `updated_at` / `created_at`."""
    state = str(item.get("state") or "").strip().lower()
    closed_d = _parse_iso_date(item.get("closed_at"))
    updated_d = _parse_iso_date(item.get("updated_at"))
    created_d = _parse_iso_date(item.get("created_at"))
    if state == "closed" and closed_d is not None:
        return f"closed {format_relative_date(closed_d, today)}"
    if updated_d is not None:
        return f"updated {format_relative_date(updated_d, today)}"
    if created_d is not None:
        return f"created {format_relative_date(created_d, today)}"
    return ""


def _extract_meta_line(
    item: dict[str, Any],
    *,
    today: date | None = None,
    primary_timeline: str = "",
) -> str:
    """Extract compact metadata (author, assignees, milestone, plus non-duplicate dates)."""
    parts: list[str] = []
    user = item.get("user")
    if isinstance(user, dict) and user.get("login"):
        parts.append(f"author=@{str(user['login']).strip()}")

    raw_assignees = item.get("assignees")
    if isinstance(raw_assignees, list):
        names = [
            f"@{str(a['login']).strip()}"
            for a in raw_assignees
            if isinstance(a, dict) and a.get("login")
        ]
        if names:
            parts.append(f"assignees={', '.join(names[:5])}")

    milestone = item.get("milestone")
    if isinstance(milestone, dict) and milestone.get("title"):
        parts.append(f"milestone={str(milestone['title']).strip()}")

    created_d = _parse_iso_date(item.get("created_at"))
    updated_d = _parse_iso_date(item.get("updated_at"))
    closed_d = _parse_iso_date(item.get("closed_at"))
    if created_d is not None:
        c_str = f"created {format_relative_date(created_d, today)}"
        if c_str != primary_timeline:
            parts.append(c_str)
    if updated_d is not None and updated_d != created_d:
        u_str = f"updated {format_relative_date(updated_d, today)}"
        if u_str != primary_timeline:
            parts.append(u_str)
    if closed_d is not None:
        cl_str = f"closed {format_relative_date(closed_d, today)}"
        if cl_str != primary_timeline:
            parts.append(cl_str)

    return " | ".join(parts)


_GITHUB_BLOCK_HEADER_RE = re.compile(
    r"^GitHub (?:Issues|Pull Requests|Recent Commits|Repo Overview|Issue #\d+|PR #\d+)\s*\(([^)]+)\)",
    re.MULTILINE,
)


def merge_github_notes(existing_notes: str, new_notes: str, repo: str) -> str:
    """Replace any previously fetched GitHub block for `repo` instead of stacking duplicates.

    Preserves user-typed notes and GitHub blocks from other repositories cleanly.
    """
    existing = (existing_notes or "").strip()
    fresh = (new_notes or "").strip()
    if not existing:
        return fresh
    if not fresh:
        return existing

    # Split existing text into segments starting at each `GitHub ... (owner/repo)` header
    matches = list(_GITHUB_BLOCK_HEADER_RE.finditer(existing))
    if not matches:
        return f"{existing}\n\n{fresh}"

    kept_parts: list[str] = []
    prefix = existing[: matches[0].start()].strip()
    if prefix:
        kept_parts.append(prefix)

    target_repo = repo.strip().lower()
    for i, m in enumerate(matches):
        seg_start = m.start()
        seg_end = matches[i + 1].start() if (i + 1) < len(matches) else len(existing)
        seg_repo = m.group(1).strip().lower()
        if seg_repo == target_repo:
            # Drop stale snapshot for the same repo so re-fetching replaces cleanly
            continue
        seg = existing[seg_start:seg_end].strip()
        if seg:
            kept_parts.append(seg)

    kept_parts.append(fresh)
    return "\n\n".join(kept_parts).strip()


_MD_BADGE_RE = re.compile(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_README_BOILERPLATE_HEADING_RE = re.compile(
    r"\b(?:install(?:ation)?|setup|getting\s+started|quick\s*start|prerequisites?|"
    r"requirements?|troubleshoot(?:ing)?|faq|license|contributing|directory\s+structure|"
    r"folder\s+structure|project\s+structure|cài\s+đặt|khởi\s+chạy|yêu\s+cầu|sự\s+cố|"
    r"cấu\s+trúc\s+thư\s+mục|bản\s+quyền|kiểm\s+thử)\b",
    re.IGNORECASE,
)


def _extract_readme_summary(
    readme_data: dict[str, Any],
    *,
    max_chars: int = 1400,
    stats: _FunnelStats | None = None,
) -> str:
    """Decode GitHub `/readme` payload and return a clean, multi-point project overview.

    Keeps the top intro plus high-signal sections (Features, Architecture, Overview) while
    skipping boilerplate installation/setup/troubleshooting/license blocks so the LLM has
    multiple distinct facts instead of repeating a single tagline.
    """
    raw_content = str(readme_data.get("content") or "")
    if not raw_content.strip():
        return ""
    encoding = str(readme_data.get("encoding") or "").lower()
    if encoding == "base64":
        try:
            decoded = base64.b64decode(raw_content).decode("utf-8", errors="replace")
        except (ValueError, TypeError):
            return ""
    else:
        decoded = raw_content

    if stats is not None:
        stats.stripped_code_blocks_count += len(_CODE_FENCE_RE.findall(decoded))

    text = _MD_BADGE_RE.sub("", decoded)
    text = _MD_IMAGE_RE.sub("", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = clean_github_markdown(text)

    # Split into level-2 (`## `) sections so install/setup guides don't crowd out real features
    raw_sections = re.split(r"(?m)^(?=##\s+)", text)
    kept_sections: list[str] = []
    for idx, sec in enumerate(raw_sections):
        sec_lines = [
            ln.strip()
            for ln in sec.splitlines()
            if ln.strip() and not re.fullmatch(r"[-=*_]{3,}", ln.strip())
        ]
        if not sec_lines:
            continue
        heading_line = sec_lines[0]
        if idx > 0 and _README_BOILERPLATE_HEADING_RE.search(heading_line):
            continue
        kept_sections.append("\n".join(sec_lines))

    cleaned = "\n\n".join(kept_sections).strip()
    if not cleaned:
        cleaned = "\n".join(
            ln.strip()
            for ln in text.splitlines()
            if ln.strip() and not re.fullmatch(r"[-=*_]{3,}", ln.strip())
        ).strip()
    if len(cleaned) <= max_chars:
        result = cleaned
    else:
        cut = cleaned[:max_chars]
        last_break = max(cut.rfind("\n"), cut.rfind(". "))
        if last_break > max_chars // 2:
            cut = cut[: last_break + 1]
        result = cut.strip()
    if stats is not None:
        stats.removed_chars += max(0, len(decoded) - len(result))
    return result


def _format_github_notes(
    ref: ParsedGitHubRef,
    issue_data: dict[str, Any],
    comments_data: list[dict[str, Any]],
    sub_issues_data: list[dict[str, Any]] | None = None,
    *,
    today: date | None = None,
    stats: _FunnelStats | None = None,
) -> tuple[str, str, str, tuple[str, ...], int, int]:
    title = str(issue_data.get("title") or "").strip()
    state = str(issue_data.get("state") or "").strip()
    labels = _extract_labels(issue_data.get("labels"))
    timeline = _format_issue_timeline(issue_data, today=today)
    meta_line = _extract_meta_line(issue_data, today=today, primary_timeline=timeline)

    body = _clean_markdown_tracked(str(issue_data.get("body") or ""), stats)
    kind_label = "PR" if ref.kind == "pr" else "Issue"
    header = f"GitHub {kind_label} #{ref.number} ({ref.owner}/{ref.repo}): {title}"
    if state:
        header += f" [{state}]"
    if timeline:
        header += f" | {timeline}"

    sections: list[str] = [header]
    if meta_line:
        sections.append(f"Metadata: {meta_line}")
    if labels:
        sections.append(f"Labels: {', '.join(labels[:10])}")
    if body:
        sections.append(f"Description:\n{body}")

    sub_lines: list[str] = []
    for sub in (sub_issues_data or [])[:MAX_LIST_ISSUES]:
        if not isinstance(sub, dict):
            continue
        sub_num = sub.get("number")
        sub_title = str(sub.get("title") or "").strip()
        sub_state = str(sub.get("state") or "").strip()
        sub_body = _clean_markdown_tracked(str(sub.get("body") or ""), stats, max_slice=400)
        if not sub_title:
            continue
        sub_time = _format_issue_timeline(sub, today=today)
        sub_time_str = f" ({sub_time})" if sub_time else ""
        line = (
            f"- #{sub_num} [{sub_state}] {sub_title}{sub_time_str}"
            if sub_num
            else f"- {sub_title}{sub_time_str}"
        )
        if sub_body:
            line += f"\n  {sub_body}"
        sub_lines.append(line)
    if sub_lines:
        sections.append("Sub-issues:\n" + "\n".join(sub_lines))

    comment_lines: list[str] = []
    for comment in comments_data[:MAX_COMMENTS]:
        if not isinstance(comment, dict) or _is_bot_comment(comment):
            continue
        raw_user = comment.get("user")
        author = str(raw_user.get("login") if isinstance(raw_user, dict) else "contributor").strip() or "contributor"
        cleaned = _clean_markdown_tracked(str(comment.get("body") or ""), stats, max_slice=600)
        if not cleaned:
            continue
        c_date = _parse_iso_date(comment.get("updated_at") or comment.get("created_at"))
        if c_date is not None:
            comment_lines.append(f"- {author} ({format_relative_date(c_date, today)}): {cleaned}")
        else:
            comment_lines.append(f"- {author}: {cleaned}")

    if comment_lines:
        sections.append("Discussion:\n" + "\n".join(comment_lines))

    full_notes = "\n\n".join(sections).strip()
    if stats is not None:
        stats.pre_trunc_len = len(full_notes)
        stats.truncated_at_16000 = len(full_notes) > MAX_OUTPUT_CHARS
    if len(full_notes) > MAX_OUTPUT_CHARS:
        full_notes = full_notes[:MAX_OUTPUT_CHARS].rstrip()
    return full_notes, title, state, tuple(labels), len(comment_lines), 1 + len(sub_lines)


def _format_github_issues_list(
    ref: ParsedGitHubRef,
    items: list[dict[str, Any]],
    *,
    today: date | None = None,
    max_body_chars: int = 500,
    stats: _FunnelStats | None = None,
) -> tuple[str, str, tuple[str, ...], int]:
    is_pulls = ref.kind == "pulls_list"
    filtered: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        has_pr = "pull_request" in item
        if is_pulls and not has_pr:
            continue
        if not is_pulls and has_pr:
            continue
        filtered.append(item)
    # Fallback if /issues contains only PRs
    if not filtered and not is_pulls:
        filtered = [i for i in items if isinstance(i, dict)]

    filtered = filtered[:MAX_LIST_ISSUES]
    kind_title = "Pull Requests" if is_pulls else "Issues"
    header = f"GitHub {kind_title} ({ref.owner}/{ref.repo}) — {len(filtered)} mục"
    sections: list[str] = [header]
    all_labels: list[str] = []
    seen_labels: set[str] = set()

    for item in filtered:
        num = item.get("number")
        title = str(item.get("title") or "").strip()
        state = str(item.get("state") or "").strip()
        labels = _extract_labels(item.get("labels"))
        for lb in labels:
            if lb.lower() not in seen_labels:
                seen_labels.add(lb.lower())
                all_labels.append(lb)
        body = _clean_markdown_tracked(str(item.get("body") or ""), stats, max_slice=max_body_chars)
        timeline = _format_issue_timeline(item, today=today)
        meta_line = _extract_meta_line(item, today=today, primary_timeline=timeline)
        time_str = f" | {timeline}" if timeline else ""
        label_str = f" | Labels: {', '.join(labels[:5])}" if labels else ""
        block = f"### #{num} [{state}] {title}{time_str}{label_str}"
        if meta_line:
            block += f"\nMetadata: {meta_line}"
        if body:
            block += f"\n{body}"
        sections.append(block)

    full_notes = "\n\n".join(sections).strip()
    if stats is not None:
        stats.pre_trunc_len = len(full_notes)
        stats.truncated_at_16000 = len(full_notes) > MAX_OUTPUT_CHARS
    if len(full_notes) > MAX_OUTPUT_CHARS:
        full_notes = full_notes[:MAX_OUTPUT_CHARS].rstrip()
    summary_title = f"{len(filtered)} {kind_title} ({ref.owner}/{ref.repo})"
    return full_notes, summary_title, tuple(all_labels[:15]), len(filtered)


def _format_github_commits_list(
    ref: ParsedGitHubRef,
    items: list[dict[str, Any]],
    *,
    today: date | None = None,
    max_commits: int = MAX_COMMITS,
    stats: _FunnelStats | None = None,
) -> tuple[str, str, int]:
    """Format up to `max_commits` recent non-merge commits grouped by date with relative labels."""
    grouped: dict[date | None, list[str]] = {}
    seen_msgs: set[str] = set()
    kept = 0

    for item in items:
        if kept >= max_commits:
            break
        if not isinstance(item, dict):
            continue
        commit_obj = item.get("commit")
        if not isinstance(commit_obj, dict):
            continue
        raw_msg = str(commit_obj.get("message") or "").strip()
        first_raw = raw_msg.splitlines()[0] if raw_msg else ""
        first_line = _clean_markdown_tracked(first_raw, stats, max_slice=180)
        if not first_line:
            continue
        low = first_line.lower()
        if low.startswith(("merge pull request", "merge branch", "wip")):
            continue
        if low in seen_msgs:
            continue
        seen_msgs.add(low)

        # Author login (or commit author name)
        author_obj = item.get("author")
        commit_author = commit_obj.get("author")
        author_name = ""
        if isinstance(author_obj, dict) and author_obj.get("login"):
            author_name = f"@{str(author_obj['login']).strip()}"
        elif isinstance(commit_author, dict) and commit_author.get("name"):
            author_name = str(commit_author["name"]).strip()

        raw_date = None
        if isinstance(commit_author, dict):
            raw_date = commit_author.get("date")
        if not raw_date and isinstance(commit_obj.get("committer"), dict):
            raw_date = commit_obj["committer"].get("date")
        c_date = _parse_iso_date(raw_date)

        author_suffix = f" ({author_name})" if author_name else ""
        grouped.setdefault(c_date, []).append(f"- {first_line}{author_suffix}")
        kept += 1

    branch_suffix = f" [{ref.branch}]" if ref.branch else ""
    header = f"GitHub Recent Commits ({ref.owner}/{ref.repo}){branch_suffix} — {kept} mục"
    sections: list[str] = [header]
    for c_date, lines in grouped.items():
        if c_date is not None:
            sec_head = f"### Commits {format_relative_date(c_date, today)}"
        else:
            sec_head = "### Commits"
        sections.append(f"{sec_head}\n" + "\n".join(lines))

    full_notes = "\n\n".join(sections).strip()
    if stats is not None:
        stats.pre_trunc_len = len(full_notes)
        stats.truncated_at_16000 = len(full_notes) > MAX_OUTPUT_CHARS
    if len(full_notes) > MAX_OUTPUT_CHARS:
        full_notes = full_notes[:MAX_OUTPUT_CHARS].rstrip()
    summary_title = f"{kept} Recent Commits ({ref.owner}/{ref.repo})"
    return full_notes, summary_title, kept


def _error_for_status(
    status_code: int,
    *,
    repo: str = "",
    has_token: bool = False,
) -> tuple[str, str]:
    repo_label = f" '{repo}'" if repo else ""
    if status_code == 401:
        return (
            "GITHUB_UNAUTHORIZED",
            "GitHub token không hợp lệ hoặc đã hết hạn (401). Kiểm tra lại GITHUB_TOKEN hoặc bấm Dán thủ công.",
        )
    if status_code == 403:
        return (
            "GITHUB_FORBIDDEN",
            f"Không thể đọc repo{repo_label} (403) — PAT thiếu quyền Issues/Pull requests (Read-only) hoặc chạm giới hạn API. Bấm Dán thủ công để tiếp tục ngay.",
        )
    if status_code == 404:
        if has_token:
            return (
                "GITHUB_REPO_NO_ACCESS",
                f"Không thể truy cập repo{repo_label} (404) — PAT hiện tại chưa thấy repo private này (hãy bật Repository access + quyền Issues: Read-only cho PAT) hoặc URL sai. Bấm Dán thủ công để nhập trực tiếp.",
            )
        return (
            "GITHUB_NOT_FOUND",
            f"Không tìm thấy repo/Issue{repo_label} (404) — nếu là repo private, hãy thêm GITHUB_TOKEN (PAT có quyền Issues: Read-only) vào .env hoặc bấm Dán thủ công.",
        )
    if status_code == 429:
        return (
            "GITHUB_RATE_LIMITED",
            "GitHub API đang giới hạn tần suất (429). Vui lòng thử lại sau hoặc bấm Dán thủ công.",
        )
    return (
        f"GITHUB_HTTP_{status_code}",
        f"GitHub trả về lỗi HTTP {status_code} khi tải{repo_label}. Bạn có thể bấm Dán thủ công để nhập nội dung.",
    )


class GitHubContextFetcher:
    """Fetches and sanitizes a single GitHub Issue or PR for pre-meeting context."""

    def __init__(
        self,
        diagnostics: DiagnosticsBuffer,
        *,
        client: httpx.AsyncClient | None = None,
        timeout_sec: float = GITHUB_TIMEOUT_SEC,
        event_bus: Any | None = None,
    ) -> None:
        self._diagnostics = diagnostics
        self._external_client = client
        self._timeout_sec = timeout_sec
        self._event_bus = event_bus

    def _emit_fetch(self, result: GitHubFetchResult) -> GitHubFetchResult:
        if self._event_bus is not None:
            self._event_bus.emit(
                "prep.github_fetch",
                {
                    "repo": result.repo,
                    "kind": result.kind,
                    "issue_count": result.issue_count,
                    "comment_count": result.comment_count,
                    "latency_ms": result.latency_ms,
                    "raw_chars_before_clean": result.raw_chars_before_clean,
                    "clean_chars": result.clean_chars,
                    "truncated_at_16000": result.truncated_at_16000,
                    "stripped_code_blocks_count": result.stripped_code_blocks_count,
                    "clean_notes_text": result.notes,
                    "error_code": result.error_code,
                },
            )
        return result

    async def fetch(
        self,
        url: str,
        *,
        token: str | None = None,
        today: date | None = None,
    ) -> GitHubFetchResult:
        ref = parse_github_url(url)
        if ref is None:
            return self._emit_fetch(
                GitHubFetchResult(
                    ok=False,
                    error_code="INVALID_GITHUB_URL",
                    message_vi=(
                        "URL không hợp lệ. Dán link dạng "
                        "https://github.com/owner/repo, /issues, /commits, /issues/123 hoặc /pull/45."
                    ),
                    fallback_paste=True,
                )
            )

        t0 = time.perf_counter()
        auth_token = token.strip() if token and token.strip() else resolve_github_token()
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "Fluencieer-LocalServer/0.1",
            "X-GitHub-Api-Version": "2022-11-28",
            "Cache-Control": "no-cache",
        }
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"

        is_list = ref.kind in {"issues_list", "pulls_list"}
        is_commits = ref.kind == "commits_list"
        is_overview = ref.kind == "repo_overview"
        commits_api_url = (
            f"{GITHUB_API_BASE}/repos/{ref.owner}/{ref.repo}/commits"
            f"?per_page={MAX_COMMITS + 5}"
            + (f"&sha={ref.branch}" if ref.branch else "")
        )
        if is_commits:
            primary_url = commits_api_url
            comments_url: str | None = None
            sub_issues_url: str | None = None
        elif is_overview:
            primary_url = (
                f"{GITHUB_API_BASE}/repos/{ref.owner}/{ref.repo}/issues"
                f"?state=all&sort=updated&direction=desc&per_page={MAX_LIST_ISSUES}"
            )
            comments_url = commits_api_url
            sub_issues_url = f"{GITHUB_API_BASE}/repos/{ref.owner}/{ref.repo}/readme"
        elif is_list:
            primary_url = (
                f"{GITHUB_API_BASE}/repos/{ref.owner}/{ref.repo}/issues"
                f"?state=all&sort=updated&direction=desc&per_page={MAX_LIST_ISSUES}"
            )
            comments_url = None
            sub_issues_url = None
        else:
            primary_url = f"{GITHUB_API_BASE}/repos/{ref.owner}/{ref.repo}/issues/{ref.number}"
            comments_url = f"{primary_url}/comments?per_page={MAX_COMMENTS}"
            sub_issues_url = (
                f"{primary_url}/sub_issues?per_page={MAX_LIST_ISSUES}" if ref.kind == "issue" else None
            )

        try:
            if self._external_client is not None:
                primary_resp, comments_resp, sub_resp = await self._request_bundle(
                    self._external_client, primary_url, comments_url, sub_issues_url, headers
                )
            else:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(self._timeout_sec),
                    follow_redirects=False,
                ) as client:
                    primary_resp, comments_resp, sub_resp = await self._request_bundle(
                        client, primary_url, comments_url, sub_issues_url, headers
                    )
        except httpx.TimeoutException:
            self._diagnostics.record("GITHUB_FETCH_FAILED", error_code="GITHUB_TIMEOUT")
            return self._emit_fetch(
                GitHubFetchResult(
                    ok=False,
                    repo=f"{ref.owner}/{ref.repo}",
                    kind=ref.kind,
                    number=ref.number,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error_code="GITHUB_TIMEOUT",
                    message_vi="Quá thời gian chờ GitHub API (5 giây). Bạn có thể bấm Dán thủ công để tiếp tục ngay.",
                    fallback_paste=True,
                )
            )
        except httpx.HTTPError:
            self._diagnostics.record("GITHUB_FETCH_FAILED", error_code="GITHUB_NETWORK_ERROR")
            return self._emit_fetch(
                GitHubFetchResult(
                    ok=False,
                    repo=f"{ref.owner}/{ref.repo}",
                    kind=ref.kind,
                    number=ref.number,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error_code="GITHUB_NETWORK_ERROR",
                    message_vi="Không thể kết nối tới GitHub API. Kiểm tra mạng hoặc bấm Dán thủ công.",
                    fallback_paste=True,
                )
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if primary_resp.status_code != 200:
            code, msg = _error_for_status(
                primary_resp.status_code,
                repo=f"{ref.owner}/{ref.repo}",
                has_token=bool(auth_token),
            )
            self._diagnostics.record(
                "GITHUB_FETCH_FAILED",
                error_code=code,
                http_status=primary_resp.status_code,
            )
            return self._emit_fetch(
                GitHubFetchResult(
                    ok=False,
                    repo=f"{ref.owner}/{ref.repo}",
                    kind=ref.kind,
                    number=ref.number,
                    latency_ms=elapsed_ms,
                    error_code=code,
                    message_vi=msg,
                    fallback_paste=True,
                )
            )

        try:
            primary_data = (
                primary_resp.json()
                if primary_resp.content
                else ([] if (is_list or is_commits or is_overview) else {})
            )
        except (ValueError, TypeError):
            self._diagnostics.record("GITHUB_FETCH_FAILED", error_code="GITHUB_INVALID_RESPONSE")
            return self._emit_fetch(
                GitHubFetchResult(
                    ok=False,
                    repo=f"{ref.owner}/{ref.repo}",
                    kind=ref.kind,
                    number=ref.number,
                    latency_ms=elapsed_ms,
                    error_code="GITHUB_INVALID_RESPONSE",
                    message_vi="Phản hồi từ GitHub không đúng định dạng JSON. Bạn có thể bấm Dán thủ công.",
                    fallback_paste=True,
                )
            )

        if is_commits:
            stats = _FunnelStats()
            commit_items = primary_data if isinstance(primary_data, list) else []
            notes, title, commit_count = _format_github_commits_list(
                ref, commit_items, today=today, stats=stats
            )
            self._diagnostics.record("GITHUB_FETCH_OK", ttft_ms=elapsed_ms)
            log_event(
                "PREP/GITHUB",
                "fetched repo commits list",
                repo=f"{ref.owner}/{ref.repo}",
                commits=commit_count,
                chars=len(notes),
                latency_ms=elapsed_ms,
            )
            return self._emit_fetch(
                GitHubFetchResult(
                    ok=True,
                    repo=f"{ref.owner}/{ref.repo}",
                    kind=ref.kind,
                    number=0,
                    title=title,
                    state="all",
                    labels=(),
                    comment_count=0,
                    issue_count=commit_count,
                    notes=notes,
                    latency_ms=elapsed_ms,
                    raw_chars_before_clean=stats.raw_chars_before_clean,
                    clean_chars=len(notes),
                    truncated_at_16000=stats.truncated_at_16000,
                    stripped_code_blocks_count=stats.stripped_code_blocks_count,
                )
            )

        if is_overview:
            stats = _FunnelStats()
            issue_items = primary_data if isinstance(primary_data, list) else []
            issues_notes, _issues_title, labels, issue_count = _format_github_issues_list(
                ParsedGitHubRef(ref.owner, ref.repo, "issues_list", 0),
                issue_items,
                today=today,
                max_body_chars=280,
                stats=stats,
            )
            commit_items: list[dict[str, Any]] = []
            if comments_resp is not None and comments_resp.status_code == 200 and comments_resp.content:
                try:
                    raw_commits = comments_resp.json()
                    if isinstance(raw_commits, list):
                        commit_items = raw_commits
                except (ValueError, TypeError):
                    commit_items = []
            commits_notes, _commits_title, commit_count = _format_github_commits_list(
                ParsedGitHubRef(ref.owner, ref.repo, "commits_list", 0, ref.branch),
                commit_items,
                today=today,
                stats=stats,
            )
            readme_summary = ""
            if sub_resp is not None and sub_resp.status_code == 200 and sub_resp.content:
                try:
                    raw_readme = sub_resp.json()
                    if isinstance(raw_readme, dict):
                        readme_summary = _extract_readme_summary(raw_readme, max_chars=1400, stats=stats)
                except (ValueError, TypeError):
                    readme_summary = ""
            combined_parts = [f"GitHub Repo Overview ({ref.owner}/{ref.repo})"]
            if readme_summary:
                combined_parts.append(f"### Project Overview (README)\n{readme_summary}")
            if commit_count > 0:
                combined_parts.append(commits_notes)
            if issue_count > 0:
                combined_parts.append(issues_notes)
            combined_raw = "\n\n".join(combined_parts).strip()
            stats.pre_trunc_len = len(combined_raw)
            stats.truncated_at_16000 = len(combined_raw) > MAX_OUTPUT_CHARS
            notes = combined_raw[:MAX_OUTPUT_CHARS].rstrip()
            self._diagnostics.record("GITHUB_FETCH_OK", ttft_ms=elapsed_ms)
            log_event(
                "PREP/GITHUB",
                "fetched repo overview (issues + commits)",
                repo=f"{ref.owner}/{ref.repo}",
                issues=issue_count,
                commits=commit_count,
                chars=len(notes),
                latency_ms=elapsed_ms,
            )
            return self._emit_fetch(
                GitHubFetchResult(
                    ok=True,
                    repo=f"{ref.owner}/{ref.repo}",
                    kind=ref.kind,
                    number=0,
                    title=f"{issue_count} Issues + {commit_count} Commits ({ref.owner}/{ref.repo})",
                    state="all",
                    labels=labels,
                    comment_count=commit_count,
                    issue_count=issue_count,
                    notes=notes,
                    latency_ms=elapsed_ms,
                    raw_chars_before_clean=stats.raw_chars_before_clean,
                    clean_chars=len(notes),
                    truncated_at_16000=stats.truncated_at_16000,
                    stripped_code_blocks_count=stats.stripped_code_blocks_count,
                )
            )

        if is_list:
            stats = _FunnelStats()
            items = primary_data if isinstance(primary_data, list) else []
            notes, title, labels, issue_count = _format_github_issues_list(
                ref, items, today=today, stats=stats
            )
            self._diagnostics.record("GITHUB_FETCH_OK", ttft_ms=elapsed_ms)
            log_event(
                "PREP/GITHUB",
                "fetched repo issues list",
                repo=f"{ref.owner}/{ref.repo}",
                issues=issue_count,
                chars=len(notes),
                latency_ms=elapsed_ms,
            )
            return self._emit_fetch(
                GitHubFetchResult(
                    ok=True,
                    repo=f"{ref.owner}/{ref.repo}",
                    kind=ref.kind,
                    number=0,
                    title=title,
                    state="all",
                    labels=labels,
                    comment_count=0,
                    issue_count=issue_count,
                    notes=notes,
                    latency_ms=elapsed_ms,
                    raw_chars_before_clean=stats.raw_chars_before_clean,
                    clean_chars=len(notes),
                    truncated_at_16000=stats.truncated_at_16000,
                    stripped_code_blocks_count=stats.stripped_code_blocks_count,
                )
            )

        comments_data: list[dict[str, Any]] = []
        if comments_resp is not None and comments_resp.status_code == 200 and comments_resp.content:
            try:
                raw_comments = comments_resp.json()
                if isinstance(raw_comments, list):
                    comments_data = raw_comments
            except (ValueError, TypeError):
                comments_data = []

        sub_issues_data: list[dict[str, Any]] = []
        if sub_resp is not None and sub_resp.status_code == 200 and sub_resp.content:
            try:
                raw_subs = sub_resp.json()
                if isinstance(raw_subs, list):
                    sub_issues_data = raw_subs
            except (ValueError, TypeError):
                sub_issues_data = []

        stats = _FunnelStats()
        notes, title, state, labels, comment_count, issue_count = _format_github_notes(
            ref,
            primary_data if isinstance(primary_data, dict) else {},
            comments_data,
            sub_issues_data,
            today=today,
            stats=stats,
        )
        self._diagnostics.record("GITHUB_FETCH_OK", ttft_ms=elapsed_ms)
        log_event(
            "PREP/GITHUB",
            "fetched issue/pr context",
            repo=f"{ref.owner}/{ref.repo}",
            number=ref.number,
            issues=issue_count,
            comments=comment_count,
            chars=len(notes),
            latency_ms=elapsed_ms,
        )
        return self._emit_fetch(
            GitHubFetchResult(
                ok=True,
                repo=f"{ref.owner}/{ref.repo}",
                kind=ref.kind,
                number=ref.number,
                title=title,
                state=state,
                labels=labels,
                comment_count=comment_count,
                issue_count=issue_count,
                notes=notes,
                latency_ms=elapsed_ms,
                raw_chars_before_clean=stats.raw_chars_before_clean,
                clean_chars=len(notes),
                truncated_at_16000=stats.truncated_at_16000,
                stripped_code_blocks_count=stats.stripped_code_blocks_count,
            )
        )

    async def _request_bundle(
        self,
        client: httpx.AsyncClient,
        primary_url: str,
        comments_url: str | None,
        sub_issues_url: str | None,
        headers: dict[str, str],
    ) -> tuple[httpx.Response, httpx.Response | None, httpx.Response | None]:
        tasks = [client.get(primary_url, headers=headers)]
        if comments_url:
            tasks.append(client.get(comments_url, headers=headers))
        if sub_issues_url:
            tasks.append(client.get(sub_issues_url, headers=headers))
        results = await asyncio.gather(*tasks, return_exceptions=True)

        primary_res = results[0]
        if isinstance(primary_res, BaseException):
            raise primary_res

        idx = 1
        comments_resp: httpx.Response | None = None
        if comments_url:
            c_res = results[idx]
            idx += 1
            if isinstance(c_res, httpx.Response):
                comments_resp = c_res

        sub_resp: httpx.Response | None = None
        if sub_issues_url:
            s_res = results[idx]
            if isinstance(s_res, httpx.Response):
                sub_resp = s_res

        return primary_res, comments_resp, sub_resp
