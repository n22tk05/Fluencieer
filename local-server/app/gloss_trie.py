"""Fast (< 5ms) in-memory English->Vietnamese Keyword & Collocation Gloss Trie (no IPA).

Features:
- Multi-word collocation matching via word-level prefix Trie (longest-match-first)
- Simple English inflection stemmer (`-ies`, `-ing`, `-ed`, `-es`, `-s`)
- Dynamic Meeting Vocabulary overlay (`update_overlay`) merged with core dictionary
- Zero IPA, returns concise Vietnamese gloss (`term: nghĩa tiếng Việt · ...`)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_STRIP_PUNCT = ".,!?;:\"'()[]{}"
_FALLBACK_GLOSS = "cụm tiếp nối tự nhiên"


def _normalize_word(word: str) -> str:
    return word.strip(_STRIP_PUNCT).lower()


def _stem_candidates(word: str) -> list[str]:
    """Generate lightweight morphological stem candidates for English words."""
    candidates = [word]
    if len(word) <= 3:
        return candidates
    if word.endswith("ies") and len(word) > 4:
        candidates.append(word[:-3] + "y")
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        candidates.append(base)
        candidates.append(base + "e")
        if len(base) >= 2 and base[-1] == base[-2]:
            candidates.append(base[:-1])
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        candidates.append(base)
        candidates.append(base + "e")
        if len(base) >= 2 and base[-1] == base[-2]:
            candidates.append(base[:-1])
    if word.endswith("es") and len(word) > 4:
        candidates.append(word[:-2])
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        candidates.append(word[:-1])
    return candidates


class _TrieNode:
    __slots__ = ("children", "gloss")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.gloss: str | None = None


class GlossTrie:
    """Word-level prefix trie for < 5ms Vietnamese keyword & collocation gloss lookup."""

    def __init__(self, core_entries: dict[str, str] | None = None) -> None:
        self._core: dict[str, str] = {}
        self._overlay: dict[str, str] = {}
        self._root = _TrieNode()
        if core_entries:
            for k, v in core_entries.items():
                self._core[self._norm_phrase(k)] = v
            self._rebuild()

    @classmethod
    def from_json_file(cls, path: Path) -> "GlossTrie":
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw.get("entries", raw) if isinstance(raw, dict) else {}
        return cls(core_entries={str(k): str(v) for k, v in entries.items()})

    @staticmethod
    def _norm_phrase(phrase: str) -> str:
        return " ".join(_normalize_word(w) for w in re.split(r"\s+", phrase.strip()) if _normalize_word(w))

    def update_overlay(self, overlay_entries: dict[str, str]) -> None:
        """Replace dynamic Meeting Vocabulary gloss overlay and rebuild trie (< 2ms)."""
        self._overlay = {
            self._norm_phrase(k): v.strip()
            for k, v in overlay_entries.items()
            if self._norm_phrase(k) and v.strip()
        }
        self._rebuild()

    def clear_overlay(self) -> None:
        self._overlay.clear()
        self._rebuild()

    def _rebuild(self) -> None:
        root = _TrieNode()
        merged = dict(self._core)
        merged.update(self._overlay)
        for phrase, gloss in merged.items():
            tokens = phrase.split()
            if not tokens:
                continue
            node = root
            for tok in tokens:
                child = node.children.get(tok)
                if child is None:
                    child = _TrieNode()
                    node.children[tok] = child
                node = child
            node.gloss = gloss
        self._root = root

    def lookup(self, phrase: str, *, max_items: int = 3) -> str:
        """Return up to `max_items` Vietnamese keyword/collocation glosses for `phrase`."""
        words = [_normalize_word(w) for w in phrase.split()]
        words = [w for w in words if w]
        if not words:
            return _FALLBACK_GLOSS

        found: list[str] = []
        seen_keys: set[str] = set()
        idx = 0
        n = len(words)

        while idx < n and len(found) < max_items:
            best_len = 0
            best_key = ""
            best_gloss: str | None = None

            # Try longest multi-word collocation match starting at idx
            node: _TrieNode | None = self._root
            matched_tokens: list[str] = []
            for j in range(idx, min(n, idx + 4)):
                tok = words[j]
                nxt = None
                chosen_tok = tok
                for cand in _stem_candidates(tok):
                    if cand in node.children:
                        nxt = node.children[cand]
                        chosen_tok = cand
                        break
                if nxt is None:
                    break
                node = nxt
                matched_tokens.append(chosen_tok)
                if node.gloss is not None:
                    best_len = j - idx + 1
                    best_key = " ".join(matched_tokens)
                    best_gloss = node.gloss

            if best_gloss is not None:
                if best_key not in seen_keys:
                    seen_keys.add(best_key)
                    found.append(f"{best_key}: {best_gloss}")
                idx += max(best_len, 1)
            else:
                idx += 1

        return " · ".join(found) if found else _FALLBACK_GLOSS
