"""Local CPU ONNX semantic embedder for Hybrid RAG (`0 MB VRAM`, `100% local`, `FR-15`).

Uses `fastembed` (`BAAI/bge-small-en-v1.5`, quantized INT8 ONNX on CPU, ~33 MB, ~8-15ms/query).
Degrades gracefully to `None` (BM25-only) when `fastembed` is not installed or model assets
have not been downloaded yet, so offline/CI tests never break.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.core.runtime_log import log_event

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
_SHARED_MODELS: dict[str, Any] = {}
_SHARED_FAILED: set[str] = set()
_SHARED_LOCK = threading.Lock()


def _resolve_fastembed_cache_dir() -> str | None:
    """Use `FASTEMBED_CACHE_DIR` if explicitly set; otherwise use fastembed's default cache location."""
    env_dir = os.environ.get("FASTEMBED_CACHE_DIR", "").strip()
    if env_dir:
        Path(env_dir).mkdir(parents=True, exist_ok=True)
        return env_dir
    return None


class EmbedderProtocol(Protocol):
    """Minimal protocol for injectable semantic embedders (real ONNX or unit-test mock)."""

    @property
    def available(self) -> bool: ...

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray | None: ...

    def embed_query(self, query: str) -> np.ndarray | None: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-8 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return arr / norms


class LocalSemanticEmbedder:
    """Lazy-loaded local CPU ONNX embedder via `fastembed` (`0 MB GPU VRAM`)."""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL) -> None:
        self._model_name = model_name
        self._model: Any = None
        self._failed: bool = False
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        if self._failed or self._model_name in _SHARED_FAILED:
            self._failed = True
            return False
        if self._model is not None:
            return True
        return self._ensure_loaded()

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._failed or self._model_name in _SHARED_FAILED:
            self._failed = True
            return False
        with _SHARED_LOCK:
            cached = _SHARED_MODELS.get(self._model_name)
            if cached is not None:
                self._model = cached
                return True
            if self._failed or self._model_name in _SHARED_FAILED:
                self._failed = True
                return False
            try:
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
                from fastembed import TextEmbedding

                cache_dir = _resolve_fastembed_cache_dir()
                kwargs: dict[str, Any] = {"model_name": self._model_name}
                if cache_dir:
                    kwargs["cache_dir"] = cache_dir
                model = TextEmbedding(**kwargs)
                _SHARED_MODELS[self._model_name] = model
                self._model = model
                log_event(
                    "RAG/EMBED",
                    "loaded local CPU ONNX embedder",
                    model=self._model_name,
                    cache_dir=cache_dir or "default",
                )
                return True
            except Exception as exc:
                self._failed = True
                _SHARED_FAILED.add(self._model_name)
                log_event(
                    "RAG/EMBED",
                    "fastembed unavailable -> falling back to BM25-only",
                    reason=type(exc).__name__,
                )
                return False

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray | None:
        cleaned = [t.strip() for t in texts if t and t.strip()]
        if not cleaned or not self._ensure_loaded():
            return None
        try:
            vectors = list(self._model.embed(cleaned))
            if not vectors:
                return None
            return _l2_normalize(np.vstack(vectors))
        except Exception:
            return None

    def embed_query(self, query: str) -> np.ndarray | None:
        q = query.strip()
        if not q or not self._ensure_loaded():
            return None
        try:
            # BGE models benefit from compact query representation; fastembed handles tokenization cleanly
            vectors = list(self._model.embed([q]))
            if not vectors:
                return None
            return _l2_normalize(np.asarray(vectors[0], dtype=np.float32))
        except Exception:
            return None
