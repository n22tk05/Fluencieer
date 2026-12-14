"""Plain-Python test runner helper for `local-server/tests` (no pytest required).

Run any test file directly with standard Python so all `print()` and app logs stream
straight to stdout without capture:
    .venv\\Scripts\\python.exe tests/test_semantic_retrieval.py
    .venv\\Scripts\\python.exe tests/test_github_context.py --url https://github.com/n22tk05/Fluencieer/issues
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import os
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOCAL_SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(LOCAL_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCAL_SERVER_ROOT))


class SkipTest(Exception):
    """Raised by a test function when an optional precondition is not met."""


@dataclass
class _ExcInfo:
    value: BaseException | None = None


@contextmanager
def assert_raises(exc_type: type[BaseException] | tuple[type[BaseException], ...]) -> Iterator[_ExcInfo]:
    """Context manager replacing `pytest.raises` using pure standard-library Python."""
    info = _ExcInfo()
    try:
        yield info
    except exc_type as exc:
        info.value = exc
    else:
        raise AssertionError(f"Expected {exc_type!r} to be raised, but no exception occurred.")


@contextmanager
def temp_dir() -> Iterator[Path]:
    """Create and clean up a temporary directory (plain-Python replacement for `tmp_path`)."""
    with tempfile.TemporaryDirectory(prefix="fluencieer_test_") as d:
        yield Path(d)


@contextmanager
def patch_attr(target: Any, attr: str, value: Any) -> Iterator[None]:
    """Temporarily replace an attribute on an object/module and restore on exit."""
    sentinel = object()
    old = getattr(target, attr, sentinel)
    setattr(target, attr, value)
    try:
        yield
    finally:
        if old is sentinel:
            delattr(target, attr)
        else:
            setattr(target, attr, old)


@contextmanager
def patch_env(name: str, value: str | None) -> Iterator[None]:
    """Temporarily set or delete an environment variable and restore on exit."""
    old = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def live_test(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a test as live/network-only (skipped unless `--live` or `--url` is passed)."""
    setattr(fn, "_is_live", True)
    return fn


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Fluencieer local-server Python tests.")
    parser.add_argument(
        "-k",
        dest="filter_expr",
        default="",
        help="Run only tests whose name contains this substring (case-insensitive).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Include live network tests (e.g. GitHub API live tests).",
    )
    parser.add_argument(
        "--url",
        action="append",
        default=[],
        help="GitHub Issue/PR URL(s) for live tests (repeatable or comma-separated).",
    )
    return parser


def run_namespace(
    namespace: dict[str, Any],
    *,
    label: str = "",
    filter_expr: str = "",
    include_live: bool = False,
    urls: list[str] | None = None,
) -> tuple[int, int, int]:
    """Discover and execute all `test_*` callables in `namespace`, printing full logs."""
    cli_urls = list(urls or [])
    want_live = include_live or bool(cli_urls)
    filt = filter_expr.strip().lower()

    test_funcs: list[tuple[str, Callable[..., Any]]] = [
        (name, obj)
        for name, obj in namespace.items()
        if name.startswith("test_") and callable(obj)
    ]

    passed = 0
    skipped = 0
    failed = 0

    header = label or Path(str(namespace.get("__file__", "tests"))).name
    print(f"\n==================== {header} ({len(test_funcs)} tests) ====================")

    for name, fn in test_funcs:
        if filt and filt not in name.lower():
            continue
        if getattr(fn, "_is_live", False) and not want_live:
            print(f"[SKIP] {name} (live test — pass --live or --url to run)")
            skipped += 1
            continue

        print(f"[RUN ] {name}")
        t0 = time.perf_counter()
        try:
            sig = inspect.signature(fn)
            kwargs: dict[str, Any] = {}
            if "urls" in sig.parameters:
                kwargs["urls"] = cli_urls
            if inspect.iscoroutinefunction(fn):
                asyncio.run(fn(**kwargs))
            else:
                fn(**kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[PASS] {name} ({elapsed_ms:.1f} ms)")
            passed += 1
        except SkipTest as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[SKIP] {name} ({elapsed_ms:.1f} ms) — {exc}")
            skipped += 1
        except Exception:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[FAIL] {name} ({elapsed_ms:.1f} ms)")
            traceback.print_exc()
            failed += 1

    print(
        f"-------------------- {header}: {passed} passed, {skipped} skipped, {failed} failed --------------------"
    )
    return passed, skipped, failed


def run_file(namespace: dict[str, Any], argv: list[str] | None = None) -> None:
    """CLI entrypoint for `if __name__ == '__main__': run_file(globals())`."""
    args = _build_arg_parser().parse_args(argv)
    _passed, _skipped, failed = run_namespace(
        namespace,
        filter_expr=args.filter_expr,
        include_live=args.live,
        urls=args.url,
    )
    sys.exit(0 if failed == 0 else 1)
