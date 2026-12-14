"""Run all plain-Python test scripts in `local-server/tests/` with full live stdout logs.

Usage:
    .venv\\Scripts\\python.exe tests/run_all.py
    .venv\\Scripts\\python.exe tests/run_all.py -k temporal
    .venv\\Scripts\\python.exe tests/run_all.py --live --url https://github.com/n22tk05/Fluencieer/issues
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
LOCAL_SERVER_ROOT = TESTS_DIR.parent
if str(LOCAL_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCAL_SERVER_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _runner import _build_arg_parser, run_namespace


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    test_files = sorted(TESTS_DIR.glob("test_*.py"))

    t0 = time.perf_counter()
    total_passed = 0
    total_skipped = 0
    total_failed = 0

    for path in test_files:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        p, s, f = run_namespace(
            vars(mod),
            label=path.name,
            filter_expr=args.filter_expr,
            include_live=args.live,
            urls=args.url,
        )
        total_passed += p
        total_skipped += s
        total_failed += f

    elapsed = time.perf_counter() - t0
    print(
        f"\n================ ALL TESTS SUMMARY ({elapsed:.2f}s) ================\n"
        f"PASSED : {total_passed}\n"
        f"SKIPPED: {total_skipped}\n"
        f"FAILED : {total_failed}\n"
        f"======================================================================"
    )
    sys.exit(0 if total_failed == 0 else 1)


if __name__ == "__main__":
    main()
