"""Shared pytest CLI options for Fluencieer local-server tests."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--url",
        action="append",
        default=[],
        help="GitHub Issue/PR URL(s) for live private-repo test (repeatable or comma-separated).",
    )
