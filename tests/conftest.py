"""Shared pytest configuration."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-api-snapshot",
        action="store_true",
        default=False,
        help=(
            "Rewrite tests/public_api.txt from the current public API of mlexplainer "
            "(tests/test_public_api.py). Same as MLEXPLAINER_UPDATE_API_SNAPSHOT=1."
        ),
    )
