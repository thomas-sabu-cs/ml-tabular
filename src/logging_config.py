"""Centralized logging setup for CLI entry points."""

from __future__ import annotations

import logging
import sys
from typing import Any


def setup_logging(level: str | int = "INFO", *, force: bool = True) -> None:
    """
    Configure the root logger for console output.

    Parameters
    ----------
    level
        Log level name (for example ``DEBUG``) or numeric level.
    force
        If True, reconfigure even if handlers already exist (Python 3.8+).
    """
    if isinstance(level, str):
        numeric_level = getattr(logging, level.upper(), logging.INFO)
    else:
        numeric_level = int(level)

    kwargs: dict[str, Any] = {
        "level": numeric_level,
        "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        "datefmt": "%Y-%m-%d %H:%M:%S",
        "stream": sys.stdout,
    }
    if sys.version_info >= (3, 8):
        kwargs["force"] = force
    logging.basicConfig(**kwargs)
