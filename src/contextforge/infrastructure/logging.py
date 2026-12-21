"""Logging configuration for ContextForge.

Logs always go to stderr because stdout is reserved for the MCP STDIO
transport.
"""

from __future__ import annotations

import logging
import sys


class _StderrFormatter(logging.Formatter):
    default_time_format = "%Y-%m-%dT%H:%M:%S"

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        return super().formatTime(record, datefmt)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure the ``contextforge`` logger hierarchy to write to stderr."""
    logger = logging.getLogger("contextforge")
    logger.setLevel(level.upper())
    logger.propagate = False
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_StderrFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.handlers.clear()
    logger.addHandler(handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger inside the ``contextforge`` hierarchy."""
    if name == "contextforge" or name.startswith("contextforge."):
        return logging.getLogger(name)
    return logging.getLogger(f"contextforge.{name}")
