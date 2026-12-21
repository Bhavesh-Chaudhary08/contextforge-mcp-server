"""Shared helpers for MCP tool modules."""

from __future__ import annotations

from collections.abc import Callable

import anyio

from contextforge.core.exceptions import ContextForgeError
from contextforge.infrastructure.logging import get_logger
from contextforge.models.responses import ToolErrorInfo

logger = get_logger(__name__)


def fallback_error(error: ToolErrorInfo | None) -> ToolErrorInfo:
    """Return the error, or a safe internal error when no error was recorded."""
    if error is not None:
        return error
    return ToolErrorInfo(
        code="internal_error",
        message="An unexpected internal error occurred. Check the server log for details.",
    )


async def run_core[T](tool_name: str, fn: Callable[[], T]) -> tuple[T | None, ToolErrorInfo | None]:
    """Run a synchronous core operation in a worker thread.

    Expected domain errors are converted into structured error information.
    Unexpected errors are logged and replaced by a generic message; stack
    traces and internal details are never returned to the MCP client.
    """
    try:
        result = await anyio.to_thread.run_sync(fn)
    except ContextForgeError as exc:
        logger.warning("Tool '%s' returned error '%s': %s", tool_name, exc.code, exc.message)
        return None, ToolErrorInfo(code=exc.code, message=exc.message, details=exc.details)
    except Exception:
        logger.exception("Unexpected failure in tool '%s'.", tool_name)
        return None, fallback_error(None)
    return result, None
