"""Entry point: ``python -m contextforge`` starts the STDIO MCP server."""

from __future__ import annotations

import logging
import sys

from pydantic import ValidationError

from contextforge.config.settings import get_settings
from contextforge.infrastructure.logging import configure_logging
from contextforge.mcp.server import create_server


def main() -> None:
    """Start the ContextForge MCP server over STDIO transport."""
    try:
        settings = get_settings()
    except ValidationError as exc:
        print(f"ContextForge configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    configure_logging(settings.log_level)
    logger = logging.getLogger("contextforge.__main__")
    logger.info(
        "Starting ContextForge MCP server (environment=%s, default_model=%s, transport=stdio)",
        settings.environment,
        settings.default_model,
    )
    server = create_server(settings)
    try:
        server.run("stdio")
    except KeyboardInterrupt:
        logger.info("ContextForge MCP server stopped.")
    return


if __name__ == "__main__":
    main()
