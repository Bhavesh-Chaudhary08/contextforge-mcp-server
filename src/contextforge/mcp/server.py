from typing import Literal, cast

from mcp.server import MCPServer

from contextforge.config import get_settings

settings = get_settings()

allowed_log_levels = {
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
}

configured_log_level = settings.log_level.upper()

if configured_log_level not in allowed_log_levels:
    raise ValueError(
        f"Invalid log level: {settings.log_level}. "
        f"Allowed values: {', '.join(sorted(allowed_log_levels))}"
    )

server = MCPServer(
    name="ContextForge",
    title="ContextForge MCP Server",
    version="0.1.0",
    description=(
        "An intelligent context engineering MCP server "
        "for optimizing, analyzing, and managing LLM context."
    ),
    instructions=(
        "Use ContextForge tools to analyze and optimize context. "
        "Choose the appropriate tool based on the user's request."
    ),
    log_level=cast(
        Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        configured_log_level,
    ),
)
