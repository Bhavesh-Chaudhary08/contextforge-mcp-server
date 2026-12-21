"""MCP server assembly for ContextForge."""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from contextforge import __version__
from contextforge.config.settings import Settings, get_settings
from contextforge.core.runtime import ContextForgeRuntime
from contextforge.mcp.server_metadata import (
    SERVER_DESCRIPTION,
    SERVER_INSTRUCTIONS,
    SERVER_NAME,
    SERVER_TITLE,
)
from contextforge.mcp.tools.analysis_tools import register_analysis_tools
from contextforge.mcp.tools.optimization_tools import register_optimization_tools
from contextforge.mcp.tools.semantic_tools import register_semantic_tools
from contextforge.mcp.tools.system import register_system_tools
from contextforge.mcp.tools.token_tools import register_token_tools


def create_server(settings: Settings | None = None) -> MCPServer[Any]:
    """Create and configure the ContextForge MCP server with all tools registered."""
    resolved_settings = settings or get_settings()
    runtime = ContextForgeRuntime(resolved_settings)
    server: MCPServer[Any] = MCPServer(
        name=SERVER_NAME,
        title=SERVER_TITLE,
        version=__version__,
        description=SERVER_DESCRIPTION,
        instructions=SERVER_INSTRUCTIONS,
        log_level=resolved_settings.log_level,
    )
    register_system_tools(server, runtime)
    register_token_tools(server, runtime)
    register_semantic_tools(server, runtime)
    register_analysis_tools(server, runtime)
    register_optimization_tools(server, runtime)
    return server
