"""Server metadata tool."""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from contextforge import __version__
from contextforge.core.runtime import ContextForgeRuntime
from contextforge.mcp.server_metadata import (
    SERVER_DESCRIPTION,
    SERVER_INSTRUCTIONS,
    SERVER_NAME,
    SERVER_TITLE,
)
from contextforge.mcp.tools.common import run_core
from contextforge.models.responses import (
    ServerInfoResponse,
    ToolDescription,
    ToolErrorInfo,
)

_READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def register_system_tools(server: MCPServer[Any], runtime: ContextForgeRuntime) -> None:
    """Register server information tools on the MCP server."""

    @server.tool(
        name="get_server_info",
        title="Get server info",
        annotations=_READ_ONLY,
    )
    async def get_server_info() -> ServerInfoResponse:
        """Return server metadata, capabilities, active configuration, and the tool list.

        Use this tool first to discover the available tools, the default model,
        the embedding model, and the active thresholds. The tool never loads
        the embedding model.
        """
        registered = await server.list_tools()
        tools = [
            ToolDescription(
                name=tool.name,
                description=tool.description or "",
                read_only=bool(tool.annotations and tool.annotations.read_only_hint),
            )
            for tool in registered
        ]

        def work() -> dict[str, Any]:
            settings = runtime.settings
            return {
                "environment": settings.environment,
                "default_model": settings.default_model,
                "embedding_model": settings.embedding_model,
                "embedding_backend": "sentence-transformers",
                "embedding_device": settings.embedding_device,
                "hf_offline": settings.hf_offline,
                "semantic_threshold": settings.semantic_threshold,
                "near_duplicate_threshold": settings.near_duplicate_threshold,
                "negation_core_threshold": settings.negation_core_threshold,
                "relevance_weights": settings.relevance_weights.as_dict(),
                "retention_weights": settings.retention_weights.as_dict(),
                "optimizer_exact_item_limit": settings.optimizer_exact_item_limit,
                "optimizer_exact_capacity_limit": settings.optimizer_exact_capacity_limit,
                "tokenizer_backends": runtime.tokenizer_factory.list_backends(),
                "limits": {
                    "max_items": settings.max_items,
                    "max_item_chars": settings.max_item_chars,
                    "max_total_chars": settings.max_total_chars,
                    "max_task_chars": settings.max_task_chars,
                },
            }

        configuration, error = await run_core("get_server_info", work)
        if error is not None or configuration is None:
            return ServerInfoResponse(
                success=False,
                error=error
                or ToolErrorInfo(code="internal_error", message="Could not read configuration."),
                name=SERVER_NAME,
                title=SERVER_TITLE,
                version=__version__,
            )
        return ServerInfoResponse(
            success=True,
            name=SERVER_NAME,
            title=SERVER_TITLE,
            version=__version__,
            description=SERVER_DESCRIPTION,
            instructions=SERVER_INSTRUCTIONS,
            tools=tools,
            capabilities={
                "transport": ["stdio"],
                "tools": {"supported": True, "count": len(tools)},
                "resources": {"supported": False},
                "prompts": {"supported": False},
                "automatic_prompt_interception": False,
                "llm_calls": False,
            },
            configuration=configuration,
        )
