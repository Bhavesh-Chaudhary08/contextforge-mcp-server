from typing import Any

from contextforge.config import get_settings


def get_server_info() -> dict[str, Any]:
    """Return ContextForge MCP server information and capabilities."""

    settings = get_settings()

    return {
        "name": "ContextForge",
        "version": "0.1.0",
        "environment": settings.environment,
        "capabilities": {
            "context_optimization": "planned",
            "token_counting": "planned",
            "semantic_search": "planned",
            "duplicate_detection": "planned",
            "retention_evaluation": "planned",
        },
    }
