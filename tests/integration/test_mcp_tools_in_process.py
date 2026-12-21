"""In-process MCP server tests for error paths, offline models, and tool responses."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from contextforge.config.settings import Settings
from contextforge.mcp.server import create_server


def _decode_call_result(raw: CallToolResult) -> dict[str, Any]:
    if isinstance(raw.structured_content, dict):
        return raw.structured_content
    for item in raw.content:
        if isinstance(item, TextContent):
            parsed: dict[str, Any] = json.loads(item.text)
            return parsed
    raise AssertionError(f"Unexpected call_tool return format: {raw!r}")


async def test_inprocess_server_reports_unavailable_embedding_model_cleanly() -> None:
    settings = Settings(
        embedding_model="contextforge-nonexistent-model-xyz",
        hf_offline=True,
    )
    server: MCPServer[Any] = create_server(settings)

    info = _decode_call_result(await server.call_tool("get_server_info", {}))
    assert info["success"] is True

    # Token counting and instruction protection do not require the embedding model.
    tokens = _decode_call_result(
        await server.call_tool("count_tokens", {"text": "Hello world", "model": "gpt-4o-mini"})
    )
    assert tokens["success"] is True
    assert tokens["total_tokens"] == 2

    protected = _decode_call_result(
        await server.call_tool("protect_instructions", {"items": ["Never log secrets."]})
    )
    assert protected["success"] is True
    assert protected["report"]["protected_count"] == 1

    # Semantic tools fail cleanly with structured embedding_model_unavailable errors.
    for tool_name, args in (
        ("analyze_context", {"items": ["Hello"]}),
        ("detect_duplicates", {"items": ["Hello", "Hello"]}),
        ("detect_conflicts", {"items": ["Use A.", "Do not use A."]}),
        ("score_context_relevance", {"items": ["Hello", "World"]}),
        ("prioritize_context", {"items": ["Hello", "World"]}),
        ("optimize_context", {"items": ["Hello", "World"], "budget_tokens": 20}),
        ("evaluate_retention", {"original_items": ["Hello", "World"], "retained_items": ["World"]}),
    ):
        payload = _decode_call_result(await server.call_tool(tool_name, args))
        assert payload["success"] is False
        assert payload["error"]["code"] == "embedding_model_unavailable"


async def test_inprocess_server_handles_empty_and_invalid_tool_inputs() -> None:
    server = create_server(Settings(hf_offline=True, embedding_cache_size=64))

    no_text_or_items = _decode_call_result(await server.call_tool("count_tokens", {}))
    assert no_text_or_items["success"] is False
    assert no_text_or_items["error"]["code"] == "invalid_input"

    empty_scores = _decode_call_result(
        await server.call_tool("score_context_relevance", {"items": []})
    )
    assert empty_scores["success"] is True
    assert empty_scores["scores"] == []
    assert empty_scores["warnings"]

    empty_priority = _decode_call_result(
        await server.call_tool("prioritize_context", {"items": []})
    )
    assert empty_priority["success"] is True
    assert empty_priority["prioritized"] == []
    assert empty_priority["warnings"]

    empty_opt = _decode_call_result(
        await server.call_tool("optimize_context", {"items": [], "budget_tokens": 50})
    )
    assert empty_opt["success"] is True
    assert empty_opt["result"]["optimized_context"] == ""
