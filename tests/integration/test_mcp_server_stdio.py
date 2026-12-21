"""End-to-end integration tests for the ContextForge MCP server over STDIO."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import mcp.types as types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

EXPECTED_TOOLS = {
    "get_server_info",
    "count_tokens",
    "analyze_context",
    "detect_duplicates",
    "detect_conflicts",
    "score_context_relevance",
    "prioritize_context",
    "protect_instructions",
    "optimize_context",
    "evaluate_retention",
}


def _extract_json(result: types.CallToolResult) -> dict[str, Any]:
    if isinstance(result.structured_content, dict):
        return result.structured_content
    for block in result.content:
        if isinstance(block, types.TextContent):
            parsed: dict[str, Any] = json.loads(block.text)
            return parsed
    raise AssertionError(f"Tool result did not include JSON content: {result}")


async def test_stdio_server_discovery_and_full_pipeline(
    sample_items: list[Any],
    sample_task: str,
) -> None:
    env = dict(os.environ)
    env["CONTEXTFORGE_LOG_LEVEL"] = "WARNING"
    env["CONTEXTFORGE_HF_OFFLINE"] = "true"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "contextforge"],
        env=env,
        cwd=Path(__file__).resolve().parents[2],
    )
    items_payload = [item.model_dump(mode="json") for item in sample_items]

    async with (
        stdio_client(params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        init_result = await session.initialize()
        assert init_result.server_info.name == "contextforge"
        assert init_result.instructions is not None

        listed = await session.list_tools()
        tool_names = {tool.name for tool in listed.tools}
        assert EXPECTED_TOOLS.issubset(tool_names)
        for tool in listed.tools:
            assert tool.description

        info = _extract_json(await session.call_tool("get_server_info", {}))
        assert info["success"] is True
        assert info["capabilities"]["automatic_prompt_interception"] is False
        assert info["capabilities"]["llm_calls"] is False

        tokens = _extract_json(
            await session.call_tool(
                "count_tokens",
                {"items": items_payload, "model": "gpt-4o-mini"},
            )
        )
        assert tokens["success"] is True
        assert tokens["backend"] == "tiktoken"
        assert tokens["total_tokens"] > 0

        bad_tokens = _extract_json(
            await session.call_tool(
                "count_tokens",
                {"text": "Hello", "model": "unknown-model-xyz"},
            )
        )
        assert bad_tokens["success"] is False
        assert bad_tokens["error"]["code"] == "unsupported_model"

        analysis = _extract_json(
            await session.call_tool(
                "analyze_context",
                {"items": items_payload, "task": sample_task},
            )
        )
        assert analysis["success"] is True
        report = analysis["report"]
        assert report["summary"]["total_items"] == len(sample_items)
        assert report["summary"]["duplicate_pairs"] >= 2

        dups = _extract_json(await session.call_tool("detect_duplicates", {"items": items_payload}))
        assert dups["success"] is True
        assert dups["total_pairs"] >= 2

        conflicts = _extract_json(
            await session.call_tool(
                "detect_conflicts",
                {
                    "items": [
                        "Use PostgreSQL for primary storage.",
                        "Do not use PostgreSQL for primary storage.",
                    ]
                },
            )
        )
        assert conflicts["success"] is True
        assert conflicts["direct_count"] == 1

        relevance = _extract_json(
            await session.call_tool(
                "score_context_relevance",
                {"items": items_payload, "task": sample_task},
            )
        )
        assert relevance["success"] is True
        assert len(relevance["scores"]) == len(sample_items)

        prioritized = _extract_json(
            await session.call_tool(
                "prioritize_context",
                {"items": items_payload, "task": sample_task},
            )
        )
        assert prioritized["success"] is True
        assert len(prioritized["prioritized"]) == len(sample_items)

        protected = _extract_json(
            await session.call_tool("protect_instructions", {"items": items_payload})
        )
        assert protected["success"] is True
        assert protected["report"]["protected_count"] >= 3

        protected_tokens = report["tokens"]["total_tokens"]
        budget = max(1, protected_tokens - 10)
        optimized = _extract_json(
            await session.call_tool(
                "optimize_context",
                {
                    "items": items_payload,
                    "budget_tokens": budget,
                    "task": sample_task,
                },
            )
        )
        assert optimized["success"] is True
        opt_result = optimized["result"]
        assert opt_result["feasible"] is True
        assert opt_result["statistics"]["retained_tokens"] <= budget
        assert opt_result["statistics"]["saved_tokens"] > 0

        retained_texts = [entry["content"] for entry in opt_result["retained"]]
        retention = _extract_json(
            await session.call_tool(
                "evaluate_retention",
                {
                    "original_items": items_payload,
                    "retained_items": retained_texts,
                },
            )
        )
        assert retention["success"] is True
        assert retention["report"]["protected_lost_item_ids"] == []
        assert retention["report"]["overall_score"] >= 0.8

        infeasible = _extract_json(
            await session.call_tool(
                "optimize_context",
                {"items": items_payload, "budget_tokens": 2},
            )
        )
        assert infeasible["success"] is False
        assert infeasible["error"]["code"] == "budget_infeasible"
