"""Semantic tools: conflict-aware duplicate detection and conflict detection."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from contextforge.core.runtime import ContextForgeRuntime
from contextforge.mcp.tools.common import fallback_error, run_core
from contextforge.models.context import ContextItem
from contextforge.models.responses import (
    DetectConflictsResponse,
    DetectDuplicatesResponse,
)

_READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)

_ITEMS_DESCRIPTION = (
    "Context items to analyze. Each item is a string or an object with at least a "
    "'content' field and optional fields: id, role, priority, mandatory, source, "
    "timestamp, depends_on, metadata."
)


def register_semantic_tools(server: MCPServer[Any], runtime: ContextForgeRuntime) -> None:
    """Register duplicate and conflict detection tools on the MCP server."""

    @server.tool(
        name="detect_duplicates",
        title="Detect duplicate context",
        annotations=_READ_ONLY,
    )
    async def detect_duplicates(
        items: Annotated[list[ContextItem | str], Field(description=_ITEMS_DESCRIPTION)],
    ) -> DetectDuplicatesResponse:
        """Detect exact, normalized, near, semantic, and partial-overlap duplicates.

        Each pair reports both texts, the similarity score, the classification,
        and a recommended action. Every non-exact candidate pair is checked for
        contradictions first: conflicting statements receive
        'keep_both_conflict' and are never marked for removal. Partial overlaps
        receive 'merge_manually'.
        """
        result, error = await run_core(
            "detect_duplicates", lambda: runtime.analyzer.detect_duplicates(items)
        )
        if error is not None or result is None:
            return DetectDuplicatesResponse(success=False, error=fallback_error(error))
        return DetectDuplicatesResponse(
            success=True,
            embedding_model=runtime.similarity_engine.model_name,
            pairs=result.pairs,
            total_pairs=result.total_pairs,
            conflict_blocked=result.conflict_blocked,
            warnings=result.warnings,
        )

    @server.tool(
        name="detect_conflicts",
        title="Detect conflicting context",
        annotations=_READ_ONLY,
    )
    async def detect_conflicts(
        items: Annotated[list[ContextItem | str], Field(description=_ITEMS_DESCRIPTION)],
    ) -> DetectConflictsResponse:
        """Detect contradictions, incompatible constraints, and competing instructions.

        Direct contradictions (explicit negation or opposite directives on the
        same topic) and incompatible numeric bounds are marked as direct.
        Different choices in the same directive form are reported as competing
        instructions or potential conflicts, not as direct contradictions. Both
        statements are always preserved; the tool only reports conflicts with
        confidence and evidence.
        """
        result, error = await run_core(
            "detect_conflicts", lambda: runtime.analyzer.detect_conflicts(items)
        )
        if error is not None or result is None:
            return DetectConflictsResponse(success=False, error=fallback_error(error))
        return DetectConflictsResponse(
            success=True,
            conflicts=result.conflicts,
            total=result.total,
            direct_count=result.direct_count,
            potential_count=result.potential_count,
        )
