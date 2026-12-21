"""Analysis tools: full analysis, relevance scoring, prioritization, protection."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from contextforge.core.runtime import ContextForgeRuntime
from contextforge.mcp.tools.common import fallback_error, run_core
from contextforge.models.context import ContextItem
from contextforge.models.responses import (
    AnalyzeContextResponse,
    PrioritizeContextResponse,
    ProtectInstructionsResponse,
    ScoreRelevanceResponse,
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

_TASK_DESCRIPTION = (
    "Optional task or question description. When provided, task relevance is scored "
    "against it and highly relevant items are categorized as task_information."
)


def register_analysis_tools(server: MCPServer[Any], runtime: ContextForgeRuntime) -> None:
    """Register context analysis tools on the MCP server."""

    @server.tool(
        name="analyze_context",
        title="Analyze context",
        annotations=_READ_ONLY,
    )
    async def analyze_context(
        items: Annotated[list[ContextItem | str], Field(description=_ITEMS_DESCRIPTION)],
        task: Annotated[str | None, Field(description=_TASK_DESCRIPTION)] = None,
        model: Annotated[
            str | None,
            Field(
                description=("Model used for token counting. Defaults to the server default model.")
            ),
        ] = None,
    ) -> AnalyzeContextResponse:
        """Run the full read-only context analysis pipeline.

        Combines token counting, instruction protection, conflict-aware
        duplicate detection, conflict detection, multi-signal relevance
        scoring, and prioritization into one structured report. The context is
        never modified. Requires the local embedding model for semantic
        signals; if it is unavailable, a structured
        'embedding_model_unavailable' error is returned.
        """
        result, error = await run_core(
            "analyze_context",
            lambda: runtime.analyzer.analyze(items, model=model, task=task),
        )
        if error is not None or result is None:
            return AnalyzeContextResponse(success=False, error=fallback_error(error))
        return AnalyzeContextResponse(success=True, report=result)

    @server.tool(
        name="score_context_relevance",
        title="Score context relevance",
        annotations=_READ_ONLY,
    )
    async def score_context_relevance(
        items: Annotated[list[ContextItem | str], Field(description=_ITEMS_DESCRIPTION)],
        task: Annotated[str | None, Field(description=_TASK_DESCRIPTION)] = None,
    ) -> ScoreRelevanceResponse:
        """Score each context item with an explainable multi-signal relevance score.

        Signals: task relevance, role importance, recency, mandatory status,
        uniqueness (diversity), instruction priority, dependencies, and
        user-provided priority. Weights are configurable and returned with
        every score. Each score includes component values and an explanation.
        Signals without data (for example no task text) are excluded and their
        weight is redistributed.
        """
        settings = runtime.settings

        def work() -> ScoreRelevanceResponse:
            scores, cleaned_task = runtime.analyzer.score_relevance(items, task)
            warnings: list[str] = []
            if not items:
                warnings.append("The context is empty; no items were scored.")
            return ScoreRelevanceResponse(
                success=True,
                task=cleaned_task,
                scores=scores,
                configured_weights=settings.relevance_weights.as_dict(),
                warnings=warnings,
            )

        result, error = await run_core("score_context_relevance", work)
        if error is not None or result is None:
            return ScoreRelevanceResponse(success=False, error=fallback_error(error))
        return result

    @server.tool(
        name="prioritize_context",
        title="Prioritize context",
        annotations=_READ_ONLY,
    )
    async def prioritize_context(
        items: Annotated[list[ContextItem | str], Field(description=_ITEMS_DESCRIPTION)],
        task: Annotated[str | None, Field(description=_TASK_DESCRIPTION)] = None,
    ) -> PrioritizeContextResponse:
        """Rank context items into priority categories.

        Categories: system_instruction, mandatory_constraint, user_preference,
        task_information, relevant_history, general_background, low_relevance.
        Each item keeps its original_index and content. Items are ranked by
        category, then by relevance score, then by original position.
        """
        result, error = await run_core(
            "prioritize_context", lambda: runtime.analyzer.prioritize(items, task)
        )
        if error is not None or result is None:
            return PrioritizeContextResponse(success=False, error=fallback_error(error))
        prioritized, cleaned_task = result
        warnings: list[str] = []
        if not items:
            warnings.append("The context is empty; no items were prioritized.")
        return PrioritizeContextResponse(
            success=True,
            task=cleaned_task,
            prioritized=prioritized,
            warnings=warnings,
        )

    @server.tool(
        name="protect_instructions",
        title="Protect instructions",
        annotations=_READ_ONLY,
    )
    async def protect_instructions(
        items: Annotated[list[ContextItem | str], Field(description=_ITEMS_DESCRIPTION)],
    ) -> ProtectInstructionsResponse:
        """Identify instructions that must be protected during optimization.

        An item is protected when it has the system or mandatory role, the
        mandatory flag, metadata.protected=true, high or critical priority,
        explicit constraint patterns (must, never, always, required, prohibited,
        numeric bounds, ...), or starts with a negative directive (do not,
        never, avoid, ...). Returns protected ids, reasons, evidence, and an
        explanation for every item. Does not need the embedding model.
        """
        result, error = await run_core(
            "protect_instructions", lambda: runtime.analyzer.protect_instructions(items)
        )
        if error is not None or result is None:
            return ProtectInstructionsResponse(success=False, error=fallback_error(error))
        return ProtectInstructionsResponse(success=True, report=result)
