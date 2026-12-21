"""Optimization tools: budget-aware optimization and retention evaluation."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from contextforge.core.context_utils import prepare_items
from contextforge.core.runtime import ContextForgeRuntime
from contextforge.mcp.tools.common import fallback_error, run_core
from contextforge.models.context import ContextItem
from contextforge.models.optimization import OptimizationStatus
from contextforge.models.responses import (
    EvaluateRetentionResponse,
    OptimizeContextResponse,
    ToolErrorInfo,
)

_READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)

_ITEMS_DESCRIPTION = (
    "Context items to optimize. Each item is a string or an object with at least a "
    "'content' field and optional fields: id, role, priority, mandatory, source, "
    "timestamp, depends_on, metadata."
)


def register_optimization_tools(server: MCPServer[Any], runtime: ContextForgeRuntime) -> None:
    """Register optimization and retention tools on the MCP server."""

    @server.tool(
        name="optimize_context",
        title="Optimize context for a token budget",
        annotations=_READ_ONLY,
    )
    async def optimize_context(
        items: Annotated[list[ContextItem | str], Field(description=_ITEMS_DESCRIPTION)],
        budget_tokens: Annotated[
            int,
            Field(
                description=(
                    "Maximum number of tokens for the optimized context. Must be greater "
                    "than zero. Token counts use the real tokenizer for the selected model."
                )
            ),
        ],
        task: Annotated[
            str | None,
            Field(
                description=(
                    "Optional task description used by relevance scoring. When provided, "
                    "items relevant to the task are preferred."
                )
            ),
        ] = None,
        model: Annotated[
            str | None,
            Field(
                description=(
                    "Model used for token counting. OpenAI-compatible names use tiktoken; "
                    "Hugging Face ids use the 'hf:' prefix or an 'org/model' form. Defaults "
                    "to the server default model."
                )
            ),
        ] = None,
    ) -> OptimizeContextResponse:
        """Select the most valuable context items under a token budget.

        The optimizer protects mandatory instructions, never merges conflicting
        statements, resolves non-conflicting duplicates in favor of the higher
        relevance item, keeps unique and dependent information, and preserves
        original ordering. It uses exact 0/1 knapsack dynamic programming when
        possible and a deterministic greedy approximation otherwise (reported
        with optimality_guaranteed=false). Every retained and removed item has
        an explanation. If protected instructions alone exceed the budget, the
        tool returns success=false with error code 'budget_infeasible' and no
        optimized context is produced.
        """
        result, error = await run_core(
            "optimize_context",
            lambda: runtime.optimizer.optimize(
                items, budget_tokens=budget_tokens, model=model, task=task
            ),
        )
        if error is not None or result is None:
            return OptimizeContextResponse(success=False, error=fallback_error(error))
        if result.status == OptimizationStatus.BUDGET_INFEASIBLE:
            message = (
                result.warnings[0]
                if result.warnings
                else "The requested token budget cannot be satisfied safely."
            )
            return OptimizeContextResponse(
                success=False,
                error=ToolErrorInfo(
                    code="budget_infeasible",
                    message=message,
                    details={
                        "budget_tokens": result.budget_tokens,
                        "protected_tokens": result.statistics.protected_tokens,
                        "required_tokens": result.statistics.required_tokens,
                    },
                ),
                result=result,
            )
        return OptimizeContextResponse(success=True, result=result)

    @server.tool(
        name="evaluate_retention",
        title="Evaluate information retention",
        annotations=_READ_ONLY,
    )
    async def evaluate_retention(
        original_items: Annotated[
            list[ContextItem | str],
            Field(description="The original context items before optimization."),
        ],
        retained_items: Annotated[
            list[ContextItem | str],
            Field(
                description=(
                    "The context items that were retained after optimization, for example "
                    "the content of retained items from optimize_context."
                )
            ),
        ],
    ) -> EvaluateRetentionResponse:
        """Measure how much important information survives optimization.

        Reports an overall retention score and explainable components:
        mandatory instruction retention, constraint retention, semantic
        information retention, unique information retention, and relevant
        information retention. Lists retained items, lost items with severity
        and best semantic match, protected items, and warnings about potential
        information loss. Requires the local embedding model.
        """
        settings = runtime.settings

        def work() -> EvaluateRetentionResponse:
            prepared_original = prepare_items(original_items, settings, label="original context")
            prepared_retained = prepare_items(retained_items, settings, label="retained context")
            report = runtime.retention_evaluator.evaluate(prepared_original, prepared_retained)
            return EvaluateRetentionResponse(success=True, report=report)

        result, error = await run_core("evaluate_retention", work)
        if error is not None or result is None:
            return EvaluateRetentionResponse(success=False, error=fallback_error(error))
        return result
