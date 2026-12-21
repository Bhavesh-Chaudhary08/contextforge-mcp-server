"""Basic end-to-end example using ContextForge core services directly."""

from __future__ import annotations

import json

from contextforge.config.settings import Settings
from contextforge.core.runtime import ContextForgeRuntime
from contextforge.models.context import ContextItem, ContextRole


def main() -> None:
    """Analyze and optimize a sample prompt context."""
    settings = Settings(hf_offline=True)
    runtime = ContextForgeRuntime(settings)

    items = [
        ContextItem(
            id="sys", content="You are a careful backend architect.", role=ContextRole.SYSTEM
        ),
        ContextItem(id="api-1", content="Use FastAPI for the backend.", role=ContextRole.TASK),
        ContextItem(
            id="api-2",
            content="FastAPI should be used to implement the backend.",
            role=ContextRole.GENERAL,
        ),
        ContextItem(id="rule", content="Never log customer secrets.", role=ContextRole.MANDATORY),
        ContextItem(
            id="noise",
            content="The team had coffee before the Tuesday standup.",
            role=ContextRole.HISTORY,
        ),
    ]
    task = "Design a secure FastAPI backend service"

    analysis = runtime.analyzer.analyze(items, task=task)
    optimization = runtime.optimizer.optimize(items, budget_tokens=45, task=task)
    retention = runtime.retention_evaluator.evaluate(
        items,
        [ContextItem(id=entry.item_id, content=entry.content) for entry in optimization.retained],
    )

    output = {
        "analysis_summary": analysis.summary.model_dump(mode="json"),
        "optimization_status": optimization.status.value,
        "retained_ids": [entry.item_id for entry in optimization.retained],
        "removed": [
            {"id": entry.item_id, "reason_code": entry.reason_code.value}
            for entry in optimization.removed
        ],
        "saved_tokens": optimization.statistics.saved_tokens,
        "retention_score": retention.overall_score,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
