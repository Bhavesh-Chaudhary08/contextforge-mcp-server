"""Example demonstrating conflict-aware optimization and retention evaluation."""

from __future__ import annotations

import json

from contextforge.config.settings import Settings
from contextforge.core.runtime import ContextForgeRuntime
from contextforge.models.context import ContextItem, ContextRole, PriorityLevel


def main() -> None:
    """Optimize a context containing duplicates, constraints, and conflicting choices."""
    runtime = ContextForgeRuntime(Settings(hf_offline=True))
    items = [
        ContextItem(
            id="sys",
            content="Always produce deterministic, well-typed Python 3.12 code.",
            role=ContextRole.SYSTEM,
        ),
        ContextItem(
            id="db-primary",
            content="Use PostgreSQL for primary transactional storage.",
            priority=PriorityLevel.HIGH,
        ),
        ContextItem(
            id="db-dup",
            content="PostgreSQL should be used for primary transactional storage.",
            role=ContextRole.GENERAL,
        ),
        ContextItem(
            id="cache-a",
            content="Use Redis for session caching.",
            role=ContextRole.TASK,
        ),
        ContextItem(
            id="cache-b",
            content="Do not use Redis for session caching.",
            role=ContextRole.TASK,
        ),
        ContextItem(
            id="trivia",
            content="Yesterday's lunch meeting ran ten minutes late.",
            role=ContextRole.HISTORY,
        ),
    ]

    result = runtime.optimizer.optimize(
        items,
        budget_tokens=48,
        task="Build a Python 3.12 backend with PostgreSQL",
    )
    retention = runtime.retention_evaluator.evaluate(
        items,
        [ContextItem(id=entry.item_id, content=entry.content) for entry in result.retained],
    )

    summary = {
        "feasible": result.feasible,
        "strategy": result.statistics.strategy.value if result.statistics.strategy else None,
        "optimality_guaranteed": result.statistics.optimality_guaranteed,
        "retained_ids": [entry.item_id for entry in result.retained],
        "removed": [
            {"id": entry.item_id, "reason": entry.reason_code.value} for entry in result.removed
        ],
        "conflicts_detected": result.statistics.conflicts_detected,
        "conflicts_preserved": result.statistics.conflicts_preserved,
        "saved_tokens": result.statistics.saved_tokens,
        "retention_score": retention.overall_score,
        "warnings": result.warnings,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
