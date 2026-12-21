"""Tests for ContextOptimizer and RetentionEvaluator."""

from __future__ import annotations

import pytest

from contextforge.config.settings import Settings
from contextforge.core.exceptions import InputValidationError
from contextforge.core.optimizer import ContextOptimizer
from contextforge.core.retention_evaluator import RetentionEvaluator
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.core.token_counter_factory import TokenizerFactory
from contextforge.models.context import ContextItem, ContextRole, PriorityLevel
from contextforge.models.optimization import OptimizationStatus, RemovedReason


@pytest.fixture
def optimizer(
    test_settings: Settings,
    tokenizer_factory: TokenizerFactory,
    embedding_engine: SemanticSimilarityEngine,
) -> ContextOptimizer:
    return ContextOptimizer(test_settings, tokenizer_factory, embedding_engine)


@pytest.fixture
def evaluator(
    test_settings: Settings,
    embedding_engine: SemanticSimilarityEngine,
) -> RetentionEvaluator:
    return RetentionEvaluator(test_settings, embedding_engine)


def test_optimizer_handles_empty_context_and_invalid_budget(optimizer: ContextOptimizer) -> None:
    empty = optimizer.optimize([], budget_tokens=100)
    assert empty.status == OptimizationStatus.OK
    assert empty.feasible is True
    assert empty.optimized_context == ""
    assert empty.statistics.input_items == 0
    assert empty.warnings

    with pytest.raises(InputValidationError):
        optimizer.optimize(["Hello"], budget_tokens=0)


def test_optimizer_protects_instructions_deduplicates_and_saves_tokens(
    optimizer: ContextOptimizer,
    sample_items: list[ContextItem],
    sample_task: str,
) -> None:
    # Compute full token cost first using a large budget, then constrain tightly.
    full = optimizer.optimize(sample_items, budget_tokens=5000, task=sample_task)
    assert full.feasible is True
    assert full.statistics.duplicates_removed >= 2
    assert full.statistics.saved_tokens > 0

    budget = full.statistics.protected_tokens + 18
    constrained = optimizer.optimize(sample_items, budget_tokens=budget, task=sample_task)
    assert constrained.status == OptimizationStatus.OK
    assert constrained.feasible is True
    assert constrained.statistics.retained_tokens <= budget
    retained_ids = {item.item_id for item in constrained.retained}
    # All mandatory/system items must remain protected and retained.
    assert "sys-1" in retained_ids
    for item in constrained.retained:
        assert item.reason
    for removed in constrained.removed:
        assert removed.reason
        assert removed.reason_code in {
            RemovedReason.DUPLICATE,
            RemovedReason.INSUFFICIENT_BUDGET,
            RemovedReason.DEPENDENCY_NOT_FIT,
        }
    # Original ordering is preserved among retained items.
    indices = [item.original_index for item in constrained.retained]
    assert indices == sorted(indices)


def test_optimizer_reports_infeasible_budget_when_protected_exceeds_budget(
    optimizer: ContextOptimizer,
) -> None:
    items = [
        ContextItem(
            id="sys",
            content="Always respond in structured JSON with complete audit metadata.",
            role=ContextRole.SYSTEM,
        ),
        ContextItem(
            id="rule",
            content="Never log customer credentials or authentication secrets.",
            role=ContextRole.MANDATORY,
        ),
        ContextItem(id="extra", content="The weather was nice today."),
    ]
    result = optimizer.optimize(items, budget_tokens=3)
    assert result.status == OptimizationStatus.BUDGET_INFEASIBLE
    assert result.feasible is False
    assert result.optimized_context == ""
    assert result.retained == []
    assert result.statistics.protected_tokens > 3
    assert result.warnings


def test_optimizer_never_merges_conflicts_and_keeps_protected_duplicates(
    optimizer: ContextOptimizer,
) -> None:
    items = [
        ContextItem(id="p1", content="Use PostgreSQL for storage.", role=ContextRole.MANDATORY),
        ContextItem(id="p2", content="Use PostgreSQL for storage.", role=ContextRole.MANDATORY),
        ContextItem(id="c1", content="Use Redis for session caching."),
        ContextItem(id="c2", content="Do not use Redis for session caching."),
    ]
    result = optimizer.optimize(items, budget_tokens=500)
    assert result.feasible is True
    retained_ids = {item.item_id for item in result.retained}
    assert {"p1", "p2", "c1", "c2"}.issubset(retained_ids)
    assert result.statistics.conflicts_detected >= 1
    assert result.statistics.conflicts_preserved >= 1
    assert any("Protected duplicate pair" in w for w in result.warnings)


def test_optimizer_warns_when_budget_drops_one_side_of_conflict(
    optimizer: ContextOptimizer,
) -> None:
    items = [
        ContextItem(
            id="c1",
            content="Use FastAPI for the new backend service.",
            priority=PriorityLevel.CRITICAL,
        ),
        ContextItem(
            id="c2",
            content="Use Django for the new backend service.",
            role=ContextRole.BACKGROUND,
        ),
    ]
    # Only enough budget for the protected item (c1), forcing c2 out by budget.
    full = optimizer.optimize(items, budget_tokens=500)
    assert full.statistics.conflicts_detected >= 1
    c1_tokens = next(item.token_count for item in full.retained if item.item_id == "c1")
    tight = optimizer.optimize(items, budget_tokens=c1_tokens)
    assert tight.feasible is True
    assert any("not fully preserved" in w for w in tight.warnings)


def test_optimizer_remaps_dependencies_across_deduplication(
    optimizer: ContextOptimizer,
) -> None:
    items = [
        ContextItem(id="dup-low", content="Use PostgreSQL for storage.", role=ContextRole.GENERAL),
        ContextItem(
            id="dup-high",
            content="Use PostgreSQL for storage.",
            role=ContextRole.TASK,
            priority=PriorityLevel.HIGH,
        ),
        ContextItem(
            id="migrations",
            content="Store SQL migrations in the repository.",
            role=ContextRole.MANDATORY,
            depends_on=["dup-low"],
        ),
    ]
    result = optimizer.optimize(items, budget_tokens=500, task="Build PostgreSQL migrations")
    retained_ids = {item.item_id for item in result.retained}
    assert "dup-high" in retained_ids
    assert "migrations" in retained_ids
    assert "dup-low" not in retained_ids


def test_retention_evaluator_handles_empty_full_and_partial_loss(
    evaluator: RetentionEvaluator,
) -> None:
    empty = evaluator.evaluate([], [])
    assert empty.overall_score == 1.0
    assert empty.lost_items == []

    originals = [
        ContextItem(id="sys", content="You are a senior engineer.", role=ContextRole.SYSTEM),
        ContextItem(id="neg", content="Never commit secrets to git."),
        ContextItem(
            id="api",
            content="Use FastAPI for the backend.",
            priority=PriorityLevel.HIGH,
        ),
        ContextItem(id="weather", content="The weather was nice today."),
    ]
    full = evaluator.evaluate(originals, originals)
    assert full.overall_score == pytest.approx(1.0)
    assert full.lost_items == []
    assert full.protected_lost_item_ids == []

    # Drop the system instruction and weather note, keep a paraphrase of FastAPI.
    retained = [
        ContextItem(content="Never commit secrets to git."),
        ContextItem(content="FastAPI should be used to implement the backend."),
    ]
    partial = evaluator.evaluate(originals, retained)
    assert 0.0 < partial.overall_score < 1.0
    assert "sys" in partial.protected_lost_item_ids
    assert "api" in partial.retained_item_ids
    lost_by_id = {item.item_id: item for item in partial.lost_items}
    assert lost_by_id["sys"].severity == "critical"
    assert lost_by_id["weather"].severity == "warning"
    assert any("Protected instruction 'sys'" in w for w in partial.warnings)

    all_lost = evaluator.evaluate(originals, [])
    assert all_lost.overall_score == 0.0
    assert any("retained context is empty" in w for w in all_lost.warnings)
