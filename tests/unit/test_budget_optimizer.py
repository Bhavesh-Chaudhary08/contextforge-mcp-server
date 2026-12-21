"""Tests for budget-aware selection and 0/1 knapsack / greedy optimization."""

from __future__ import annotations

import pytest

from contextforge.config.settings import Settings
from contextforge.core.budget_optimizer import (
    BudgetOptimizer,
    OptimizerCandidate,
    solve_exact_knapsack,
    validate_budget,
)
from contextforge.core.exceptions import InputValidationError, OptimizationError
from contextforge.models.optimization import OptimizationStrategy, RemovedReason


def test_validate_budget_rejects_invalid_values() -> None:
    assert validate_budget(1) == 1
    assert validate_budget(500) == 500
    for bad in (0, -1, -100, True, False, "100", 12.5, None):
        with pytest.raises(InputValidationError):
            validate_budget(bad)  # type: ignore[arg-type]


def test_solve_exact_knapsack_handles_edge_cases_and_finds_optimum() -> None:
    with pytest.raises(OptimizationError):
        solve_exact_knapsack([], -1)
    assert solve_exact_knapsack([], 10) == []

    # Zero-token items are kept even when capacity is zero.
    zero_only = [
        OptimizerCandidate(item_id="z", original_index=0, tokens=0, value=0.2),
        OptimizerCandidate(item_id="a", original_index=1, tokens=5, value=0.9),
    ]
    assert solve_exact_knapsack(zero_only, 0) == ["z"]

    # Classic knapsack counterexample to greedy value-density:
    # item-1: weight 6, value 0.60 (density 0.10)
    # item-2: weight 5, value 0.45 (density 0.09)
    # item-3: weight 5, value 0.45 (density 0.09)
    # Budget 10 -> greedy picks item-1 (value 0.60), exact picks item-2 + item-3 (value 0.90).
    candidates = [
        OptimizerCandidate(item_id="z0", original_index=0, tokens=0, value=0.10),
        OptimizerCandidate(item_id="big", original_index=1, tokens=6, value=0.60),
        OptimizerCandidate(item_id="too-big", original_index=2, tokens=20, value=0.99),
        OptimizerCandidate(item_id="left", original_index=3, tokens=5, value=0.45),
        OptimizerCandidate(item_id="right", original_index=4, tokens=5, value=0.45),
    ]
    assert solve_exact_knapsack(candidates, 10) == ["z0", "left", "right"]


def test_budget_optimizer_validates_candidates_and_empty_input() -> None:
    optimizer = BudgetOptimizer(Settings())
    empty = optimizer.select([], 50)
    assert empty.feasible is True
    assert empty.selected_ids == []
    assert empty.tokens_used == 0

    with pytest.raises(InputValidationError):
        optimizer.select(
            [
                OptimizerCandidate(item_id="dup", original_index=0, tokens=5, value=0.5),
                OptimizerCandidate(item_id="dup", original_index=1, tokens=5, value=0.5),
            ],
            50,
        )

    with pytest.raises(OptimizationError):
        optimizer.select(
            [OptimizerCandidate(item_id="neg", original_index=0, tokens=-1, value=0.5)],
            50,
        )


def test_budget_optimizer_protects_items_and_reports_infeasible_budget() -> None:
    optimizer = BudgetOptimizer(Settings())
    candidates = [
        OptimizerCandidate(item_id="dep", original_index=0, tokens=12, value=0.2),
        OptimizerCandidate(
            item_id="sys",
            original_index=1,
            tokens=15,
            value=0.9,
            protected=True,
            depends_on=("dep",),
        ),
        OptimizerCandidate(item_id="opt", original_index=2, tokens=10, value=0.5),
    ]
    infeasible = optimizer.select(candidates, budget_tokens=20)
    assert infeasible.feasible is False
    assert infeasible.strategy is None
    assert infeasible.selected_ids == []
    assert infeasible.protected_tokens == 15
    assert infeasible.required_tokens == 27
    assert infeasible.warnings
    assert "cannot be satisfied safely" in infeasible.warnings[0]

    # When only protected items + their dependencies exist and fit, all are retained.
    only_protected = optimizer.select(candidates[:2], budget_tokens=30)
    assert only_protected.feasible is True
    assert only_protected.strategy == OptimizationStrategy.EXACT_KNAPSACK
    assert only_protected.optimality_guaranteed is True
    assert only_protected.selected_ids == ["dep", "sys"]
    assert "Required dependency" in only_protected.selected_reasons["dep"]
    assert "Protected instruction" in only_protected.selected_reasons["sys"]


def test_budget_optimizer_exact_knapsack_all_fit_and_subset() -> None:
    optimizer = BudgetOptimizer(Settings())
    candidates = [
        OptimizerCandidate(item_id="a", original_index=0, tokens=6, value=0.60),
        OptimizerCandidate(item_id="b", original_index=1, tokens=5, value=0.45),
        OptimizerCandidate(item_id="c", original_index=2, tokens=5, value=0.45),
    ]
    all_fit = optimizer.select(candidates, budget_tokens=20)
    assert all_fit.feasible is True
    assert all_fit.strategy == OptimizationStrategy.EXACT_KNAPSACK
    assert all_fit.selected_ids == ["a", "b", "c"]
    assert all_fit.removed == []

    exact_subset = optimizer.select(candidates, budget_tokens=10)
    assert exact_subset.feasible is True
    assert exact_subset.strategy == OptimizationStrategy.EXACT_KNAPSACK
    assert exact_subset.optimality_guaranteed is True
    assert exact_subset.selected_ids == ["b", "c"]
    assert exact_subset.tokens_used == 10
    assert [r.item_id for r in exact_subset.removed] == ["a"]
    assert exact_subset.removed[0].reason_code == RemovedReason.INSUFFICIENT_BUDGET


def test_budget_optimizer_greedy_fallback_for_large_inputs() -> None:
    settings = Settings(optimizer_exact_item_limit=2, optimizer_exact_capacity_limit=50)
    optimizer = BudgetOptimizer(settings)
    candidates = [
        OptimizerCandidate(item_id="low", original_index=0, tokens=10, value=0.10),
        OptimizerCandidate(item_id="mid", original_index=1, tokens=10, value=0.50),
        OptimizerCandidate(item_id="high", original_index=2, tokens=10, value=0.90),
    ]
    outcome = optimizer.select(candidates, budget_tokens=20)
    assert outcome.feasible is True
    assert outcome.strategy == OptimizationStrategy.GREEDY_APPROXIMATION
    assert outcome.optimality_guaranteed is False
    assert outcome.selected_ids == ["mid", "high"]
    assert [r.item_id for r in outcome.removed] == ["low"]
    assert any("not guaranteed globally optimal" in w for w in outcome.warnings)


def test_budget_optimizer_handles_dependencies_cycles_and_unknown_deps() -> None:
    optimizer = BudgetOptimizer(Settings())
    candidates = [
        OptimizerCandidate(
            item_id="base",
            original_index=0,
            tokens=5,
            value=0.3,
            depends_on=("base", "missing"),
        ),
        OptimizerCandidate(
            item_id="feature",
            original_index=1,
            tokens=5,
            value=0.8,
            depends_on=("base",),
        ),
        OptimizerCandidate(
            item_id="heavy",
            original_index=2,
            tokens=50,
            value=0.9,
            depends_on=("cycle-a",),
        ),
        OptimizerCandidate(
            item_id="cycle-a",
            original_index=3,
            tokens=4,
            value=0.2,
            depends_on=("cycle-b",),
        ),
        OptimizerCandidate(
            item_id="cycle-b",
            original_index=4,
            tokens=4,
            value=0.2,
            depends_on=("cycle-a",),
        ),
    ]
    outcome = optimizer.select(candidates, budget_tokens=15)
    assert outcome.feasible is True
    assert outcome.strategy == OptimizationStrategy.DEPENDENCY_GREEDY
    assert outcome.optimality_guaranteed is False
    assert "base" in outcome.selected_ids
    assert "feature" in outcome.selected_ids
    removed_reasons = {r.item_id: r.reason_code for r in outcome.removed}
    assert removed_reasons["heavy"] == RemovedReason.DEPENDENCY_NOT_FIT
    assert any("unknown item 'missing'" in w for w in outcome.warnings)
    assert any("dependency cycle" in w for w in outcome.warnings)
