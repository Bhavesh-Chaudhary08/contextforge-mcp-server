"""Budget-aware selection of context items.

Selection uses 0/1 knapsack dynamic programming (exact, globally optimal) when
the candidate set has no internal dependencies and stays inside the configured
limits. Larger inputs and dependency graphs use a deterministic greedy
approximation that reports ``optimality_guaranteed=False``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from contextforge.config.settings import Settings
from contextforge.core.exceptions import InputValidationError, OptimizationError
from contextforge.models.optimization import OptimizationStrategy, RemovedReason


@dataclass(frozen=True)
class OptimizerCandidate:
    """An item eligible for selection after duplicate removal."""

    item_id: str
    original_index: int
    tokens: int
    value: float
    protected: bool = False
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class SelectionRemoval:
    """An item not selected by the budget optimizer."""

    item_id: str
    reason_code: RemovedReason
    explanation: str


@dataclass(frozen=True)
class SelectionOutcome:
    """Result of budget selection."""

    feasible: bool
    strategy: OptimizationStrategy | None
    optimality_guaranteed: bool
    selected_ids: list[str] = field(default_factory=list)
    selected_reasons: dict[str, str] = field(default_factory=dict)
    removed: list[SelectionRemoval] = field(default_factory=list)
    tokens_used: int = 0
    protected_tokens: int = 0
    required_tokens: int = 0
    warnings: list[str] = field(default_factory=list)


def validate_budget(budget_tokens: int) -> int:
    """Validate that the token budget is a positive integer."""
    if isinstance(budget_tokens, bool) or not isinstance(budget_tokens, int):
        raise InputValidationError(
            "budget_tokens must be a positive integer.",
            details={"budget_tokens": budget_tokens},
        )
    if budget_tokens <= 0:
        raise InputValidationError(
            "budget_tokens must be greater than zero.",
            details={"budget_tokens": budget_tokens},
        )
    return budget_tokens


def _has_cycle(deps: dict[str, list[str]]) -> bool:
    state: dict[str, int] = {}

    def visit(node: str) -> bool:
        current = state.get(node, 0)
        if current == 1:
            return True
        if current == 2:
            return False
        state[node] = 1
        for neighbor in deps.get(node, []):
            if visit(neighbor):
                return True
        state[node] = 2
        return False

    return any(visit(node) for node in deps)


def solve_exact_knapsack(candidates: Sequence[OptimizerCandidate], capacity: int) -> list[str]:
    """Solve 0/1 knapsack exactly with dynamic programming.

    Returns the item ids maximizing total value with total token cost at most
    ``capacity``. Ties prefer items that appear earlier in ``candidates``.
    """
    if capacity < 0:
        raise OptimizationError("Knapsack capacity must not be negative.")
    if not candidates:
        return []
    total_tokens = sum(candidate.tokens for candidate in candidates)
    cap = min(capacity, total_tokens)
    if cap <= 0:
        return [candidate.item_id for candidate in candidates if candidate.tokens == 0]
    count = len(candidates)
    dp = np.zeros(cap + 1, dtype=np.float64)
    take = np.zeros((count, cap + 1), dtype=bool)
    for index, candidate in enumerate(candidates):
        weight = candidate.tokens
        value = candidate.value
        if weight <= 0:
            take[index, :] = True
            dp += value
            continue
        if weight > cap:
            continue
        gain = dp[: cap + 1 - weight] + value
        target = dp[weight:]
        better = np.asarray(gain > target + 1e-12, dtype=bool)
        take[index, weight:] = better
        target[better] = gain[better]
    chosen: list[str] = []
    remaining = cap
    for index in range(count - 1, -1, -1):
        if take[index, remaining]:
            chosen.append(candidates[index].item_id)
            remaining -= max(0, candidates[index].tokens)
    chosen.reverse()
    return chosen


class BudgetOptimizer:
    """Selects the most valuable items under a token budget."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def select(
        self, candidates: Sequence[OptimizerCandidate], budget_tokens: int
    ) -> SelectionOutcome:
        """Select items under the budget while protecting mandatory instructions."""
        budget = validate_budget(budget_tokens)
        candidate_list = list(candidates)
        known: dict[str, OptimizerCandidate] = {}
        for candidate in candidate_list:
            if candidate.item_id in known:
                raise InputValidationError(f"Duplicate candidate item id '{candidate.item_id}'.")
            if candidate.tokens < 0:
                raise OptimizationError(f"Item '{candidate.item_id}' has a negative token count.")
            known[candidate.item_id] = candidate
        if not candidate_list:
            return SelectionOutcome(
                feasible=True,
                strategy=None,
                optimality_guaranteed=False,
                tokens_used=0,
                protected_tokens=0,
                required_tokens=0,
            )

        warnings: list[str] = []
        deps: dict[str, list[str]] = {}
        for candidate in candidate_list:
            valid_deps: list[str] = []
            for dependency in candidate.depends_on:
                if dependency == candidate.item_id:
                    continue
                if dependency in known:
                    valid_deps.append(dependency)
                else:
                    warnings.append(
                        f"Item '{candidate.item_id}' depends on unknown item '{dependency}'; "
                        "the dependency was ignored."
                    )
            deps[candidate.item_id] = valid_deps
        if _has_cycle(deps):
            warnings.append(
                "A dependency cycle was detected; cyclic dependencies are treated as one group."
            )

        def closure(start_ids: Iterable[str]) -> set[str]:
            result: set[str] = set()
            stack = [item_id for item_id in start_ids if item_id in known]
            while stack:
                current = stack.pop()
                if current in result:
                    continue
                result.add(current)
                stack.extend(dep for dep in deps[current] if dep not in result)
            return result

        protected_ids = [c.item_id for c in candidate_list if c.protected]
        protected_set = set(protected_ids)
        protected_tokens = sum(known[item_id].tokens for item_id in protected_ids)
        protected_closures: dict[str, set[str]] = {
            item_id: closure([item_id]) for item_id in protected_ids
        }
        locked: set[str] = (
            set().union(*protected_closures.values()) if protected_closures else set()
        )
        locked_tokens = sum(known[item_id].tokens for item_id in locked)

        if locked_tokens > budget:
            warnings.insert(
                0,
                f"Protected instructions and their dependencies require {locked_tokens} tokens, "
                f"which exceeds the budget of {budget} tokens. The budget cannot be satisfied "
                "safely; increase the budget or explicitly remove protected instructions.",
            )
            return SelectionOutcome(
                feasible=False,
                strategy=None,
                optimality_guaranteed=False,
                protected_tokens=protected_tokens,
                required_tokens=locked_tokens,
                warnings=warnings,
            )

        selected_reasons: dict[str, str] = {}
        for item_id in protected_ids:
            selected_reasons[item_id] = (
                "Protected instruction: retained regardless of budget and relevance."
            )
        for item_id in sorted(locked - protected_set):
            owners = sorted(
                protected_id
                for protected_id, members in protected_closures.items()
                if item_id in members
            )
            selected_reasons[item_id] = (
                "Required dependency of protected item(s): " + ", ".join(owners) + "."
            )

        free = [c for c in candidate_list if c.item_id not in locked]
        free_ids = {c.item_id for c in free}
        free_deps: dict[str, list[str]] = {
            item_id: [dep for dep in deps[item_id] if dep in free_ids] for item_id in free_ids
        }
        has_free_deps = any(free_deps.values())
        remaining_budget = budget - locked_tokens
        selected_ids: set[str] = set(locked)
        removed: list[SelectionRemoval] = []

        if not free:
            return SelectionOutcome(
                feasible=True,
                strategy=OptimizationStrategy.EXACT_KNAPSACK,
                optimality_guaranteed=True,
                selected_ids=sorted(
                    selected_ids, key=lambda item_id: known[item_id].original_index
                ),
                selected_reasons=selected_reasons,
                removed=[],
                tokens_used=locked_tokens,
                protected_tokens=protected_tokens,
                required_tokens=locked_tokens,
                warnings=warnings,
            )

        total_free_tokens = sum(c.tokens for c in free)
        exact_capacity = min(remaining_budget, total_free_tokens)
        use_exact = not has_free_deps and (
            total_free_tokens <= remaining_budget
            or (
                len(free) <= self._settings.optimizer_exact_item_limit
                and exact_capacity <= self._settings.optimizer_exact_capacity_limit
            )
        )

        if use_exact:
            strategy = OptimizationStrategy.EXACT_KNAPSACK
            optimal = True
            if total_free_tokens <= remaining_budget:
                chosen_free = [c.item_id for c in free]
                for item_id in chosen_free:
                    selected_reasons[item_id] = (
                        "Retained: all remaining candidates fit within the budget after "
                        "protected instructions."
                    )
            else:
                chosen_free = solve_exact_knapsack(free, remaining_budget)
                for item_id in chosen_free:
                    selected_reasons[item_id] = (
                        "Selected by 0/1 knapsack optimization: this subset maximizes total "
                        "relevance within the remaining budget."
                    )
            chosen_set = set(chosen_free)
            for candidate in free:
                if candidate.item_id in chosen_set:
                    continue
                removed.append(
                    SelectionRemoval(
                        item_id=candidate.item_id,
                        reason_code=RemovedReason.INSUFFICIENT_BUDGET,
                        explanation=(
                            "Not selected: including this item would reduce total relevance "
                            "under the remaining budget (0/1 knapsack optimum)."
                        ),
                    )
                )
            selected_ids.update(chosen_set)
        elif has_free_deps:
            strategy = OptimizationStrategy.DEPENDENCY_GREEDY
            optimal = False
            warnings.append(
                "Dependencies between candidates require a greedy approximation; the result "
                "is not guaranteed globally optimal."
            )
            group_info: dict[str, tuple[set[str], int, float, float]] = {}
            for candidate in free:
                group = closure([candidate.item_id]) & free_ids
                group_tokens = sum(known[item_id].tokens for item_id in group)
                group_value = sum(known[item_id].value for item_id in group)
                density = group_value / group_tokens if group_tokens > 0 else float("inf")
                group_info[candidate.item_id] = (group, group_tokens, group_value, density)
            ordered = sorted(
                free,
                key=lambda c: (
                    -group_info[c.item_id][3],
                    -group_info[c.item_id][2],
                    c.original_index,
                    c.item_id,
                ),
            )
            chosen_set = set()
            spent = 0
            for candidate in ordered:
                if candidate.item_id in chosen_set:
                    continue
                group, _group_tokens, _group_value, density = group_info[candidate.item_id]
                incremental = [item_id for item_id in group if item_id not in chosen_set]
                incremental_tokens = sum(known[item_id].tokens for item_id in incremental)
                if spent + incremental_tokens <= remaining_budget:
                    for item_id in sorted(incremental, key=lambda i: known[i].original_index):
                        chosen_set.add(item_id)
                        selected_reasons[item_id] = (
                            "Selected by dependency-aware greedy approximation: required for "
                            f"item '{candidate.item_id}' (group value density {density:.4f})."
                        )
                    spent += incremental_tokens
            for candidate in free:
                if candidate.item_id in chosen_set:
                    continue
                _group, group_tokens, _group_value, _density = group_info[candidate.item_id]
                if group_tokens > remaining_budget:
                    removed.append(
                        SelectionRemoval(
                            item_id=candidate.item_id,
                            reason_code=RemovedReason.DEPENDENCY_NOT_FIT,
                            explanation=(
                                f"Not selected: the item and its dependencies need "
                                f"{group_tokens} tokens, which exceeds the remaining budget of "
                                f"{remaining_budget} tokens."
                            ),
                        )
                    )
                else:
                    removed.append(
                        SelectionRemoval(
                            item_id=candidate.item_id,
                            reason_code=RemovedReason.INSUFFICIENT_BUDGET,
                            explanation=(
                                "Not selected: lower value density than items chosen earlier; "
                                f"{remaining_budget - spent} tokens remain after greedy selection."
                            ),
                        )
                    )
            selected_ids.update(chosen_set)
        else:
            strategy = OptimizationStrategy.GREEDY_APPROXIMATION
            optimal = False
            warnings.append(
                f"Greedy approximation used for {len(free)} candidate(s); the result is not "
                "guaranteed globally optimal."
            )
            ordered = sorted(
                free,
                key=lambda c: (
                    -(c.value / c.tokens if c.tokens > 0 else float("inf")),
                    -c.value,
                    c.original_index,
                    c.item_id,
                ),
            )
            remaining = remaining_budget
            chosen_set = set()
            for candidate in ordered:
                density = candidate.value / candidate.tokens if candidate.tokens > 0 else 0.0
                if candidate.tokens <= remaining:
                    chosen_set.add(candidate.item_id)
                    selected_reasons[candidate.item_id] = (
                        "Selected by greedy value-density approximation (value density "
                        f"{density:.4f}); result is not guaranteed globally optimal."
                    )
                    remaining -= candidate.tokens
            for candidate in ordered:
                if candidate.item_id in chosen_set:
                    continue
                removed.append(
                    SelectionRemoval(
                        item_id=candidate.item_id,
                        reason_code=RemovedReason.INSUFFICIENT_BUDGET,
                        explanation=(
                            f"Not selected: token cost {candidate.tokens} exceeds the remaining "
                            f"budget of {remaining} tokens after higher value-density items were "
                            "chosen (greedy approximation)."
                        ),
                    )
                )
            selected_ids.update(chosen_set)

        ordered_ids = sorted(selected_ids, key=lambda item_id: known[item_id].original_index)
        tokens_used = sum(known[item_id].tokens for item_id in ordered_ids)
        removed.sort(key=lambda removal: known[removal.item_id].original_index)
        return SelectionOutcome(
            feasible=True,
            strategy=strategy,
            optimality_guaranteed=optimal,
            selected_ids=ordered_ids,
            selected_reasons=selected_reasons,
            removed=removed,
            tokens_used=tokens_used,
            protected_tokens=protected_tokens,
            required_tokens=locked_tokens,
            warnings=warnings,
        )
