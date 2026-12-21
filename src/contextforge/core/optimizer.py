"""Budget-aware context optimization pipeline.

The optimizer combines instruction protection, conflict detection, duplicate
resolution, relevance scoring, prioritization, and budget selection. Every
decision is explained in the result.
"""

from __future__ import annotations

from collections.abc import Sequence

from contextforge.config.settings import Settings
from contextforge.core.budget_optimizer import (
    BudgetOptimizer,
    OptimizerCandidate,
    validate_budget,
)
from contextforge.core.conflict_detector import ConflictDetector
from contextforge.core.context_utils import prepare_items, resolve_item_id
from contextforge.core.duplicate_detector import DuplicateDetector
from contextforge.core.instruction_protector import InstructionProtector
from contextforge.core.priority_analyzer import PriorityAnalyzer
from contextforge.core.relevance_scorer import RelevanceScorer
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.core.token_counter_factory import TokenizerFactory
from contextforge.models.analysis import DuplicateAction, DuplicateReport
from contextforge.models.context import ContextItem
from contextforge.models.optimization import (
    OptimizationResult,
    OptimizationStatistics,
    OptimizationStatus,
    RemovedItem,
    RemovedReason,
    RetainedItem,
)
from contextforge.models.scoring import PriorityCategory


class ContextOptimizer:
    """Produces an optimized context under a token budget with explanations."""

    def __init__(
        self,
        settings: Settings,
        tokenizer_factory: TokenizerFactory,
        engine: SemanticSimilarityEngine,
    ) -> None:
        self._settings = settings
        self._tokenizer_factory = tokenizer_factory
        self._engine = engine
        self._protector = InstructionProtector(settings)
        self._conflicts = ConflictDetector(settings, engine)
        self._duplicates = DuplicateDetector(settings, engine, self._conflicts)
        self._scorer = RelevanceScorer(settings, engine, self._protector)
        self._priorities = PriorityAnalyzer(settings, self._protector)
        self._budget = BudgetOptimizer(settings)

    def optimize(
        self,
        items: Sequence[ContextItem | str],
        *,
        budget_tokens: int,
        model: str | None = None,
        task: str | None = None,
    ) -> OptimizationResult:
        """Optimize context items to fit the token budget."""
        budget = validate_budget(budget_tokens)
        prepared = prepare_items(items, self._settings)
        cleaned_task = task.strip() if isinstance(task, str) and task.strip() else None
        model_name = model if model is not None else self._settings.default_model
        counter = self._tokenizer_factory.create(model_name)

        if not prepared:
            statistics = OptimizationStatistics(budget_tokens=budget)
            return OptimizationResult(
                status=OptimizationStatus.OK,
                feasible=True,
                model=counter.model_name,
                tokenizer_backend=counter.backend,
                tokenizer=counter.tokenizer_id,
                budget_tokens=budget,
                retained=[],
                removed=[],
                optimized_context="",
                conflicts=[],
                warnings=["The context is empty; there is nothing to optimize."],
                statistics=statistics,
            )

        ids = [resolve_item_id(item, index) for index, item in enumerate(prepared)]
        item_by_id = dict(zip(ids, prepared, strict=True))
        index_by_id = {item_id: index for index, item_id in enumerate(ids)}
        token_counts = {
            item_id: counter.count_tokens(item_by_id[item_id].content) for item_id in ids
        }
        input_tokens = sum(token_counts.values())

        protection = self._protector.detect(prepared)
        protected_ids = set(protection.protected_ids)
        protected_tokens = sum(token_counts[item_id] for item_id in protected_ids)
        conflicts = self._conflicts.detect(prepared)
        duplicate_report = self._duplicates.detect(prepared)
        scores = self._scorer.score_items(prepared, cleaned_task)
        score_map = {score.item_id: score.score for score in scores}
        prioritized = self._priorities.prioritize(prepared, scores)
        category_map: dict[str, PriorityCategory] = {
            entry.item_id: entry.category for entry in prioritized
        }

        warnings: list[str] = []
        duplicate_removals, kept_ids = self._resolve_duplicates(
            ids, duplicate_report, score_map, protected_ids, warnings
        )

        def final_representative(item_id: str) -> str:
            seen: set[str] = set()
            current = item_id
            while current in duplicate_removals and current not in seen:
                seen.add(current)
                current = duplicate_removals[current][0]
            return current

        candidates: list[OptimizerCandidate] = []
        for index, item_id in enumerate(ids):
            if item_id not in kept_ids:
                continue
            remapped_deps: list[str] = []
            for dependency in item_by_id[item_id].depends_on:
                mapped = final_representative(dependency)
                if mapped != item_id and mapped not in remapped_deps:
                    remapped_deps.append(mapped)
            candidates.append(
                OptimizerCandidate(
                    item_id=item_id,
                    original_index=index,
                    tokens=token_counts[item_id],
                    value=score_map[item_id],
                    protected=item_id in protected_ids,
                    depends_on=tuple(remapped_deps),
                )
            )

        outcome = self._budget.select(candidates, budget)

        partial_pairs = [
            pair
            for pair in duplicate_report.pairs
            if pair.classification.value == "partial_overlap" and not pair.conflict_detected
        ]
        if partial_pairs:
            listed = ", ".join(
                f"{pair.original_id} <-> {pair.duplicate_id}" for pair in partial_pairs[:5]
            )
            more = " ..." if len(partial_pairs) > 5 else ""
            warnings.append(
                f"{len(partial_pairs)} partially overlapping pair(s) detected and kept for "
                f"manual review: {listed}{more}"
            )
        warnings.extend(outcome.warnings)

        duplicates_detected = duplicate_report.total_pairs
        if not outcome.feasible:
            infeasible_stats = OptimizationStatistics(
                input_items=len(prepared),
                retained_items=0,
                removed_items=0,
                protected_items=len(protected_ids),
                protected_tokens=protected_tokens,
                required_tokens=outcome.required_tokens,
                duplicates_detected=duplicates_detected,
                duplicates_removed=0,
                conflicts_detected=len(conflicts.conflicts),
                conflicts_preserved=0,
                input_tokens=input_tokens,
                retained_tokens=0,
                removed_tokens=0,
                saved_tokens=0,
                savings_ratio=0.0,
                budget_tokens=budget,
                budget_remaining=0,
                strategy=None,
                optimality_guaranteed=False,
            )
            return OptimizationResult(
                status=OptimizationStatus.BUDGET_INFEASIBLE,
                feasible=False,
                model=counter.model_name,
                tokenizer_backend=counter.backend,
                tokenizer=counter.tokenizer_id,
                budget_tokens=budget,
                retained=[],
                removed=[],
                optimized_context="",
                conflicts=list(conflicts.conflicts),
                warnings=warnings,
                statistics=infeasible_stats,
            )

        selected_ids = set(outcome.selected_ids)
        retained: list[RetainedItem] = []
        for candidate in sorted(candidates, key=lambda c: c.original_index):
            if candidate.item_id not in selected_ids:
                continue
            retained.append(
                RetainedItem(
                    item_id=candidate.item_id,
                    content=item_by_id[candidate.item_id].content,
                    token_count=candidate.tokens,
                    relevance_score=round(candidate.value, 4),
                    category=category_map[candidate.item_id],
                    protected=candidate.protected,
                    original_index=candidate.original_index,
                    reason=outcome.selected_reasons.get(
                        candidate.item_id, "Selected by the budget optimizer."
                    ),
                )
            )

        removed: list[RemovedItem] = []
        for index, item_id in enumerate(ids):
            if item_id not in duplicate_removals:
                continue
            kept_id, explanation = duplicate_removals[item_id]
            final_kept = final_representative(kept_id)
            if final_kept not in selected_ids:
                warnings.append(
                    f"Duplicate '{item_id}' was removed in favor of '{final_kept}', but "
                    f"'{final_kept}' was not retained under the budget."
                )
            removed.append(
                RemovedItem(
                    item_id=item_id,
                    content=item_by_id[item_id].content,
                    token_count=token_counts[item_id],
                    relevance_score=round(score_map[item_id], 4),
                    category=category_map[item_id],
                    original_index=index,
                    reason_code=RemovedReason.DUPLICATE,
                    reason=explanation,
                )
            )
        for selection_removal in outcome.removed:
            item_id = selection_removal.item_id
            removed.append(
                RemovedItem(
                    item_id=item_id,
                    content=item_by_id[item_id].content,
                    token_count=token_counts[item_id],
                    relevance_score=round(score_map[item_id], 4),
                    category=category_map[item_id],
                    original_index=index_by_id[item_id],
                    reason_code=selection_removal.reason_code,
                    reason=selection_removal.explanation,
                )
            )
        removed.sort(key=lambda entry: entry.original_index)

        conflicts_preserved = 0
        for conflict in conflicts.conflicts:
            a_kept = conflict.item_a_id in selected_ids
            b_kept = conflict.item_b_id in selected_ids
            if a_kept and b_kept:
                conflicts_preserved += 1
            elif a_kept or b_kept:
                kept_statement = conflict.item_a_id if a_kept else conflict.item_b_id
                dropped_statement = conflict.item_b_id if a_kept else conflict.item_a_id
                warnings.append(
                    f"Conflict between '{conflict.item_a_id}' and '{conflict.item_b_id}' is "
                    f"not fully preserved: '{dropped_statement}' was removed by budget "
                    f"constraints while '{kept_statement}' was retained. No automatic "
                    "resolution was applied."
                )
            else:
                warnings.append(
                    f"Conflict between '{conflict.item_a_id}' and '{conflict.item_b_id}' was "
                    "not retained because both statements were dropped by budget constraints."
                )

        retained_tokens = sum(entry.token_count for entry in retained)
        removed_tokens = input_tokens - retained_tokens
        savings_ratio = round(removed_tokens / input_tokens, 4) if input_tokens > 0 else 0.0
        statistics = OptimizationStatistics(
            input_items=len(prepared),
            retained_items=len(retained),
            removed_items=len(removed),
            protected_items=len(protected_ids),
            protected_tokens=protected_tokens,
            required_tokens=outcome.required_tokens,
            duplicates_detected=duplicates_detected,
            duplicates_removed=len(duplicate_removals),
            conflicts_detected=len(conflicts.conflicts),
            conflicts_preserved=conflicts_preserved,
            input_tokens=input_tokens,
            retained_tokens=retained_tokens,
            removed_tokens=removed_tokens,
            saved_tokens=removed_tokens,
            savings_ratio=min(1.0, max(0.0, savings_ratio)),
            budget_tokens=budget,
            budget_remaining=max(0, budget - retained_tokens),
            strategy=outcome.strategy,
            optimality_guaranteed=outcome.optimality_guaranteed,
        )
        optimized_context = "\n\n".join(entry.content for entry in retained)
        return OptimizationResult(
            status=OptimizationStatus.OK,
            feasible=True,
            model=counter.model_name,
            tokenizer_backend=counter.backend,
            tokenizer=counter.tokenizer_id,
            budget_tokens=budget,
            retained=retained,
            removed=removed,
            optimized_context=optimized_context,
            conflicts=list(conflicts.conflicts),
            warnings=warnings,
            statistics=statistics,
        )

    @staticmethod
    def _resolve_duplicates(
        ordered_ids: Sequence[str],
        report: DuplicateReport,
        scores: dict[str, float],
        protected_ids: set[str],
        warnings: list[str],
    ) -> tuple[dict[str, tuple[str, str]], set[str]]:
        removals: dict[str, tuple[str, str]] = {}

        def representative(item_id: str) -> str:
            seen: set[str] = set()
            current = item_id
            while current in removals and current not in seen:
                seen.add(current)
                current = removals[current][0]
            return current

        removable_pairs = [
            pair
            for pair in report.pairs
            if pair.recommended_action == DuplicateAction.REMOVE_DUPLICATE
        ]
        removable_pairs.sort(
            key=lambda pair: (-pair.similarity, pair.original_id, pair.duplicate_id)
        )
        for pair in removable_pairs:
            original_id = pair.original_id
            duplicate_id = pair.duplicate_id
            if duplicate_id in removals:
                continue
            kept_original = representative(original_id)
            if duplicate_id == kept_original:
                continue
            if kept_original in protected_ids and duplicate_id in protected_ids:
                warnings.append(
                    f"Protected duplicate pair '{kept_original}' and '{duplicate_id}' was "
                    "retained in full to preserve protected instructions."
                )
                continue
            if kept_original in protected_ids:
                kept, dropped = kept_original, duplicate_id
            elif (
                duplicate_id in protected_ids
                or scores.get(duplicate_id, 0.0) > scores.get(kept_original, 0.0) + 1e-12
            ):
                kept, dropped = duplicate_id, kept_original
            else:
                kept, dropped = kept_original, duplicate_id
            kept = representative(kept)
            if dropped == kept:
                continue
            explanation = (
                f"Removed as a {pair.classification.value} duplicate of '{kept}' "
                f"(similarity {pair.similarity:.2f}). {pair.reason}"
            )
            removals[dropped] = (kept, explanation)
        kept_ids = {item_id for item_id in ordered_ids if item_id not in removals}
        return removals, kept_ids
