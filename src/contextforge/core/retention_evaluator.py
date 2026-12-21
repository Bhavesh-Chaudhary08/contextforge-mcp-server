"""Information retention evaluation for optimized contexts."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from contextforge.config.settings import Settings
from contextforge.core.context_utils import resolve_item_id
from contextforge.core.duplicate_detector import DuplicateDetector
from contextforge.core.instruction_protector import InstructionProtector
from contextforge.core.relevance_scorer import RelevanceScorer
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.core.text_utils import normalize_for_comparison
from contextforge.models.analysis import DuplicateAction
from contextforge.models.context import ContextItem
from contextforge.models.optimization import (
    LostItem,
    RetentionComponent,
    RetentionReport,
)
from contextforge.models.scoring import ProtectionReason


class RetentionEvaluator:
    """Measures how much important information survives optimization.

    The score combines mandatory instruction retention, constraint retention,
    semantic information retention, unique information retention, and relevant
    information retention. Each component is reported with counts and an
    explanation. Lost items are listed with severity and their best semantic
    match in the retained context.
    """

    def __init__(
        self,
        settings: Settings,
        engine: SemanticSimilarityEngine,
        protector: InstructionProtector | None = None,
        scorer: RelevanceScorer | None = None,
        duplicate_detector: DuplicateDetector | None = None,
    ) -> None:
        self._settings = settings
        self._engine = engine
        self._protector = protector or InstructionProtector(settings)
        self._scorer = scorer or RelevanceScorer(settings, engine, self._protector)
        self._duplicates = duplicate_detector or DuplicateDetector(settings, engine)

    def evaluate(
        self,
        original_items: Sequence[ContextItem],
        retained_items: Sequence[ContextItem],
    ) -> RetentionReport:
        """Evaluate information retention from original items to retained items."""
        originals = list(original_items)
        retained = list(retained_items)
        if not originals:
            return RetentionReport(
                overall_score=1.0,
                components=[],
                retained_item_ids=[],
                lost_items=[],
                protected_item_ids=[],
                protected_lost_item_ids=[],
                warnings=[],
                explanation="No original items were provided; no information can be lost.",
            )

        original_ids = [resolve_item_id(item, index) for index, item in enumerate(originals)]
        protection = self._protector.detect(originals)
        assessment_map = {a.item_id: a for a in protection.assessments}
        protected_ids = list(protection.protected_ids)
        constraint_ids = [
            assessment.item_id
            for assessment in protection.assessments
            if ProtectionReason.EXPLICIT_CONSTRAINT in assessment.reasons
            or ProtectionReason.NEGATIVE_INSTRUCTION in assessment.reasons
        ]

        original_embeddings = self._engine.embed([item.content for item in originals])
        retained_norms = {normalize_for_comparison(item.content) for item in retained}

        retained_flags: list[bool] = []
        best_similarities: list[float] = []
        info_scores: list[float] = []
        threshold = max(self._settings.semantic_threshold, 1e-6)
        retained_embeddings: np.ndarray | None = None
        if retained:
            retained_embeddings = self._engine.embed([item.content for item in retained])

        for index, original in enumerate(originals):
            norm = normalize_for_comparison(original.content)
            if retained_embeddings is not None and retained_embeddings.shape[0] > 0:
                sims = np.asarray(
                    retained_embeddings @ original_embeddings[index], dtype=np.float32
                )
                best = float(np.clip(float(np.max(sims)), -1.0, 1.0))
            else:
                best = 0.0
            exact_match = bool(norm) and norm in retained_norms
            is_retained = exact_match or best >= self._settings.semantic_threshold
            if exact_match:
                best = 1.0
            retained_flags.append(is_retained)
            best_similarities.append(best)
            if is_retained:
                info_scores.append(1.0)
            else:
                info_scores.append(float(np.clip(max(0.0, best) / threshold, 0.0, 1.0)))

        retained_map = {
            item_id: retained_flags[index] for index, item_id in enumerate(original_ids)
        }

        duplicate_report = self._duplicates.detect(originals)
        redundant_ids: set[str] = set()
        for pair in duplicate_report.pairs:
            if pair.recommended_action == DuplicateAction.REMOVE_DUPLICATE:
                redundant_ids.add(pair.original_id)
                redundant_ids.add(pair.duplicate_id)
        unique_ids = [item_id for item_id in original_ids if item_id not in redundant_ids]

        scores = self._scorer.score_items(originals, None)
        relevant_ids = [
            score.item_id
            for score in scores
            if score.score >= self._settings.retention_relevance_threshold
        ]

        weights = self._settings.retention_weights.as_dict()

        def fraction_component(name: str, subset_ids: list[str]) -> RetentionComponent:
            weight = weights[name]
            if not subset_ids:
                return RetentionComponent(
                    name=name,
                    score=1.0,
                    weight=weight,
                    applicable=False,
                    retained_count=0,
                    total_count=0,
                    explanation=(
                        f"No items in the '{name}' category; the component is not applicable "
                        "and its weight is redistributed."
                    ),
                )
            kept_count = sum(1 for item_id in subset_ids if retained_map[item_id])
            score_value = kept_count / len(subset_ids)
            return RetentionComponent(
                name=name,
                score=round(score_value, 4),
                weight=weight,
                applicable=True,
                retained_count=kept_count,
                total_count=len(subset_ids),
                explanation=f"{kept_count} of {len(subset_ids)} '{name}' item(s) retained.",
            )

        mandatory_component = fraction_component("mandatory", protected_ids)
        constraint_component = fraction_component("constraint", constraint_ids)
        unique_component = fraction_component("unique", unique_ids)
        relevant_component = fraction_component("relevant", relevant_ids)
        info_score = float(np.mean(info_scores)) if info_scores else 0.0
        retained_info_count = sum(1 for flag in retained_flags if flag)
        information_component = RetentionComponent(
            name="information",
            score=round(info_score, 4),
            weight=weights["information"],
            applicable=True,
            retained_count=retained_info_count,
            total_count=len(originals),
            explanation=(
                f"{retained_info_count} of {len(originals)} item(s) retained exactly or "
                f"semantically (similarity >= {self._settings.semantic_threshold:.2f}); "
                f"mean per-item information retention {info_score:.2f}."
            ),
        )

        components = [
            mandatory_component,
            constraint_component,
            information_component,
            unique_component,
            relevant_component,
        ]
        applicable = [component for component in components if component.applicable]
        total_weight = sum(component.weight for component in applicable)
        if total_weight > 0.0:
            overall = sum(c.score * c.weight for c in applicable) / total_weight
        else:
            overall = float(np.mean([c.score for c in applicable])) if applicable else 1.0
        overall = float(np.clip(overall, 0.0, 1.0))

        lost_items: list[LostItem] = []
        warnings: list[str] = []
        protected_lost: list[str] = []
        for index, item_id in enumerate(original_ids):
            if retained_flags[index]:
                continue
            best = best_similarities[index]
            is_protected = assessment_map[item_id].protected
            if is_protected:
                protected_lost.append(item_id)
                reason = (
                    "Protected instruction is missing from the retained context. "
                    f"Best semantic match in retained content: {best:.2f}."
                )
                severity: str = "critical"
                warnings.append(
                    f"Protected instruction '{item_id}' was not retained (best similarity "
                    f"{best:.2f})."
                )
            elif best >= self._settings.partial_overlap_similarity_floor:
                reason = (
                    f"Only partially covered by retained content (best similarity {best:.2f}); "
                    "the exact statement was dropped."
                )
                severity = "warning"
                warnings.append(
                    f"Item '{item_id}' is only partially covered by retained content "
                    f"(best similarity {best:.2f})."
                )
            else:
                reason = f"Not retained; the most similar retained item has similarity {best:.2f}."
                severity = "warning"
            lost_items.append(
                LostItem(
                    item_id=item_id,
                    content=originals[index].content,
                    reason=reason,
                    severity="critical" if severity == "critical" else "warning",
                    best_similarity=round(best, 4),
                )
            )
        if not retained:
            warnings.insert(0, "The retained context is empty; all original items were lost.")

        retained_original_ids = [
            item_id for index, item_id in enumerate(original_ids) if retained_flags[index]
        ]
        component_summary = "; ".join(
            f"{component.name}: {component.score:.2f}" for component in applicable
        )
        loss_summary = (
            f"{len(lost_items)} of {len(originals)} original item(s) were not retained "
            f"({len(protected_lost)} protected)."
            if lost_items
            else "All original items were retained."
        )
        explanation = f"Overall retention score {overall:.2f}. {component_summary}. {loss_summary}"
        return RetentionReport(
            overall_score=round(overall, 4),
            components=components,
            retained_item_ids=retained_original_ids,
            lost_items=lost_items,
            protected_item_ids=protected_ids,
            protected_lost_item_ids=protected_lost,
            warnings=warnings,
            explanation=explanation,
        )
