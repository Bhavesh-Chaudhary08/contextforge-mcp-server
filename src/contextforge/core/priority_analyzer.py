"""Context prioritization: maps items to explainable priority categories."""

from __future__ import annotations

from collections.abc import Sequence

from contextforge.config.settings import Settings
from contextforge.core.context_utils import resolve_item_id
from contextforge.core.instruction_protector import InstructionProtector
from contextforge.models.context import ContextItem, ContextRole
from contextforge.models.scoring import (
    PrioritizedItem,
    PriorityCategory,
    RelevanceScore,
)

CATEGORY_ORDER: dict[PriorityCategory, int] = {
    PriorityCategory.SYSTEM_INSTRUCTION: 1,
    PriorityCategory.MANDATORY_CONSTRAINT: 2,
    PriorityCategory.USER_PREFERENCE: 3,
    PriorityCategory.TASK_INFORMATION: 4,
    PriorityCategory.RELEVANT_HISTORY: 5,
    PriorityCategory.GENERAL_BACKGROUND: 6,
    PriorityCategory.LOW_RELEVANCE: 7,
}


class PriorityAnalyzer:
    """Assigns each item to a priority category and ranks all items.

    Category rules are applied in this order:

    1. ``system`` role -> ``system_instruction``.
    2. Protected item (instruction protection) or ``mandatory`` role ->
       ``mandatory_constraint``.
    3. ``user_preference`` role -> ``user_preference``.
    4. ``task`` role -> ``task_information``.
    5. Task relevance component >= ``task_relevance_category_threshold`` ->
       ``task_information``.
    6. ``history`` role -> ``relevant_history`` if relevance >= medium threshold,
       otherwise ``low_relevance``.
    7. ``background`` or ``general`` role -> ``general_background`` if relevance
       >= low threshold, otherwise ``low_relevance``.

    Items are ranked by category order, then relevance score (descending), then
    original position. Original order is always preserved in ``original_index``.
    """

    def __init__(self, settings: Settings, protector: InstructionProtector | None = None) -> None:
        self._settings = settings
        self._protector = protector or InstructionProtector(settings)

    def prioritize(
        self, items: Sequence[ContextItem], scores: Sequence[RelevanceScore]
    ) -> list[PrioritizedItem]:
        """Return prioritized items sorted by rank."""
        item_list = list(items)
        if not item_list:
            return []
        protection = self._protector.detect(item_list)
        protected_map = {a.item_id: a.protected for a in protection.assessments}
        score_map = {score.item_id: score for score in scores}

        entries: list[tuple[ContextItem, int, str, PriorityCategory, float, bool, str]] = []
        for index, item in enumerate(item_list):
            item_id = resolve_item_id(item, index)
            score_object = score_map.get(item_id)
            score_value = score_object.score if score_object is not None else 0.0
            protected = protected_map.get(item_id, False)
            category, explanation = self._categorize(item, score_object, score_value, protected)
            entries.append((item, index, item_id, category, score_value, protected, explanation))

        entries.sort(
            key=lambda entry: (
                CATEGORY_ORDER[entry[3]],
                -entry[4],
                entry[1],
                entry[2],
            )
        )
        prioritized: list[PrioritizedItem] = []
        for rank, (
            item,
            index,
            item_id,
            category,
            score_value,
            protected,
            explanation,
        ) in enumerate(entries, start=1):
            prioritized.append(
                PrioritizedItem(
                    rank=rank,
                    item_id=item_id,
                    content=item.content,
                    category=category,
                    relevance_score=round(score_value, 4),
                    protected=protected,
                    original_index=index,
                    explanation=explanation,
                )
            )
        return prioritized

    def _categorize(
        self,
        item: ContextItem,
        score: RelevanceScore | None,
        score_value: float,
        protected: bool,
    ) -> tuple[PriorityCategory, str]:
        settings = self._settings
        if item.role == ContextRole.SYSTEM:
            return PriorityCategory.SYSTEM_INSTRUCTION, "role is 'system'."
        if protected or item.role == ContextRole.MANDATORY:
            return (
                PriorityCategory.MANDATORY_CONSTRAINT,
                "Item is protected by instruction protection or has the 'mandatory' role; "
                f"relevance {score_value:.2f}.",
            )
        if item.role == ContextRole.USER_PREFERENCE:
            return PriorityCategory.USER_PREFERENCE, "role is 'user_preference'."
        if item.role == ContextRole.TASK:
            return PriorityCategory.TASK_INFORMATION, "role is 'task'."

        task_relevance = score.components.get("task_relevance") if score is not None else None
        if (
            task_relevance is not None
            and task_relevance >= settings.task_relevance_category_threshold
        ):
            return (
                PriorityCategory.TASK_INFORMATION,
                f"task relevance {task_relevance:.2f} >= threshold "
                f"{settings.task_relevance_category_threshold:.2f}.",
            )
        if item.role == ContextRole.HISTORY:
            if score_value >= settings.priority_medium_threshold:
                return (
                    PriorityCategory.RELEVANT_HISTORY,
                    f"history item with relevance {score_value:.2f} >= medium threshold "
                    f"{settings.priority_medium_threshold:.2f}.",
                )
            return (
                PriorityCategory.LOW_RELEVANCE,
                f"history item with relevance {score_value:.2f} < medium threshold "
                f"{settings.priority_medium_threshold:.2f}.",
            )
        if item.role in (ContextRole.BACKGROUND, ContextRole.GENERAL):
            if score_value >= settings.priority_low_threshold:
                return (
                    PriorityCategory.GENERAL_BACKGROUND,
                    f"role '{item.role.value}' with relevance {score_value:.2f} >= low threshold "
                    f"{settings.priority_low_threshold:.2f}.",
                )
            return (
                PriorityCategory.LOW_RELEVANCE,
                f"role '{item.role.value}' with relevance {score_value:.2f} < low threshold "
                f"{settings.priority_low_threshold:.2f}.",
            )
        return PriorityCategory.LOW_RELEVANCE, "no category rule matched the item role."
