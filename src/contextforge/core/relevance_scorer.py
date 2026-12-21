"""Explainable multi-signal relevance scoring."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime

import numpy as np

from contextforge.config.settings import Settings
from contextforge.core.context_utils import resolve_item_id
from contextforge.core.instruction_protector import InstructionProtector
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.models.context import ContextItem, ContextRole, PriorityLevel
from contextforge.models.scoring import ProtectionReason, RelevanceScore

# Documented role importance prior (0..1). Roles describe the expected value of
# an item; task relevance, uniqueness, and other signals refine the final score.
ROLE_IMPORTANCE: dict[ContextRole, float] = {
    ContextRole.SYSTEM: 1.0,
    ContextRole.MANDATORY: 1.0,
    ContextRole.USER_PREFERENCE: 0.75,
    ContextRole.TASK: 0.80,
    ContextRole.HISTORY: 0.40,
    ContextRole.BACKGROUND: 0.35,
    ContextRole.GENERAL: 0.50,
}

_DIRECTIVE_CUE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:use|prefer|avoid|include|exclude|choose|select|pick|keep|write|"
    r"implement|build|ensure|always|never|do\s+not|don't|must|should|add|remove|set|enable|"
    r"disable|require|limit|allow|forbid)\b",
    re.I,
)

_SIGNAL_ORDER: tuple[str, ...] = (
    "task_relevance",
    "importance",
    "recency",
    "mandatory",
    "uniqueness",
    "instruction_priority",
    "dependency",
    "user_priority",
)


class RelevanceScorer:
    """Computes normalized, explainable relevance scores for context items."""

    def __init__(
        self,
        settings: Settings,
        engine: SemanticSimilarityEngine,
        protector: InstructionProtector | None = None,
    ) -> None:
        self._settings = settings
        self._engine = engine
        self._protector = protector or InstructionProtector(settings)

    def score_items(
        self, items: Sequence[ContextItem], task: str | None = None
    ) -> list[RelevanceScore]:
        """Return one relevance score per item, in input order."""
        item_list = list(items)
        if not item_list:
            return []
        cleaned_task: str | None = None
        if isinstance(task, str) and task.strip():
            cleaned_task = task.strip()

        texts = [item.content for item in item_list]
        needs_embeddings = len(item_list) > 1 or cleaned_task is not None
        embeddings: np.ndarray | None = None
        if needs_embeddings:
            embeddings = self._engine.embed(texts)
        task_embedding: np.ndarray | None = None
        if cleaned_task is not None:
            task_embedding = self._engine.embed_one(cleaned_task)

        assessments = self._protector.detect(item_list)
        assessment_map = {assessment.item_id: assessment for assessment in assessments.assessments}

        ids = [resolve_item_id(item, index) for index, item in enumerate(item_list)]
        id_set = set(ids)
        referenced_by: dict[str, list[str]] = {}
        for index, item in enumerate(item_list):
            for dependency in item.depends_on:
                if dependency in id_set and dependency != ids[index]:
                    referenced_by.setdefault(dependency, []).append(ids[index])

        max_timestamp: datetime | None = max(
            (item.timestamp for item in item_list if item.timestamp is not None),
            default=None,
        )
        configured_weights = self._settings.relevance_weights.as_dict()

        scores: list[RelevanceScore] = []
        for index, item in enumerate(item_list):
            item_id = ids[index]
            assessment = assessment_map[item_id]
            raw: dict[str, float] = {}
            notes: dict[str, str] = {}

            raw["importance"] = ROLE_IMPORTANCE[item.role]
            notes["importance"] = f"role '{item.role.value}' has importance {raw['importance']:.2f}"

            if task_embedding is not None and embeddings is not None:
                cosine = float(np.clip(float(embeddings[index] @ task_embedding), 0.0, 1.0))
                raw["task_relevance"] = cosine
                notes["task_relevance"] = f"cosine similarity {cosine:.2f} with the task text"
            else:
                notes["task_relevance"] = (
                    "No task text provided; task_relevance weight is redistributed."
                )

            if max_timestamp is not None:
                if item.timestamp is not None:
                    age_days = max(0.0, (max_timestamp - item.timestamp).total_seconds() / 86400.0)
                    recency = float(0.5 ** (age_days / self._settings.recency_half_life_days))
                    raw["recency"] = float(np.clip(recency, 0.0, 1.0))
                    notes["recency"] = (
                        f"{age_days:.1f} day(s) older than the newest item gives recency "
                        f"{raw['recency']:.2f} (half-life "
                        f"{self._settings.recency_half_life_days:g} days)"
                    )
                else:
                    raw["recency"] = 0.5
                    notes["recency"] = "No timestamp provided; neutral recency 0.50"
            else:
                notes["recency"] = "No item has a timestamp; recency weight is redistributed."

            raw["mandatory"] = 1.0 if assessment.protected else 0.0
            notes["mandatory"] = (
                "protected instruction" if assessment.protected else "not a protected instruction"
            )

            if embeddings is not None and len(item_list) > 1:
                row = np.asarray(embeddings @ embeddings[index], dtype=np.float32)
                similarities = row.copy()
                similarities[index] = -1.0
                best_other = int(np.argmax(similarities))
                max_similarity = max(0.0, float(similarities[best_other]))
                uniqueness = float(np.clip(1.0 - max_similarity, 0.0, 1.0))
                raw["uniqueness"] = uniqueness
                notes["uniqueness"] = (
                    f"most similar item is '{ids[best_other]}' (cosine {max_similarity:.2f}), "
                    f"uniqueness {uniqueness:.2f}"
                )
            else:
                raw["uniqueness"] = 1.0
                notes["uniqueness"] = "no other items to compare with; uniqueness 1.00"

            priority_value, priority_note = self._instruction_priority(item, assessment.reasons)
            raw["instruction_priority"] = priority_value
            notes["instruction_priority"] = priority_note

            declared_dependencies = [
                dep for dep in item.depends_on if dep in id_set and dep != item_id
            ]
            dependents = referenced_by.get(item_id, [])
            if declared_dependencies or dependents:
                raw["dependency"] = 1.0
                parts: list[str] = []
                if declared_dependencies:
                    parts.append("depends on " + ", ".join(f"'{d}'" for d in declared_dependencies))
                if dependents:
                    parts.append("required by " + ", ".join(f"'{d}'" for d in dependents))
                notes["dependency"] = "; ".join(parts)
            else:
                raw["dependency"] = 0.0
                notes["dependency"] = "no declared or referenced dependencies"

            if item.priority is not None:
                user_priority = (int(item.priority) - 1) / 3.0
                raw["user_priority"] = user_priority
                notes["user_priority"] = (
                    f"explicit priority '{item.priority.name.lower()}' gives {user_priority:.2f}"
                )
            else:
                notes["user_priority"] = (
                    "No explicit user priority; user_priority weight is redistributed."
                )

            active_signals = [name for name in _SIGNAL_ORDER if name in raw]
            total_weight = sum(configured_weights[name] for name in active_signals)
            if total_weight <= 0.0:
                equal_weight = 1.0 / len(active_signals)
                applied_weights = dict.fromkeys(active_signals, equal_weight)
                weight_note = (
                    "Configured weights sum to zero for active signals; equal weights applied."
                )
            else:
                applied_weights = {
                    name: configured_weights[name] / total_weight for name in active_signals
                }
                weight_note = ""

            score = sum(raw[name] * applied_weights[name] for name in active_signals)
            score = float(np.clip(score, 0.0, 1.0))

            explanation: list[str] = []
            for name in active_signals:
                explanation.append(
                    f"{name}: {raw[name]:.2f} x weight {applied_weights[name]:.2f} ({notes[name]})"
                )
            for name in _SIGNAL_ORDER:
                if name not in raw and notes.get(name):
                    explanation.append(notes[name])
            if weight_note:
                explanation.append(weight_note)
            explanation.append(f"Normalized relevance score: {score:.4f}")

            scores.append(
                RelevanceScore(
                    item_id=item_id,
                    score=round(score, 4),
                    components={name: round(raw[name], 4) for name in active_signals},
                    weights={name: round(applied_weights[name], 4) for name in active_signals},
                    protected=assessment.protected,
                    explanation=explanation,
                )
            )
        return scores

    @staticmethod
    def _instruction_priority(
        item: ContextItem, reasons: list[ProtectionReason]
    ) -> tuple[float, str]:
        if item.role in (ContextRole.SYSTEM, ContextRole.MANDATORY) or item.mandatory:
            return 1.0, "system or mandatory instruction"
        if item.priority is not None and item.priority >= PriorityLevel.HIGH:
            return 0.85, f"explicit priority '{item.priority.name.lower()}'"
        if ProtectionReason.EXPLICIT_CONSTRAINT in reasons or (
            ProtectionReason.NEGATIVE_INSTRUCTION in reasons
        ):
            return 0.75, "explicit constraint or negative instruction pattern"
        if _DIRECTIVE_CUE_RE.match(item.content.replace("\u2019", "'")):
            return 0.45, "directive cue at the start of the item"
        return 0.15, "informational statement"
