"""Unified, read-only context analysis pipeline."""

from __future__ import annotations

from collections.abc import Sequence

from contextforge.config.settings import Settings
from contextforge.core.conflict_detector import ConflictDetector
from contextforge.core.context_utils import prepare_document, prepare_items, resolve_item_id
from contextforge.core.duplicate_detector import DuplicateDetector
from contextforge.core.instruction_protector import InstructionProtector
from contextforge.core.priority_analyzer import PriorityAnalyzer
from contextforge.core.relevance_scorer import RelevanceScorer
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.core.token_counter_factory import TokenizerFactory
from contextforge.models.analysis import (
    AnalysisSummary,
    ConflictReport,
    ContextAnalysisReport,
    DuplicateReport,
    EmbeddingSummary,
    ItemTokenCount,
    TokenSummary,
)
from contextforge.models.context import ContextItem
from contextforge.models.scoring import (
    InstructionProtectionReport,
    PrioritizedItem,
    RelevanceScore,
)


class ContextAnalyzer:
    """Combines token counting, protection, duplicates, conflicts, scoring, and priority."""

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

    def analyze(
        self,
        items: Sequence[ContextItem | str],
        *,
        model: str | None = None,
        task: str | None = None,
    ) -> ContextAnalysisReport:
        """Analyze context items without modifying them."""
        document = prepare_document(items, task, self._settings)
        prepared = document.items
        model_name = model if model is not None else self._settings.default_model
        counter = self._tokenizer_factory.create(model_name)

        per_item = [
            ItemTokenCount(
                item_id=resolve_item_id(item, index),
                token_count=counter.count_tokens(item.content),
            )
            for index, item in enumerate(prepared)
        ]
        tokens = TokenSummary(
            model=counter.model_name,
            backend=counter.backend,
            tokenizer=counter.tokenizer_id,
            per_item=per_item,
            total_tokens=sum(entry.token_count for entry in per_item),
        )

        protection = self._protector.detect(prepared)
        conflicts = self._conflicts.detect(prepared)
        duplicates = self._duplicates.detect(prepared)
        scores = self._scorer.score_items(prepared, document.task) if prepared else []
        prioritized = self._priorities.prioritize(prepared, scores) if prepared else []

        embedding_summary: EmbeddingSummary | None = None
        if prepared:
            embeddings = self._engine.embed([item.content for item in prepared])
            dimension = int(embeddings.shape[1]) if embeddings.ndim == 2 else None
            if dimension is not None and dimension > 0:
                embedding_summary = EmbeddingSummary(
                    model=self._engine.model_name,
                    backend=self._engine.backend,
                    dimension=dimension,
                )

        priority_counts: dict[str, int] = {}
        for entry in prioritized:
            key = entry.category.value
            priority_counts[key] = priority_counts.get(key, 0) + 1

        warnings: list[str] = []
        if not prepared:
            warnings.append("The context is empty; no items were analyzed.")
        warnings.extend(duplicates.warnings)

        summary = AnalysisSummary(
            total_items=len(prepared),
            total_tokens=tokens.total_tokens,
            protected_items=protection.protected_count,
            duplicate_pairs=duplicates.total_pairs,
            conflict_pairs=conflicts.total,
            direct_conflicts=conflicts.direct_count,
            potential_conflicts=conflicts.potential_count,
            priority_counts=priority_counts,
        )
        return ContextAnalysisReport(
            model=counter.model_name,
            task=document.task,
            tokens=tokens,
            protection=protection,
            duplicates=duplicates,
            conflicts=conflicts,
            relevance=scores,
            priority=prioritized,
            embeddings=embedding_summary,
            summary=summary,
            warnings=warnings,
        )

    def detect_duplicates(self, items: Sequence[ContextItem | str]) -> DuplicateReport:
        """Detect conflict-aware duplicates without changing the context."""
        prepared = prepare_items(items, self._settings)
        return self._duplicates.detect(prepared)

    def detect_conflicts(self, items: Sequence[ContextItem | str]) -> ConflictReport:
        """Detect conflicts without changing the context."""
        prepared = prepare_items(items, self._settings)
        return self._conflicts.detect(prepared)

    def protect_instructions(
        self, items: Sequence[ContextItem | str]
    ) -> InstructionProtectionReport:
        """Classify items as protected or unprotected without changing the context."""
        prepared = prepare_items(items, self._settings)
        return self._protector.detect(prepared)

    def score_relevance(
        self, items: Sequence[ContextItem | str], task: str | None = None
    ) -> tuple[list[RelevanceScore], str | None]:
        """Score relevance for all items without changing the context."""
        document = prepare_document(items, task, self._settings)
        if not document.items:
            return [], document.task
        return self._scorer.score_items(document.items, document.task), document.task

    def prioritize(
        self, items: Sequence[ContextItem | str], task: str | None = None
    ) -> tuple[list[PrioritizedItem], str | None]:
        """Prioritize items without changing the context."""
        document = prepare_document(items, task, self._settings)
        if not document.items:
            return [], document.task
        scores = self._scorer.score_items(document.items, document.task)
        return self._priorities.prioritize(document.items, scores), document.task
