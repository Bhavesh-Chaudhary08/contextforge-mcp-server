"""Tests for conflict-aware duplicate detection."""

from __future__ import annotations

import pytest

from contextforge.config.settings import Settings
from contextforge.core.duplicate_detector import DuplicateDetector
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.models.analysis import (
    DuplicateAction,
    DuplicateClassification,
    DuplicatePair,
)
from contextforge.models.context import ContextItem


@pytest.fixture
def detector(
    test_settings: Settings, embedding_engine: SemanticSimilarityEngine
) -> DuplicateDetector:
    return DuplicateDetector(test_settings, embedding_engine)


def detect_pair(detector: DuplicateDetector, text_a: str, text_b: str) -> DuplicatePair | None:
    report = detector.detect([ContextItem(content=text_a), ContextItem(content=text_b)])
    return report.pairs[0] if report.pairs else None


def test_exact_duplicate(detector: DuplicateDetector) -> None:
    pair = detect_pair(detector, "Use FastAPI for the backend.", "Use FastAPI for the backend.")
    assert pair is not None
    assert pair.classification == DuplicateClassification.EXACT
    assert pair.similarity == 1.0
    assert pair.recommended_action == DuplicateAction.REMOVE_DUPLICATE
    assert pair.original_id == "item-1"
    assert pair.duplicate_id == "item-2"
    assert pair.conflict_detected is False
    assert pair.original_text == "Use FastAPI for the backend."


def test_normalized_duplicate(detector: DuplicateDetector) -> None:
    pair = detect_pair(detector, "Use FastAPI for the backend.", "use fastapi for the backend")
    assert pair is not None
    assert pair.classification == DuplicateClassification.NORMALIZED
    assert pair.recommended_action == DuplicateAction.REMOVE_DUPLICATE


def test_near_duplicate(detector: DuplicateDetector) -> None:
    pair = detect_pair(detector, "Use FastAPI for backend.", "Use FastAPI for the backend.")
    assert pair is not None
    assert pair.classification == DuplicateClassification.NEAR
    assert pair.lexical_similarity is not None
    assert pair.similarity >= 0.85
    assert pair.recommended_action == DuplicateAction.REMOVE_DUPLICATE


def test_semantic_duplicate_paraphrase(detector: DuplicateDetector) -> None:
    pair = detect_pair(
        detector,
        "Use FastAPI for the backend.",
        "FastAPI should be used to implement the backend.",
    )
    assert pair is not None
    assert pair.classification == DuplicateClassification.SEMANTIC
    assert pair.semantic_similarity is not None
    assert pair.semantic_similarity >= 0.85
    assert pair.recommended_action == DuplicateAction.REMOVE_DUPLICATE
    assert pair.conflict_detected is False
    assert "Semantic similarity" in pair.reason


def test_conflict_blocks_duplicate_removal(detector: DuplicateDetector) -> None:
    pair = detect_pair(detector, "Use PostgreSQL.", "Do not use PostgreSQL.")
    assert pair is not None
    assert pair.conflict_detected is True
    assert pair.conflict_type == "direct_contradiction"
    assert pair.recommended_action == DuplicateAction.KEEP_BOTH_CONFLICT
    assert "must be kept" in pair.reason
    never_commit = detect_pair(
        detector,
        "Never commit secrets to the repository.",
        "Commit secrets to the repository.",
    )
    assert never_commit is not None
    assert never_commit.conflict_detected is True
    assert never_commit.recommended_action == DuplicateAction.KEEP_BOTH_CONFLICT


def test_partial_overlap_containment(detector: DuplicateDetector) -> None:
    pair = detect_pair(detector, "Use Python 3.12.", "Use Python 3.12 for the backend.")
    assert pair is not None
    assert pair.classification == DuplicateClassification.PARTIAL_OVERLAP
    assert pair.recommended_action == DuplicateAction.MERGE_MANUALLY
    assert pair.conflict_detected is False
    assert "contained" in pair.reason or "Content tokens" in pair.reason


def test_shared_sentence_partial_overlap(detector: DuplicateDetector) -> None:
    text_a = "Deploy the service with Docker. Always write unit tests for new features."
    text_b = "Deploy the service with Docker. Keep the changelog up to date."
    report = detector.detect([ContextItem(content=text_a), ContextItem(content=text_b)])
    assert report.total_pairs == 1
    pair = report.pairs[0]
    assert pair.classification == DuplicateClassification.PARTIAL_OVERLAP
    assert pair.recommended_action == DuplicateAction.MERGE_MANUALLY
    assert "share a sentence" in pair.reason


def test_unrelated_items_have_no_duplicates(detector: DuplicateDetector) -> None:
    report = detector.detect(
        [
            ContextItem(content="Use FastAPI for the backend."),
            ContextItem(content="Use PostgreSQL for storage."),
            ContextItem(content="The weather is nice today."),
        ]
    )
    assert report.total_pairs == 0
    assert report.pairs == []
    assert report.warnings == []


def test_detect_handles_fewer_than_two_items(detector: DuplicateDetector) -> None:
    assert detector.detect([]).total_pairs == 0
    assert detector.detect([ContextItem(content="Use FastAPI.")]).total_pairs == 0


def test_report_counts_and_conflict_warning(detector: DuplicateDetector) -> None:
    items = [
        ContextItem(content="Use PostgreSQL."),
        ContextItem(content="Do not use PostgreSQL."),
        ContextItem(content="Deploy with Docker."),
        ContextItem(content="Deploy with Docker."),
        ContextItem(content="Use Python 3.12."),
        ContextItem(content="Use Python 3.12 for the backend."),
        ContextItem(content="The weather is nice today."),
    ]
    report = detector.detect(items)
    assert report.total_pairs == len(report.pairs)
    assert (
        report.exact + report.normalized + report.near + report.semantic + report.partial_overlap
        == report.total_pairs
    )
    assert report.exact == 1
    assert report.partial_overlap == 2
    assert report.conflict_blocked == 1
    assert report.warnings
    assert "conflicting statements" in report.warnings[0]
    actions = {pair.recommended_action for pair in report.pairs}
    assert DuplicateAction.KEEP_BOTH_CONFLICT in actions
    assert DuplicateAction.MERGE_MANUALLY in actions
    assert DuplicateAction.REMOVE_DUPLICATE in actions
    # Pairs are sorted by similarity descending.
    similarities = [pair.similarity for pair in report.pairs]
    assert similarities == sorted(similarities, reverse=True)


def test_explicit_ids_are_reported(detector: DuplicateDetector) -> None:
    report = detector.detect(
        [
            ContextItem(id="alpha", content="Deploy with Docker."),
            ContextItem(id="beta", content="Deploy with Docker."),
        ]
    )
    assert report.pairs[0].original_id == "alpha"
    assert report.pairs[0].duplicate_id == "beta"
