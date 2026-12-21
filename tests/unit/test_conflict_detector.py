"""Tests for contradiction-aware conflict detection."""

from __future__ import annotations

import pytest

from contextforge.config.settings import Settings
from contextforge.core.conflict_detector import (
    ConflictDetector,
    extract_bounds,
    has_negation,
    strip_negations,
)
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.models.analysis import Conflict, ConflictReport, ConflictType
from contextforge.models.context import ContextItem


@pytest.fixture
def detector(
    test_settings: Settings, embedding_engine: SemanticSimilarityEngine
) -> ConflictDetector:
    return ConflictDetector(test_settings, embedding_engine)


def analyze(detector: ConflictDetector, text_a: str, text_b: str) -> Conflict | None:
    return detector.analyze_pair(ContextItem(content=text_a), ContextItem(content=text_b))


def test_negation_helpers() -> None:
    assert has_negation("Do not use PostgreSQL.")
    assert has_negation("Don't commit secrets.")
    assert has_negation("Never commit secrets.")
    assert has_negation("Avoid blocking calls.")
    assert has_negation("No caching is allowed.")
    assert not has_negation("Use PostgreSQL.")
    assert not has_negation("Keep latency no more than 100 ms.")
    assert not has_negation("Support not only JSON but also XML.")
    assert strip_negations("Do not use PostgreSQL.") == "use PostgreSQL."
    assert strip_negations("Never commit secrets.") == "commit secrets."
    assert strip_negations("Avoid using blocking calls.") == "using blocking calls."


def test_extract_bounds_variants() -> None:
    def summary(text: str) -> list[tuple[str, float, str | None]]:
        return [(bound.kind, bound.value, bound.unit) for bound in extract_bounds(text)]

    assert summary("At most 100 tokens per summary.") == [("max", 100.0, "token")]
    assert summary("At least 200 tokens per summary.") == [("min", 200.0, "token")]
    assert summary("Maximum response length is 500 tokens.") == [("max", 500.0, "token")]
    assert summary("Minimum response length must be 1000 tokens.") == [("min", 1000.0, "token")]
    assert summary("No more than 5 tokens.") == [("max", 5.0, "token")]
    assert summary("Do not exceed 30 seconds.") == [("max", 30.0, "second")]
    assert summary("Use >= 3 workers.") == [("min", 3.0, "worker")]
    assert summary("Keep latency within 200 ms.") == [("max", 200.0, "ms")]
    assert summary("Use FastAPI.") == []
    assert summary("No later than 5 days.") == []


def test_explicit_negation_is_direct_contradiction(detector: ConflictDetector) -> None:
    conflict = analyze(detector, "Use PostgreSQL.", "Do not use PostgreSQL.")
    assert conflict is not None
    assert conflict.conflict_type == ConflictType.DIRECT_CONTRADICTION
    assert conflict.is_direct is True
    assert conflict.confidence >= 0.9
    assert conflict.item_a_id == "item-1"
    assert conflict.item_b_id == "item-2"
    assert conflict.text_a == "Use PostgreSQL."
    assert conflict.evidence


def test_negated_negative_and_negative_avoid_direct(detector: ConflictDetector) -> None:
    secrets = analyze(
        detector,
        "Never commit secrets to the repository.",
        "Commit secrets to the repository.",
    )
    assert secrets is not None
    assert secrets.conflict_type == ConflictType.DIRECT_CONTRADICTION
    blocking = analyze(
        detector,
        "Avoid using synchronous blocking calls.",
        "Use synchronous blocking calls.",
    )
    assert blocking is not None
    assert blocking.conflict_type == ConflictType.DIRECT_CONTRADICTION


def test_refinement_is_not_a_conflict(detector: ConflictDetector) -> None:
    assert analyze(detector, "Use Python 3.12.", "Use Python 3.12 for the backend.") is None
    assert (
        analyze(detector, "Use FastAPI.", "FastAPI should be used to implement the backend.")
        is None
    )
    assert analyze(detector, "Use PostgreSQL for storage.", "Use PostgreSQL for analytics.") is None


def test_different_choices_are_competing_not_direct(detector: ConflictDetector) -> None:
    fastapi_django = analyze(detector, "Use FastAPI.", "Use Django.")
    assert fastapi_django is not None
    assert fastapi_django.conflict_type == ConflictType.COMPETING_INSTRUCTION
    assert fastapi_django.is_direct is False
    assert 0.5 <= fastapi_django.confidence <= 0.7
    assert "not a direct contradiction" in fastapi_django.reason or (
        "competing implementation choice" in fastapi_django.reason
    )

    with_qualifier = analyze(
        detector,
        "Use FastAPI for the backend.",
        "Use Django for the backend.",
    )
    assert with_qualifier is not None
    assert with_qualifier.conflict_type == ConflictType.COMPETING_INSTRUCTION
    assert with_qualifier.is_direct is False

    versions = analyze(detector, "Use Python 3.12.", "Use Python 3.11.")
    assert versions is not None
    assert versions.conflict_type == ConflictType.COMPETING_INSTRUCTION
    assert versions.is_direct is False


def test_unrelated_directives_do_not_conflict(detector: ConflictDetector) -> None:
    assert analyze(detector, "Use FastAPI for the backend.", "Use PostgreSQL for storage.") is None
    assert analyze(detector, "Use FastAPI for the backend.", "Use PostgreSQL.") is None
    assert analyze(detector, "Do not use Flask.", "Use FastAPI.") is None


def test_opposite_word_families_are_direct_contradictions(detector: ConflictDetector) -> None:
    caching = analyze(detector, "Enable response caching.", "Disable response caching.")
    assert caching is not None
    assert caching.conflict_type == ConflictType.DIRECT_CONTRADICTION
    assert caching.is_direct is True

    passive = analyze(detector, "Caching must be disabled.", "Enable response caching.")
    assert passive is not None
    assert passive.conflict_type == ConflictType.DIRECT_CONTRADICTION

    visibility = analyze(detector, "The API is public.", "The API is private.")
    assert visibility is not None
    assert visibility.conflict_type == ConflictType.DIRECT_CONTRADICTION


def test_antonyms_avoid_false_positives(detector: ConflictDetector) -> None:
    assert analyze(detector, "Disable logging for health checks.", "Enable logging.") is None
    assert analyze(detector, "Do not use PostgreSQL.", "Avoid using PostgreSQL.") is None


def test_incompatible_numeric_bounds(detector: ConflictDetector) -> None:
    conflict = analyze(
        detector,
        "At most 100 tokens per summary.",
        "At least 200 tokens per summary.",
    )
    assert conflict is not None
    assert conflict.conflict_type == ConflictType.INCOMPATIBLE_CONSTRAINT
    assert conflict.is_direct is True
    assert conflict.confidence >= 0.9
    assert "200" in conflict.reason
    assert "100" in conflict.reason

    length = analyze(
        detector,
        "Maximum response length is 500 tokens.",
        "Minimum response length must be 1000 tokens.",
    )
    assert length is not None
    assert length.conflict_type == ConflictType.INCOMPATIBLE_CONSTRAINT


def test_compatible_or_unrelated_bounds_do_not_conflict(detector: ConflictDetector) -> None:
    assert (
        analyze(detector, "At most 100 tokens per summary.", "At least 50 tokens per summary.")
        is None
    )
    assert analyze(detector, "At most 100 tokens.", "At least 200 seconds.") is None
    assert analyze(detector, "At most 5 retries.", "At least 10 workers.") is None


def test_partial_alignment_with_negation_is_potential_conflict(detector: ConflictDetector) -> None:
    conflict = analyze(
        detector,
        "Do not cache responses.",
        "Cache responses in Redis for performance.",
    )
    assert conflict is not None
    assert conflict.conflict_type == ConflictType.POTENTIAL_CONFLICT
    assert conflict.is_direct is False
    assert conflict.confidence < 0.6


def test_detect_report_and_counts(detector: ConflictDetector) -> None:
    items = [
        ContextItem(content="Use PostgreSQL."),
        ContextItem(content="Do not use PostgreSQL."),
        ContextItem(content="Use FastAPI."),
        ContextItem(content="Use Django."),
        ContextItem(content="At most 100 tokens per summary."),
        ContextItem(content="At least 200 tokens per summary."),
    ]
    report = detector.detect(items)
    assert isinstance(report, ConflictReport)
    assert report.total == len(report.conflicts)
    assert report.direct_count == sum(1 for c in report.conflicts if c.is_direct)
    assert report.potential_count == report.total - report.direct_count
    assert report.direct_count >= 2
    types = {conflict.conflict_type for conflict in report.conflicts}
    assert ConflictType.DIRECT_CONTRADICTION in types
    assert ConflictType.COMPETING_INSTRUCTION in types
    assert ConflictType.INCOMPATIBLE_CONSTRAINT in types
    assert sum(report.counts_by_type.values()) == report.total
    for conflict in report.conflicts:
        assert conflict.item_a_id < conflict.item_b_id or conflict.item_a_id != conflict.item_b_id
        assert conflict.item_a_id != conflict.item_b_id


def test_detect_negation_candidate_gating(detector: ConflictDetector) -> None:
    items = [
        ContextItem(content="Use PostgreSQL."),
        ContextItem(content="Do not use PostgreSQL."),
        ContextItem(content="The weather is nice today."),
    ]
    report = detector.detect(items)
    assert report.total == 1
    assert report.conflicts[0].conflict_type == ConflictType.DIRECT_CONTRADICTION


def test_detect_handles_fewer_than_two_items(detector: ConflictDetector) -> None:
    assert detector.detect([]).total == 0
    assert detector.detect([ContextItem(content="Use FastAPI.")]).total == 0
