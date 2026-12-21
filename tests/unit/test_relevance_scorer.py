"""Tests for multi-signal relevance scoring."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from contextforge.config.settings import RelevanceWeights, Settings
from contextforge.core.relevance_scorer import RelevanceScorer
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.models.context import ContextItem, ContextRole, PriorityLevel
from contextforge.models.scoring import RelevanceScore


@pytest.fixture
def scorer(test_settings: Settings, embedding_engine: SemanticSimilarityEngine) -> RelevanceScorer:
    return RelevanceScorer(test_settings, embedding_engine)


def test_empty_items_return_no_scores(scorer: RelevanceScorer) -> None:
    assert scorer.score_items([]) == []


def test_task_relevance_drives_ranking(scorer: RelevanceScorer) -> None:
    items = [
        ContextItem(content="Use FastAPI for the backend."),
        ContextItem(content="The weather was nice during the sprint demo."),
        ContextItem(content="Deploy the service with Docker."),
    ]
    scores = scorer.score_items(items, task="Build an async FastAPI backend API")
    assert len(scores) == 3
    by_id = {score.item_id: score for score in scores}
    assert by_id["item-1"].score > by_id["item-2"].score
    first = by_id["item-1"]
    assert "task_relevance" in first.components
    assert first.components["task_relevance"] >= 0.45
    assert sum(first.weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert any("task_relevance" in line for line in first.explanation)
    assert any("Normalized relevance score" in line for line in first.explanation)
    assert all(0.0 <= score.score <= 1.0 for score in scores)


def test_missing_task_redistributes_task_weight(scorer: RelevanceScorer) -> None:
    scores = scorer.score_items([ContextItem(content="Use FastAPI for the backend.")])
    score = scores[0]
    assert "task_relevance" not in score.components
    assert "task_relevance" not in score.weights
    assert sum(score.weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert any("task_relevance weight is redistributed" in line for line in score.explanation)
    assert score.components["uniqueness"] == 1.0


def test_single_item_without_task_uses_uniqueness_one(scorer: RelevanceScorer) -> None:
    score = scorer.score_items([ContextItem(content="Use FastAPI.")])[0]
    assert score.components["uniqueness"] == 1.0
    assert score.components["instruction_priority"] == 0.45


def test_custom_weights_are_applied(
    test_settings: Settings, embedding_engine: SemanticSimilarityEngine
) -> None:
    weights = RelevanceWeights(
        task_relevance=0.0,
        importance=1.0,
        recency=0.0,
        mandatory=0.0,
        uniqueness=0.0,
        instruction_priority=0.0,
        dependency=0.0,
        user_priority=0.0,
    )
    settings = test_settings.model_copy(update={"relevance_weights": weights})
    scorer = RelevanceScorer(settings, embedding_engine)
    scores = scorer.score_items(
        [
            ContextItem(content="Be concise.", role=ContextRole.SYSTEM),
            ContextItem(content="The sky is blue."),
        ],
        task="Write a summary",
    )
    by_id = {score.item_id: score for score in scores}
    assert by_id["item-1"].score == pytest.approx(1.0, abs=1e-3)
    assert by_id["item-2"].score == pytest.approx(0.5, abs=1e-3)
    assert by_id["item-1"].weights["importance"] == 1.0
    assert all(
        weight == 0.0 for name, weight in by_id["item-1"].weights.items() if name != "importance"
    )


def test_zero_total_active_weights_fall_back_to_equal_weights(
    test_settings: Settings, embedding_engine: SemanticSimilarityEngine
) -> None:
    weights = RelevanceWeights(
        task_relevance=1.0,
        importance=0.0,
        recency=0.0,
        mandatory=0.0,
        uniqueness=0.0,
        instruction_priority=0.0,
        dependency=0.0,
        user_priority=0.0,
    )
    scorer = RelevanceScorer(
        test_settings.model_copy(update={"relevance_weights": weights}), embedding_engine
    )
    score = scorer.score_items([ContextItem(content="Use FastAPI.")])[0]
    assert any("equal weights applied" in line for line in score.explanation)
    assert sum(score.weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert score.weights["importance"] == pytest.approx(1.0 / len(score.components), abs=1e-3)


def test_recency_prefers_newer_timestamps(scorer: RelevanceScorer) -> None:
    newest = datetime(2026, 6, 1, tzinfo=UTC)
    items = [
        ContextItem(content="Deployment note one.", timestamp=newest),
        ContextItem(content="Deployment note two.", timestamp=newest - timedelta(days=60)),
        ContextItem(content="Deployment note three."),
    ]
    scores = {score.item_id: score for score in scorer.score_items(items)}
    assert scores["item-1"].components["recency"] == pytest.approx(1.0)
    assert scores["item-2"].components["recency"] == pytest.approx(0.25, abs=1e-3)
    assert scores["item-3"].components["recency"] == pytest.approx(0.5)
    assert scores["item-1"].score > scores["item-2"].score
    assert any("neutral recency" in line for line in scores["item-3"].explanation)


def test_missing_timestamps_redistribute_recency(scorer: RelevanceScorer) -> None:
    score = scorer.score_items(
        [ContextItem(content="Use FastAPI."), ContextItem(content="Use PostgreSQL.")]
    )[0]
    assert "recency" not in score.components
    assert any("recency weight is redistributed" in line for line in score.explanation)


def test_explicit_priority_adds_user_priority_signal(scorer: RelevanceScorer) -> None:
    items = [
        ContextItem(content="Prefer tabs over spaces."),
        ContextItem(
            content="Prefer tabs over spaces.",
            priority=PriorityLevel.CRITICAL,
            id="prioritized",
        ),
    ]
    scores = {score.item_id: score for score in scorer.score_items(items)}
    assert "user_priority" not in scores["item-1"].components
    assert scores["prioritized"].components["user_priority"] == pytest.approx(1.0)
    assert scores["prioritized"].score > scores["item-1"].score


def test_mandatory_signal_and_protection(scorer: RelevanceScorer) -> None:
    items = [
        ContextItem(content="Be concise.", role=ContextRole.SYSTEM),
        ContextItem(content="Be concise.", id="plain"),
    ]
    scores = {score.item_id: score for score in scorer.score_items(items)}
    assert scores["item-1"].protected is True
    assert scores["item-1"].components["mandatory"] == 1.0
    assert scores["plain"].components["mandatory"] == 0.0
    assert scores["item-1"].components["instruction_priority"] == 1.0


def test_uniqueness_drops_for_similar_items(scorer: RelevanceScorer) -> None:
    items = [
        ContextItem(content="Use FastAPI for the backend."),
        ContextItem(content="FastAPI should be used to implement the backend."),
        ContextItem(content="The weather was nice today."),
    ]
    scores = {score.item_id: score for score in scorer.score_items(items)}
    assert scores["item-1"].components["uniqueness"] < 0.5
    assert scores["item-2"].components["uniqueness"] < 0.5
    assert scores["item-3"].components["uniqueness"] > 0.6
    assert any("most similar item is 'item-2'" in line for line in scores["item-1"].explanation)


def test_dependency_signal_uses_declared_and_referenced_ids(scorer: RelevanceScorer) -> None:
    items = [
        ContextItem(id="db", content="Use PostgreSQL for storage."),
        ContextItem(
            id="migrations",
            content="Keep database migrations in the repository.",
            depends_on=["db", "missing-id"],
        ),
        ContextItem(id="misc", content="The weather was nice today."),
    ]
    scores = {score.item_id: score for score in scorer.score_items(items)}
    assert scores["db"].components["dependency"] == 1.0
    assert any("required by 'migrations'" in line for line in scores["db"].explanation)
    assert "dependency" in scores["db"].components
    assert scores["migrations"].components["dependency"] == 1.0
    assert scores["misc"].components["dependency"] == 0.0


def test_instruction_priority_levels(scorer: RelevanceScorer) -> None:
    cases: dict[str, tuple[ContextItem, float]] = {
        "system": (
            ContextItem(content="Be concise.", role=ContextRole.SYSTEM),
            1.0,
        ),
        "explicit": (
            ContextItem(content="Prefer tabs.", priority=PriorityLevel.HIGH),
            0.85,
        ),
        "constraint": (ContextItem(content="Never commit secrets."), 0.75),
        "directive": (ContextItem(content="Use FastAPI for the backend."), 0.45),
        "info": (ContextItem(content="The weather was nice today."), 0.15),
    }
    for item, expected in cases.values():
        score: RelevanceScore = scorer.score_items([item])[0]
        assert score.components["instruction_priority"] == pytest.approx(expected)
