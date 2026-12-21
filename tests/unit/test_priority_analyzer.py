"""Tests for context prioritization."""

from __future__ import annotations

from contextforge.config.settings import Settings
from contextforge.core.priority_analyzer import CATEGORY_ORDER, PriorityAnalyzer
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.models.context import ContextItem, ContextRole
from contextforge.models.scoring import (
    PriorityCategory,
    RelevanceScore,
)


def make_score(item_id: str, value: float, task_relevance: float | None = None) -> RelevanceScore:
    components: dict[str, float] = {"importance": 0.5}
    if task_relevance is not None:
        components["task_relevance"] = task_relevance
    return RelevanceScore(item_id=item_id, score=value, components=components, weights={})


def test_empty_items_return_empty(test_settings: Settings) -> None:
    analyzer = PriorityAnalyzer(test_settings)
    assert analyzer.prioritize([], []) == []


def test_categories_and_ranking() -> None:
    settings = Settings()
    analyzer = PriorityAnalyzer(settings)
    items = [
        ContextItem(id="plain", content="The weather was nice today."),
        ContextItem(id="sys", content="You are helpful.", role=ContextRole.SYSTEM),
        ContextItem(id="constraint", content="Never commit secrets."),
        ContextItem(id="pref", content="Prefer tabs.", role=ContextRole.USER_PREFERENCE),
        ContextItem(id="task", content="Ship the release.", role=ContextRole.TASK),
        ContextItem(id="relevant", content="Use FastAPI for the API."),
        ContextItem(
            id="history-high", content="Last sprint we shipped v2.", role=ContextRole.HISTORY
        ),
        ContextItem(id="history-low", content="We had pizza on Friday.", role=ContextRole.HISTORY),
        ContextItem(
            id="bg-high", content="Service architecture overview.", role=ContextRole.BACKGROUND
        ),
        ContextItem(id="bg-low", content="Office plant notes.", role=ContextRole.BACKGROUND),
    ]
    scores = [
        make_score("plain", 0.60),
        make_score("sys", 0.80),
        make_score("constraint", 0.70),
        make_score("pref", 0.55),
        make_score("task", 0.50),
        make_score("relevant", 0.65, task_relevance=0.60),
        make_score("history-high", 0.50),
        make_score("history-low", 0.20),
        make_score("bg-high", 0.30),
        make_score("bg-low", 0.10),
    ]
    prioritized = analyzer.prioritize(items, scores)
    by_id = {entry.item_id: entry for entry in prioritized}
    assert by_id["sys"].category == PriorityCategory.SYSTEM_INSTRUCTION
    assert by_id["constraint"].category == PriorityCategory.MANDATORY_CONSTRAINT
    assert by_id["pref"].category == PriorityCategory.USER_PREFERENCE
    assert by_id["task"].category == PriorityCategory.TASK_INFORMATION
    assert by_id["relevant"].category == PriorityCategory.TASK_INFORMATION
    assert by_id["history-high"].category == PriorityCategory.RELEVANT_HISTORY
    assert by_id["history-low"].category == PriorityCategory.LOW_RELEVANCE
    assert by_id["bg-high"].category == PriorityCategory.GENERAL_BACKGROUND
    assert by_id["bg-low"].category == PriorityCategory.LOW_RELEVANCE
    assert by_id["plain"].category == PriorityCategory.GENERAL_BACKGROUND

    ranks = [entry.rank for entry in prioritized]
    assert ranks == list(range(1, len(items) + 1))
    category_orders = [CATEGORY_ORDER[entry.category] for entry in prioritized]
    assert category_orders == sorted(category_orders)
    # Within mandatory_constraint the higher score comes first.
    mandatory_entries = [
        entry for entry in prioritized if entry.category == PriorityCategory.MANDATORY_CONSTRAINT
    ]
    assert [entry.item_id for entry in mandatory_entries] == ["constraint"]
    # Original index and content are preserved.
    for entry in prioritized:
        assert items[entry.original_index].id == entry.item_id
    assert by_id["sys"].content == "You are helpful."
    assert by_id["history-high"].explanation


def test_mandatory_role_and_general_low_score() -> None:
    analyzer = PriorityAnalyzer(Settings())
    items = [
        ContextItem(id="mand", content="Answer in English.", role=ContextRole.MANDATORY),
        ContextItem(id="general-low", content="Some background."),
        ContextItem(id="general-mid", content="Some background two."),
        ContextItem(id="history-no-score", content="Old note.", role=ContextRole.HISTORY),
    ]
    scores = [
        make_score("mand", 0.30),
        make_score("general-low", 0.10),
        make_score("general-mid", 0.30),
        make_score("history-no-score", 0.20),
    ]
    prioritized = analyzer.prioritize(items, scores)
    by_id = {entry.item_id: entry for entry in prioritized}
    assert by_id["mand"].category == PriorityCategory.MANDATORY_CONSTRAINT
    assert by_id["general-low"].category == PriorityCategory.LOW_RELEVANCE
    assert by_id["general-mid"].category == PriorityCategory.GENERAL_BACKGROUND
    assert by_id["history-no-score"].category == PriorityCategory.LOW_RELEVANCE


def test_missing_score_uses_zero() -> None:
    analyzer = PriorityAnalyzer(Settings())
    items = [ContextItem(id="a", content="The weather was nice.")]
    prioritized = analyzer.prioritize(items, [])
    assert prioritized[0].relevance_score == 0.0
    assert prioritized[0].category == PriorityCategory.LOW_RELEVANCE


def test_priority_integration_with_real_scores(
    embedding_engine: SemanticSimilarityEngine,
) -> None:
    from contextforge.core.relevance_scorer import RelevanceScorer

    settings = Settings(embedding_cache_size=128)
    scorer = RelevanceScorer(settings, embedding_engine)
    items = [
        ContextItem(content="Use FastAPI for the backend."),
        ContextItem(content="The weather was nice during the sprint demo."),
    ]
    scores = scorer.score_items(items, task="Build an async FastAPI backend")
    prioritized = PriorityAnalyzer(settings).prioritize(items, scores)
    assert prioritized[0].item_id == "item-1"
    assert prioritized[0].category == PriorityCategory.TASK_INFORMATION
    assert prioritized[1].category in {
        PriorityCategory.LOW_RELEVANCE,
        PriorityCategory.GENERAL_BACKGROUND,
    }
