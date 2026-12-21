"""Tests for deterministic text helpers."""

from __future__ import annotations

from contextforge.core.text_utils import (
    content_token_set,
    content_tokens,
    is_token_subset,
    join_unique,
    normalize_entity,
    normalize_for_comparison,
    normalize_whitespace,
    normalized_contains,
    split_qualifier,
    split_sentences,
    token_containment,
    token_jaccard,
    tokenize,
)


def test_normalize_whitespace_collapses_and_strips() -> None:
    assert normalize_whitespace("  Use   FastAPI\n\tnow  ") == "Use FastAPI now"


def test_normalize_for_comparison_handles_case_punctuation_and_quotes() -> None:
    assert normalize_for_comparison("Don\u2019t use PostgreSQL!") == "dont use postgresql"
    assert normalize_for_comparison("Use FastAPI.") == normalize_for_comparison("use  fastapi")


def test_normalized_contains_requires_whole_words() -> None:
    assert normalized_contains("use python 3 12", "use python 3 12 for the backend")
    assert not normalized_contains("use python 3 1", "use python 3 12 for the backend")
    assert not normalized_contains("", "anything")
    assert not normalized_contains("same", "same")


def test_split_sentences_keeps_version_numbers_together() -> None:
    sentences = split_sentences("Use Python 3.12. Deploy it now!\nNever skip tests?")
    assert sentences == ["Use Python 3.12.", "Deploy it now!", "Never skip tests?"]
    assert split_sentences("   ") == []


def test_tokenize_and_content_tokens() -> None:
    assert tokenize("Use Python 3.12, don't skip GPT-4o!") == [
        "use",
        "python",
        "3.12",
        "don't",
        "skip",
        "gpt",
        "4",
        "o",
    ]
    tokens = content_tokens("Use the Python 3.12 runtime for the backend")
    assert tokens == ["use", "python", "3.12", "runtime", "backend"]
    assert content_token_set("Use the backend") == {"use", "backend"}


def test_set_metrics() -> None:
    assert token_containment({"a", "b"}, {"a", "b", "c"}) == 1.0
    assert token_containment({"a", "d"}, {"a", "b"}) == 0.5
    assert token_containment(set(), {"a"}) == 0.0
    assert token_jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert token_jaccard(set(), set()) == 1.0
    assert is_token_subset({"a"}, {"a", "b"})
    assert not is_token_subset(set(), {"a"})
    assert not is_token_subset({"a", "b"}, {"a"})


def test_split_qualifier_variants() -> None:
    assert split_qualifier("FastAPI for the backend") == ("FastAPI", "the backend")
    assert split_qualifier("FastAPI") == ("FastAPI", None)
    assert split_qualifier("Python 3.12 in production") == ("Python 3.12", "production")


def test_normalize_entity_removes_articles() -> None:
    assert normalize_entity("The FastAPI.") == "fastapi"
    assert normalize_entity("A Django app") == "django app"


def test_join_unique_preserves_order_and_skips_empties() -> None:
    assert join_unique(["b", "", "a", "b", "c"]) == "b; a; c"
