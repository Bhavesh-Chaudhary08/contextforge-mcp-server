"""Shared pytest fixtures for ContextForge tests."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from contextforge.config.settings import Settings
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.core.token_counter_factory import TokenizerFactory
from contextforge.infrastructure.embedding_provider import (
    SentenceTransformerEmbeddingProvider,
    clear_embedding_provider_cache,
)
from contextforge.models.context import ContextItem

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    """Settings used by unit tests (embedding cache reduced for speed)."""
    return Settings(embedding_cache_size=512)


@pytest.fixture(scope="session")
def tokenizer_factory(test_settings: Settings) -> TokenizerFactory:
    """Shared tokenizer factory for token counting tests."""
    return TokenizerFactory(test_settings)


@pytest.fixture(scope="session")
def embedding_engine(test_settings: Settings) -> SemanticSimilarityEngine:
    """Shared engine backed by the real cached sentence-transformers model."""
    provider = SentenceTransformerEmbeddingProvider(
        test_settings.embedding_model,
        cache_dir=test_settings.model_cache_dir,
        offline=test_settings.hf_offline,
        device=None,
        batch_size=test_settings.embedding_batch_size,
    )
    return SemanticSimilarityEngine(provider, cache_size=test_settings.embedding_cache_size)


@pytest.fixture(autouse=True)
def _clear_provider_cache() -> Iterator[None]:
    clear_embedding_provider_cache()
    yield
    clear_embedding_provider_cache()


@pytest.fixture(scope="session")
def fixture_data() -> dict[str, Any]:
    raw = (FIXTURES_DIR / "contexts.json").read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(raw)
    return data


@pytest.fixture
def sample_items(fixture_data: dict[str, Any]) -> list[ContextItem]:
    return [ContextItem.model_validate(entry) for entry in fixture_data["items"]]


@pytest.fixture
def sample_task(fixture_data: dict[str, Any]) -> str:
    return str(fixture_data["task"])
