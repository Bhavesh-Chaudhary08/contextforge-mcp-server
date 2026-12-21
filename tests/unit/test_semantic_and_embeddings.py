"""Tests for embeddings, semantic similarity, and the embedding provider."""

from __future__ import annotations

import sys
from collections.abc import Sequence

import numpy as np
import pytest

from contextforge.config.settings import Settings
from contextforge.core.exceptions import (
    EmbeddingGenerationError,
    EmbeddingModelUnavailableError,
    InputValidationError,
)
from contextforge.core.semantic_similarity import (
    SemanticSimilarityEngine,
    cosine_similarity,
    normalize_embeddings,
)
from contextforge.infrastructure.embedding_provider import (
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    clear_embedding_provider_cache,
    get_embedding_provider,
)


class StubProvider(EmbeddingProvider):
    """Deterministic provider for unit tests."""

    def __init__(
        self, vectors: dict[str, list[float]] | None = None, *, fail: bool = False
    ) -> None:
        self.calls: list[list[str]] = []
        self._vectors = vectors
        self._fail = fail

    @property
    def model_name(self) -> str:
        return "stub-model"

    @property
    def backend(self) -> str:
        return "stub"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self.calls.append(list(texts))
        if self._fail:
            raise EmbeddingGenerationError("stub failure")
        if self._vectors is not None:
            return np.asarray([self._vectors[text] for text in texts], dtype=np.float32)
        rows = []
        for text in texts:
            rows.append([float(len(text)), float(text.count("a")), 1.0, 0.5])
        return np.asarray(rows, dtype=np.float32)


def test_normalize_embeddings_handles_zero_rows() -> None:
    matrix = np.asarray([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normalized = normalize_embeddings(matrix)
    assert normalized.dtype == np.float32
    assert normalized[0].tolist() == pytest.approx([0.6, 0.8])
    assert normalized[1].tolist() == [0.0, 0.0]
    with pytest.raises(ValueError):
        normalize_embeddings(np.asarray([1.0, 2.0]))


def test_cosine_similarity_basics() -> None:
    a = np.asarray([1.0, 0.0], dtype=np.float32)
    b = np.asarray([1.0, 1.0], dtype=np.float32)
    assert cosine_similarity(a, b) == pytest.approx(0.7071, abs=1e-4)
    assert cosine_similarity(np.asarray([0.0, 0.0]), a) == 0.0
    assert cosine_similarity(np.asarray([]), np.asarray([])) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity(np.asarray([1.0]), np.asarray([1.0, 2.0]))


def test_engine_embeds_normalized_vectors_with_cache() -> None:
    provider = StubProvider({"hello": [3.0, 4.0, 0.0, 0.0], "world": [0.0, 0.0, 1.0, 0.0]})
    engine = SemanticSimilarityEngine(provider, cache_size=10)
    matrix = engine.embed(["hello", "world"])
    assert matrix.shape == (2, 4)
    assert np.linalg.norm(matrix[0]) == pytest.approx(1.0, abs=1e-5)
    assert provider.calls == [["hello", "world"]]
    # Cached lookups (including whitespace variants) do not call the provider again.
    again = engine.embed(["  hello  "])
    np.testing.assert_allclose(again, matrix[0:1], atol=1e-6)
    assert provider.calls == [["hello", "world"]]
    assert engine.model_name == "stub-model"
    assert engine.backend == "stub"


def test_engine_cache_eviction_and_disabled_cache() -> None:
    provider = StubProvider()
    engine = SemanticSimilarityEngine(provider, cache_size=1)
    engine.embed(["aaa"])
    engine.embed(["bb"])
    engine.embed(["aaa"])
    assert provider.calls == [["aaa"], ["bb"], ["aaa"]]

    no_cache_provider = StubProvider()
    no_cache_engine = SemanticSimilarityEngine(no_cache_provider, cache_size=0)
    no_cache_engine.embed(["one"])
    no_cache_engine.embed(["one"])
    assert len(no_cache_provider.calls) == 2

    engine.clear_cache()
    engine.embed(["aaa"])
    assert len(provider.calls) == 4


def test_engine_validates_inputs() -> None:
    engine = SemanticSimilarityEngine(StubProvider())
    with pytest.raises(InputValidationError):
        engine.embed("single string")  # type: ignore[arg-type]
    with pytest.raises(InputValidationError):
        engine.embed([""])
    with pytest.raises(InputValidationError):
        engine.embed(["   "])
    with pytest.raises(InputValidationError):
        engine.embed([123])  # type: ignore[list-item]
    assert engine.embed([]).shape == (0, 0)
    assert engine.similarity_matrix([]).shape == (0, 0)


def test_engine_similarity_and_matrix() -> None:
    vectors = {
        "a": [1.0, 0.0],
        "b": [1.0, 0.0],
        "c": [0.0, 1.0],
    }
    engine = SemanticSimilarityEngine(StubProvider(vectors))
    assert engine.similarity("a", "b") == pytest.approx(1.0)
    assert engine.similarity("a", "c") == pytest.approx(0.0)
    matrix = engine.similarity_matrix(["a", "b", "c"])
    assert matrix.shape == (3, 3)
    assert matrix.dtype == np.float32
    assert matrix[0, 1] == pytest.approx(1.0)
    assert matrix[0, 2] == pytest.approx(0.0)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-6)
    single = engine.similarity_matrix(["a"])
    assert single[0, 0] == pytest.approx(1.0)
    assert engine.embed_one("a").tolist() == pytest.approx([1.0, 0.0])


def test_engine_propagates_provider_errors() -> None:
    engine = SemanticSimilarityEngine(StubProvider(fail=True))
    with pytest.raises(EmbeddingGenerationError):
        engine.embed(["hello"])


def test_engine_rejects_mismatched_embedding_count() -> None:
    class ShortProvider(StubProvider):
        def encode(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((1, 2), dtype=np.float32)

    engine = SemanticSimilarityEngine(ShortProvider())
    with pytest.raises(InputValidationError):
        engine.embed(["one", "two"])


def test_real_engine_recognizes_paraphrases_and_detects_unrelated_text(
    embedding_engine: SemanticSimilarityEngine,
) -> None:
    paraphrase = embedding_engine.similarity(
        "Use FastAPI for the backend.",
        "FastAPI should be used to implement the backend.",
    )
    unrelated = embedding_engine.similarity(
        "Use PostgreSQL for storage.",
        "The weather is nice today.",
    )
    assert paraphrase >= 0.85
    assert unrelated < 0.4
    vectors = embedding_engine.embed(["Use FastAPI for the backend.", "hello"])
    assert vectors.shape[1] == 384
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0, abs=1e-4)


def test_provider_encode_validates_and_batches() -> None:
    provider = SentenceTransformerEmbeddingProvider(
        "stub", cache_dir=None, offline=True, device=None, batch_size=2
    )

    class FakeModel:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            self.calls.append(texts)
            return np.ones((len(texts), 3), dtype=np.float64)

    model = FakeModel()
    provider._model = model
    result = provider.encode(["a", "b", "c"])
    assert result.shape == (3, 3)
    assert result.dtype == np.float32
    assert model.calls == [["a", "b", "c"]]
    assert provider.encode([]).shape == (0, 0)
    with pytest.raises(EmbeddingGenerationError):
        provider.encode("single")
    with pytest.raises(EmbeddingGenerationError):
        provider.encode(["ok", "   "])
    with pytest.raises(EmbeddingGenerationError):
        provider.encode([1])  # type: ignore[list-item]


def test_provider_wraps_model_encode_failures_and_bad_shapes() -> None:
    provider = SentenceTransformerEmbeddingProvider(
        "stub", cache_dir=None, offline=True, device=None, batch_size=2
    )

    class FailingModel:
        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            raise RuntimeError("boom")

    provider._model = FailingModel()
    with pytest.raises(EmbeddingGenerationError):
        provider.encode(["hello"])

    class WrongShapeModel:
        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            return np.ones((1, 2, 3), dtype=np.float32)

    provider._model = WrongShapeModel()
    with pytest.raises(EmbeddingGenerationError):
        provider.encode(["one", "two"])


def test_provider_reports_unavailable_model_offline() -> None:
    provider = SentenceTransformerEmbeddingProvider(
        "contextforge-nonexistent-model-xyz",
        cache_dir=None,
        offline=True,
        device=None,
        batch_size=4,
    )
    with pytest.raises(EmbeddingModelUnavailableError) as exc_info:
        provider.encode(["hello"])
    assert exc_info.value.code == "embedding_model_unavailable"
    assert exc_info.value.details["model"] == "contextforge-nonexistent-model-xyz"


def test_provider_reports_missing_sentence_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = SentenceTransformerEmbeddingProvider(
        "some/model", cache_dir=None, offline=True, device=None, batch_size=4
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingModelUnavailableError) as exc_info:
        provider.encode(["hello"])
    assert "not installed" in exc_info.value.message


def test_provider_factory_caches_instances() -> None:
    settings = Settings(embedding_model="stub/model-a")
    first = get_embedding_provider(settings)
    second = get_embedding_provider(settings)
    assert first is second
    other = get_embedding_provider(Settings(embedding_model="stub/model-b"))
    assert other is not first
    clear_embedding_provider_cache()
    third = get_embedding_provider(settings)
    assert third is not first
