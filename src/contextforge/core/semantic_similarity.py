"""Semantic similarity engine built on normalized embeddings."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence
from typing import cast

import numpy as np
from numpy.typing import NDArray

from contextforge.core.exceptions import InputValidationError
from contextforge.core.text_utils import normalize_whitespace
from contextforge.infrastructure.embedding_provider import EmbeddingProvider


def normalize_embeddings(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D embedding matrix.

    Zero rows stay zero (no division by zero). Returns float32.
    """
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    normalized = array / safe_norms
    return np.asarray(normalized, dtype=np.float32)


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """Return cosine similarity for two vectors; zero vectors give 0.0."""
    a = np.asarray(vector_a, dtype=np.float32).ravel()
    b = np.asarray(vector_b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        raise ValueError("Vectors must have the same dimension.")
    if a.size == 0:
        return 0.0
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    value = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.clip(value, -1.0, 1.0))


class SemanticSimilarityEngine:
    """Generates cached, normalized embeddings and cosine similarities."""

    def __init__(self, provider: EmbeddingProvider, *, cache_size: int = 4096) -> None:
        self._provider = provider
        self._cache_size = max(0, cache_size)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._provider.model_name

    @property
    def backend(self) -> str:
        return self._provider.backend

    def clear_cache(self) -> None:
        """Clear the in-memory embedding cache."""
        with self._lock:
            self._cache.clear()

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> list[str]:
        if isinstance(texts, (str, bytes)):
            raise InputValidationError("texts must be a sequence of strings, not a single string.")
        text_list = list(texts)
        for index, text in enumerate(text_list):
            if not isinstance(text, str):
                raise InputValidationError(
                    f"Text at index {index} must be a string, got {type(text).__name__}."
                )
            if not text.strip():
                raise InputValidationError(
                    f"Text at index {index} is empty. Semantic analysis requires non-empty text."
                )
        return text_list

    @staticmethod
    def _cache_key(text: str) -> str:
        return normalize_whitespace(text)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return normalized embeddings for the given texts with LRU caching."""
        text_list = self._validate_texts(texts)
        if not text_list:
            return np.zeros((0, 0), dtype=np.float32)

        keys = [self._cache_key(text) for text in text_list]
        resolved: dict[str, np.ndarray] = {}
        missing_keys: list[str] = []
        missing_texts: list[str] = []

        with self._lock:
            for key, text in zip(keys, text_list, strict=True):
                if key in self._cache:
                    self._cache.move_to_end(key)
                    resolved[key] = self._cache[key]
                elif key not in resolved and key not in missing_keys:
                    missing_keys.append(key)
                    missing_texts.append(text)

        if missing_texts:
            raw = self._provider.encode(missing_texts)
            normed = normalize_embeddings(raw)
            if normed.shape[0] != len(missing_texts):
                raise InputValidationError(
                    "Embedding provider returned a mismatched number of vectors."
                )
            with self._lock:
                for key, vector in zip(missing_keys, normed, strict=True):
                    resolved[key] = vector
                    if self._cache_size > 0:
                        self._cache[key] = vector
                        self._cache.move_to_end(key)
                while self._cache_size > 0 and len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)

        stacked = np.vstack([resolved[key] for key in keys])
        matrix = np.asarray(stacked, dtype=np.float32)
        return cast("NDArray[np.float32]", matrix)

    def embed_one(self, text: str) -> np.ndarray:
        """Return the normalized embedding vector for one text."""
        matrix: np.ndarray = self.embed([text])
        row: np.ndarray = matrix[0]
        return row

    def similarity(self, text_a: str, text_b: str) -> float:
        """Return cosine similarity between two texts."""
        matrix = self.embed([text_a, text_b])
        return float(np.clip(float(matrix[0] @ matrix[1]), -1.0, 1.0))

    def similarity_matrix(self, texts: Sequence[str]) -> np.ndarray:
        """Return a symmetric cosine similarity matrix for the texts."""
        text_list = self._validate_texts(texts)
        if not text_list:
            return np.zeros((0, 0), dtype=np.float32)
        embeddings = self.embed(text_list)
        if embeddings.shape[1] == 0:
            return np.zeros((len(text_list), len(text_list)), dtype=np.float32)
        sims = np.asarray(embeddings @ embeddings.T, dtype=np.float32)
        clipped = np.clip(sims, -1.0, 1.0)
        return np.asarray(clipped, dtype=np.float32)
