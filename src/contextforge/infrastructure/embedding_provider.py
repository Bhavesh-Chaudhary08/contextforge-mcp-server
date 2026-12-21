"""Local embedding providers backed by sentence-transformers."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from contextforge.config.settings import Settings, get_settings
from contextforge.core.exceptions import EmbeddingGenerationError, EmbeddingModelUnavailableError
from contextforge.infrastructure.logging import get_logger

logger = get_logger(__name__)


class EmbeddingProvider(ABC):
    """Interface for embedding backends."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the embedding model."""

    @property
    @abstractmethod
    def backend(self) -> str:
        """Identifier of the embedding backend."""

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return a 2D float32 array of raw (not normalized) embeddings."""


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Lazy, thread-safe local embedding provider using sentence-transformers.

    The model is loaded on first use and the instance is reused for the
    lifetime of the provider. Custom remote code is never executed.
    """

    def __init__(
        self,
        model_name: str,
        *,
        cache_dir: Path | None,
        offline: bool,
        device: str | None,
        batch_size: int,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._offline = offline
        self._device = device
        self._batch_size = batch_size
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._encode_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def backend(self) -> str:
        return "sentence-transformers"

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingModelUnavailableError(
                    "sentence-transformers is not installed. Install the optional "
                    "dependencies with: pip install -e '.[tokenizers]'",
                    details={"model": self._model_name, "backend": self.backend},
                ) from exc

            kwargs: dict[str, Any] = {"local_files_only": self._offline}
            if self._cache_dir is not None:
                kwargs["cache_folder"] = str(self._cache_dir)
            if self._device is not None:
                kwargs["device"] = self._device
            try:
                model = SentenceTransformer(self._model_name, **kwargs)
            except Exception as exc:
                logger.warning(
                    "Embedding model '%s' could not be loaded (%s).",
                    self._model_name,
                    type(exc).__name__,
                )
                raise EmbeddingModelUnavailableError(
                    f"Could not load embedding model '{self._model_name}': "
                    f"{type(exc).__name__}. Check the model name, network access, or the "
                    "offline cache setting CONTEXTFORGE_HF_OFFLINE.",
                    details={
                        "model": self._model_name,
                        "backend": self.backend,
                        "offline": self._offline,
                    },
                ) from exc
            self._model = model
            logger.debug("Loaded embedding model '%s'.", self._model_name)
            return model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if isinstance(texts, (str, bytes)):
            raise EmbeddingGenerationError("encode expects a sequence of strings.")
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, 0), dtype=np.float32)
        for text in text_list:
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingGenerationError("Cannot embed empty or non-string text.")
        model = self._load_model()
        with self._encode_lock:
            try:
                raw = model.encode(
                    text_list,
                    batch_size=self._batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                )
            except Exception as exc:
                raise EmbeddingGenerationError(
                    f"Embedding generation failed for model '{self._model_name}': "
                    f"{type(exc).__name__}.",
                    details={"model": self._model_name, "backend": self.backend},
                ) from exc
        array = np.asarray(raw, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != len(text_list):
            raise EmbeddingGenerationError(
                "Embedding backend returned an unexpected array shape.",
                details={"model": self._model_name, "expected_rows": len(text_list)},
            )
        return array


_provider_lock = threading.Lock()
_provider_cache: dict[tuple[str, str | None, bool, str | None, int], EmbeddingProvider] = {}


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Return a cached embedding provider for the current settings."""
    resolved = settings or get_settings()
    cache_dir = str(resolved.model_cache_dir) if resolved.model_cache_dir is not None else None
    device = None if resolved.embedding_device == "auto" else resolved.embedding_device
    key = (
        resolved.embedding_model,
        cache_dir,
        resolved.hf_offline,
        device,
        resolved.embedding_batch_size,
    )
    with _provider_lock:
        provider = _provider_cache.get(key)
        if provider is None:
            provider = SentenceTransformerEmbeddingProvider(
                resolved.embedding_model,
                cache_dir=resolved.model_cache_dir,
                offline=resolved.hf_offline,
                device=device,
                batch_size=resolved.embedding_batch_size,
            )
            _provider_cache[key] = provider
        return provider


def clear_embedding_provider_cache() -> None:
    """Clear cached provider instances (used by tests)."""
    with _provider_lock:
        _provider_cache.clear()
