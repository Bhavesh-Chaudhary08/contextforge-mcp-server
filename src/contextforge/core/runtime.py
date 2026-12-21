"""Lazy service container shared by the MCP tools."""

from __future__ import annotations

import threading

from contextforge.config.settings import Settings, get_settings
from contextforge.core.context_analyzer import ContextAnalyzer
from contextforge.core.optimizer import ContextOptimizer
from contextforge.core.retention_evaluator import RetentionEvaluator
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.core.token_counter_factory import TokenizerFactory
from contextforge.infrastructure.embedding_provider import get_embedding_provider


class ContextForgeRuntime:
    """Holds lazily created, shared core services for one server instance."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings: Settings = settings or get_settings()
        # Reentrant: analyzer/optimizer creation acquires the lock and then
        # reads the lazily created tokenizer factory and similarity engine.
        self._lock = threading.RLock()
        self._tokenizer_factory: TokenizerFactory | None = None
        self._engine: SemanticSimilarityEngine | None = None
        self._analyzer: ContextAnalyzer | None = None
        self._optimizer: ContextOptimizer | None = None
        self._retention: RetentionEvaluator | None = None

    @property
    def tokenizer_factory(self) -> TokenizerFactory:
        if self._tokenizer_factory is None:
            with self._lock:
                if self._tokenizer_factory is None:
                    self._tokenizer_factory = TokenizerFactory(self.settings)
        return self._tokenizer_factory

    @property
    def similarity_engine(self) -> SemanticSimilarityEngine:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    provider = get_embedding_provider(self.settings)
                    self._engine = SemanticSimilarityEngine(
                        provider, cache_size=self.settings.embedding_cache_size
                    )
        return self._engine

    @property
    def analyzer(self) -> ContextAnalyzer:
        if self._analyzer is None:
            with self._lock:
                if self._analyzer is None:
                    self._analyzer = ContextAnalyzer(
                        self.settings, self.tokenizer_factory, self.similarity_engine
                    )
        return self._analyzer

    @property
    def optimizer(self) -> ContextOptimizer:
        if self._optimizer is None:
            with self._lock:
                if self._optimizer is None:
                    self._optimizer = ContextOptimizer(
                        self.settings, self.tokenizer_factory, self.similarity_engine
                    )
        return self._optimizer

    @property
    def retention_evaluator(self) -> RetentionEvaluator:
        if self._retention is None:
            with self._lock:
                if self._retention is None:
                    self._retention = RetentionEvaluator(self.settings, self.similarity_engine)
        return self._retention
