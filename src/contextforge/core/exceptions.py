"""Exception hierarchy for ContextForge.

Every error that can reach an MCP tool boundary derives from
:class:`ContextForgeError` and carries a stable ``code`` plus optional
``details``. Tool responses expose the code and a safe message, never a stack
trace.
"""

from __future__ import annotations

from typing import Any


class ContextForgeError(Exception):
    """Base class for all expected ContextForge errors."""

    code: str = "contextforge_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}


class InputValidationError(ContextForgeError):
    """Raised when user-provided input fails validation."""

    code = "invalid_input"


# Tokenization errors -------------------------------------------------------


class TokenizerError(ContextForgeError):
    """Base class for tokenizer related errors."""

    code = "tokenizer_error"


class InvalidModelError(TokenizerError):
    """Raised when a model name is syntactically invalid."""

    code = "invalid_model"


class UnsupportedModelError(TokenizerError):
    """Raised when no tokenizer backend supports a model."""

    code = "unsupported_model"


class TokenizerUnavailableError(TokenizerError):
    """Raised when a tokenizer backend cannot be initialized."""

    code = "tokenizer_unavailable"


class TokenizationError(TokenizerError):
    """Raised when encoding text fails for an initialized tokenizer."""

    code = "tokenization_failed"


# Embedding errors ----------------------------------------------------------


class EmbeddingError(ContextForgeError):
    """Base class for embedding related errors."""

    code = "embedding_error"


class EmbeddingModelUnavailableError(EmbeddingError):
    """Raised when the embedding model cannot be loaded or is not installed."""

    code = "embedding_model_unavailable"


class EmbeddingGenerationError(EmbeddingError):
    """Raised when embeddings cannot be generated for valid input text."""

    code = "embedding_generation_failed"


# Optimization errors -------------------------------------------------------


class OptimizationError(ContextForgeError):
    """Base class for optimization errors."""

    code = "optimization_error"
