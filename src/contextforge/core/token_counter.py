"""Tokenizer abstraction shared by all tokenizer backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from contextforge.core.exceptions import InputValidationError


class TokenCounter(ABC):
    """Common interface for model-specific token counters.

    Implementations must use a real tokenizer. They must never fall back to
    character-based estimates.
    """

    @property
    @abstractmethod
    def backend(self) -> str:
        """Identifier of the tokenizer backend, for example ``tiktoken``."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Resolved model name used by this counter."""

    @property
    @abstractmethod
    def tokenizer_id(self) -> str:
        """Identifier of the concrete tokenizer, such as an encoding name."""

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Return the exact token count for ``text``."""

    def count_many(self, texts: Sequence[str]) -> list[int]:
        """Return token counts for each text in order."""
        if isinstance(texts, (str, bytes)):
            raise InputValidationError("texts must be a sequence of strings, not a single string.")
        return [self.count_tokens(text) for text in texts]

    @staticmethod
    def validate_text(text: str) -> str:
        """Validate that the text is a string before tokenization."""
        if not isinstance(text, str):
            raise InputValidationError(
                f"Text to tokenize must be a string, got {type(text).__name__}."
            )
        return text
