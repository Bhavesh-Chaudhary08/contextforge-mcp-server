"""Tiktoken-backed token counter for OpenAI-compatible models."""

from __future__ import annotations

from typing import Any

from contextforge.core.exceptions import TokenizationError
from contextforge.core.token_counter import TokenCounter


class TiktokenTokenCounter(TokenCounter):
    """Counts tokens with a ``tiktoken`` encoding."""

    def __init__(self, model_name: str, encoding: Any) -> None:
        self._model_name = model_name
        self._encoding = encoding

    @property
    def backend(self) -> str:
        return "tiktoken"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def tokenizer_id(self) -> str:
        return str(self._encoding.name)

    def count_tokens(self, text: str) -> int:
        self.validate_text(text)
        try:
            # disallowed_special=() treats special-token strings as plain text,
            # which avoids errors on untrusted input.
            tokens: list[int] = self._encoding.encode(text, disallowed_special=())
        except Exception as exc:
            raise TokenizationError(
                f"tiktoken failed to tokenize text for model '{self._model_name}': "
                f"{type(exc).__name__}.",
                details={"model": self._model_name, "backend": self.backend},
            ) from exc
        return len(tokens)
