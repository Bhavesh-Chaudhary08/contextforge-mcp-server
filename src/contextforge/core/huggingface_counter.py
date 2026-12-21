"""Hugging Face tokenizer-backed token counter."""

from __future__ import annotations

from typing import Any

from contextforge.core.exceptions import TokenizationError
from contextforge.core.token_counter import TokenCounter


class HuggingFaceTokenCounter(TokenCounter):
    """Counts tokens with a ``transformers`` tokenizer instance."""

    def __init__(self, model_name: str, tokenizer: Any) -> None:
        self._model_name = model_name
        self._tokenizer = tokenizer

    @property
    def backend(self) -> str:
        return "huggingface"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def tokenizer_id(self) -> str:
        return self._model_name

    def count_tokens(self, text: str) -> int:
        self.validate_text(text)
        try:
            encoded: Any = self._tokenizer(text, add_special_tokens=False)
            input_ids: Any = encoded["input_ids"]
            return len(input_ids)
        except Exception as exc:
            raise TokenizationError(
                f"Hugging Face tokenizer failed to tokenize text for model "
                f"'{self._model_name}': {type(exc).__name__}.",
                details={"model": self._model_name, "backend": self.backend},
            ) from exc
