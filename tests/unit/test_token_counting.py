"""Tests for model-specific token counting and the tokenizer factory."""

from __future__ import annotations

import sys
from typing import Any

import pytest
import tiktoken

from contextforge.config.settings import Settings
from contextforge.core.exceptions import (
    InputValidationError,
    InvalidModelError,
    TokenizationError,
    TokenizerUnavailableError,
    UnsupportedModelError,
)
from contextforge.core.huggingface_counter import HuggingFaceTokenCounter
from contextforge.core.tiktoken_counter import TiktokenTokenCounter
from contextforge.core.token_counter_factory import TokenizerFactory, validate_model_name


def test_tiktoken_counter_counts_real_tokens(
    tokenizer_factory: TokenizerFactory,
) -> None:
    counter = tokenizer_factory.create("gpt-4o-mini")
    assert counter.backend == "tiktoken"
    assert counter.model_name == "gpt-4o-mini"
    assert counter.tokenizer_id == "o200k_base"
    assert counter.count_tokens("Hello world, this is a test.") == 8
    assert counter.count_tokens("Hello world") == 2
    assert counter.count_tokens("") == 0
    assert counter.count_many(["Hello world", "test"]) == [2, 1]


def test_tiktoken_handles_special_token_text_and_validates_input() -> None:
    counter = TiktokenTokenCounter("gpt-4o-mini", tiktoken.encoding_for_model("gpt-4o-mini"))
    assert counter.count_tokens("<|endoftext|> literal") > 0
    with pytest.raises(InputValidationError):
        counter.count_tokens(123)  # type: ignore[arg-type]
    with pytest.raises(InputValidationError):
        counter.count_many("not-a-list")


def test_tiktoken_wraps_tokenization_errors() -> None:
    class BrokenEncoding:
        name = "broken"

        def encode(self, *args: Any, **kwargs: Any) -> list[int]:
            raise RuntimeError("encoding failed")

    counter = TiktokenTokenCounter("gpt-4o-mini", BrokenEncoding())
    with pytest.raises(TokenizationError) as exc_info:
        counter.count_tokens("Hello")
    assert exc_info.value.code == "tokenization_failed"


def test_factory_accepts_explicit_tiktoken_prefix(tokenizer_factory: TokenizerFactory) -> None:
    counter = tokenizer_factory.create("tiktoken:gpt-4o-mini")
    assert counter.backend == "tiktoken"
    assert counter.model_name == "gpt-4o-mini"


def test_factory_caches_counter_instances(tokenizer_factory: TokenizerFactory) -> None:
    first = tokenizer_factory.create("gpt-4o-mini")
    second = tokenizer_factory.create("gpt-4o-mini")
    assert first is second


@pytest.mark.parametrize(
    "model",
    ["", "   ", "x" * 201, "../evil/model", "a\\b", "/absolute/model", "bad model!", "~home"],
)
def test_validate_model_name_rejects_invalid_names(model: str) -> None:
    with pytest.raises(InvalidModelError):
        validate_model_name(model)


def test_validate_model_name_rejects_non_strings() -> None:
    with pytest.raises(InvalidModelError):
        validate_model_name(123)  # type: ignore[arg-type]


def test_validate_model_name_accepts_supported_forms() -> None:
    assert validate_model_name("  gpt-4o-mini  ") == "gpt-4o-mini"
    assert validate_model_name("hf:bert-base-uncased") == "hf:bert-base-uncased"
    assert validate_model_name("meta-llama/Meta-Llama-3-8B") == "meta-llama/Meta-Llama-3-8B"


def test_factory_rejects_path_like_and_unknown_models(tokenizer_factory: TokenizerFactory) -> None:
    with pytest.raises(InvalidModelError):
        tokenizer_factory.create("../../etc/passwd")
    with pytest.raises(UnsupportedModelError) as exc_info:
        tokenizer_factory.create("unknown-model-xyz")
    assert exc_info.value.code == "unsupported_model"
    assert exc_info.value.details["model"] == "unknown-model-xyz"


def test_factory_uses_huggingface_backend_for_repository_ids_offline() -> None:
    factory = TokenizerFactory(Settings(hf_offline=True))
    for model in (
        "sentence-transformers/all-MiniLM-L6-v2",
        "hf:sentence-transformers/all-MiniLM-L6-v2",
    ):
        counter = factory.create(model)
        assert counter.backend == "huggingface"
        assert counter.model_name == "sentence-transformers/all-MiniLM-L6-v2"
        assert counter.tokenizer_id == "sentence-transformers/all-MiniLM-L6-v2"
        count = counter.count_tokens("Hello world, this is a test.")
        assert count == 8
        assert counter.count_tokens("") == 0


def test_factory_reports_unavailable_huggingface_model_offline() -> None:
    factory = TokenizerFactory(Settings(hf_offline=True))
    with pytest.raises(TokenizerUnavailableError) as exc_info:
        factory.create("hf:contextforge-does-not-exist/model")
    assert exc_info.value.code == "tokenizer_unavailable"
    assert exc_info.value.details["backend"] == "huggingface"


def test_factory_reports_missing_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = TokenizerFactory(Settings(hf_offline=True))
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(TokenizerUnavailableError) as exc_info:
        factory._build_huggingface("some-org/some-model")
    assert "not installed" in exc_info.value.message


def test_factory_wraps_tiktoken_init_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    real_encoding_for_model = tiktoken.encoding_for_model

    def failing(name: str) -> Any:
        raise RuntimeError("network unavailable")

    monkeypatch.setattr(tiktoken, "encoding_for_model", failing)
    factory = TokenizerFactory(Settings())
    with pytest.raises(TokenizerUnavailableError):
        factory.create("gpt-4o-mini")

    calls = {"count": 0}

    def fail_on_second(name: str) -> Any:
        calls["count"] += 1
        if calls["count"] == 1:
            return real_encoding_for_model(name)
        raise RuntimeError("cache corrupted")

    monkeypatch.setattr(tiktoken, "encoding_for_model", fail_on_second)
    factory2 = TokenizerFactory(Settings())
    with pytest.raises(TokenizerUnavailableError):
        factory2.create("gpt-4o-mini")


def test_huggingface_counter_wraps_tokenization_errors_and_validates() -> None:
    class GoodTokenizer:
        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": list(range(len(text.split())))}

    class BrokenTokenizer:
        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            raise RuntimeError("tokenizer failure")

    good = HuggingFaceTokenCounter("org/model", GoodTokenizer())
    assert good.count_tokens("one two three") == 3
    assert good.backend == "huggingface"
    with pytest.raises(InputValidationError):
        good.count_tokens(None)  # type: ignore[arg-type]

    broken = HuggingFaceTokenCounter("org/model", BrokenTokenizer())
    with pytest.raises(TokenizationError):
        broken.count_tokens("hello")


def test_factory_clear_cache_removes_instances(tokenizer_factory: TokenizerFactory) -> None:
    first = tokenizer_factory.create("gpt-4o-mini")
    tokenizer_factory.clear_cache()
    second = tokenizer_factory.create("gpt-4o-mini")
    assert first is not second
    assert tokenizer_factory.list_backends() == ["tiktoken", "huggingface"]
