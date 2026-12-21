"""Tokenizer factory: validates model names, selects a backend, and caches counters."""

from __future__ import annotations

import re
import threading
from typing import Any

from contextforge.config.settings import Settings, get_settings
from contextforge.core.exceptions import (
    InvalidModelError,
    TokenizerUnavailableError,
    UnsupportedModelError,
)
from contextforge.core.huggingface_counter import HuggingFaceTokenCounter
from contextforge.core.tiktoken_counter import TiktokenTokenCounter
from contextforge.core.token_counter import TokenCounter
from contextforge.infrastructure.logging import get_logger
from contextforge.infrastructure.model_cache import configure_tiktoken_cache, resolve_cache_dir

logger = get_logger(__name__)

_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")
_BACKENDS = ("tiktoken", "huggingface")


def validate_model_name(model: str) -> str:
    """Validate and normalize a model name.

    Accepts OpenAI-compatible names (``gpt-4o-mini``), Hugging Face repository
    ids (``org/model``), and explicit backend prefixes (``tiktoken:`` and
    ``hf:``). Path-like names are rejected.
    """
    if not isinstance(model, str):
        raise InvalidModelError(f"Model name must be a string, got {type(model).__name__}.")
    name = model.strip()
    if not name:
        raise InvalidModelError("Model name must not be empty.")
    if len(name) > 200:
        raise InvalidModelError("Model name is too long (maximum 200 characters).")
    if ".." in name or "\\" in name or name.startswith(("/", "~")):
        raise InvalidModelError(
            f"Invalid model name '{name}': path-like model names are not allowed."
        )
    if not _MODEL_NAME_RE.match(name):
        raise InvalidModelError(
            f"Invalid model name '{name}'. Use an OpenAI-compatible model name such as "
            "'gpt-4o-mini' or a Hugging Face repository id such as 'org/model'."
        )
    return name


class TokenizerFactory:
    """Creates and caches model-specific token counters.

    Backend selection:

    1. ``tiktoken:<model>`` forces the tiktoken backend.
    2. ``hf:<model>`` forces the Hugging Face backend.
    3. Otherwise tiktoken is tried first; if the model is unknown to tiktoken
       and the name looks like a Hugging Face repository id (contains ``/``),
       the Hugging Face backend is used.
    4. If no backend supports the model, :class:`UnsupportedModelError` is raised.
       The factory never falls back to an approximate tokenizer.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._cache: dict[tuple[str, str], TokenCounter] = {}
        self._lock = threading.Lock()

    @staticmethod
    def list_backends() -> list[str]:
        """Return the identifiers of all tokenizer backends."""
        return list(_BACKENDS)

    def create(self, model: str) -> TokenCounter:
        """Return a cached token counter for the given model."""
        name = validate_model_name(model)
        backend, target = self._resolve(name)
        key = (backend, target)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached
            counter = self._build(backend, target)
            self._cache[key] = counter
            return counter

    def clear_cache(self) -> None:
        """Clear cached token counters."""
        with self._lock:
            self._cache.clear()

    def _resolve(self, name: str) -> tuple[str, str]:
        lowered = name.lower()
        if lowered.startswith("tiktoken:"):
            target = validate_model_name(name.split(":", 1)[1])
            return ("tiktoken", target)
        if lowered.startswith("hf:"):
            target = validate_model_name(name.split(":", 1)[1])
            return ("huggingface", target)

        import tiktoken

        try:
            tiktoken.encoding_for_model(name)
        except KeyError:
            if "/" in name:
                return ("huggingface", name)
            raise UnsupportedModelError(
                f"No tokenizer backend supports model '{name}'. Use an OpenAI-compatible "
                "model name (for example 'gpt-4o-mini'), a Hugging Face repository id "
                "(for example 'org/model'), or an explicit 'hf:' or 'tiktoken:' prefix.",
                details={"model": name, "backends": list(_BACKENDS)},
            ) from None
        except Exception as exc:
            raise TokenizerUnavailableError(
                f"Could not initialize the tiktoken tokenizer for model '{name}': "
                f"{type(exc).__name__}. The encoding file may need to be downloaded once "
                "or restored from the local cache.",
                details={"model": name, "backend": "tiktoken"},
            ) from exc
        return ("tiktoken", name)

    def _build(self, backend: str, target: str) -> TokenCounter:
        if backend == "tiktoken":
            configure_tiktoken_cache(resolve_cache_dir(self._settings))
            import tiktoken

            try:
                encoding = tiktoken.encoding_for_model(target)
            except Exception as exc:
                raise TokenizerUnavailableError(
                    f"Could not initialize the tiktoken tokenizer for model '{target}': "
                    f"{type(exc).__name__}.",
                    details={"model": target, "backend": "tiktoken"},
                ) from exc
            logger.debug("Created tiktoken counter for model '%s'.", target)
            return TiktokenTokenCounter(model_name=target, encoding=encoding)
        return self._build_huggingface(target)

    def _build_huggingface(self, target: str) -> TokenCounter:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise TokenizerUnavailableError(
                "Hugging Face tokenizers are not installed. Install the optional "
                "dependencies with: pip install -e '.[tokenizers]'",
                details={"model": target, "backend": "huggingface"},
            ) from exc

        kwargs: dict[str, Any] = {
            "local_files_only": self._settings.hf_offline,
            "trust_remote_code": False,
        }
        if self._settings.model_cache_dir is not None:
            kwargs["cache_dir"] = str(self._settings.model_cache_dir)

        try:
            tokenizer = AutoTokenizer.from_pretrained(target, **kwargs)
        except Exception as exc:
            logger.warning(
                "Hugging Face tokenizer '%s' could not be loaded (%s).",
                target,
                type(exc).__name__,
            )
            raise TokenizerUnavailableError(
                f"Could not load Hugging Face tokenizer '{target}': {type(exc).__name__}. "
                "Check the model id, network access, or the offline cache.",
                details={"model": target, "backend": "huggingface"},
            ) from exc
        logger.debug("Created Hugging Face counter for model '%s'.", target)
        return HuggingFaceTokenCounter(model_name=target, tokenizer=tokenizer)
