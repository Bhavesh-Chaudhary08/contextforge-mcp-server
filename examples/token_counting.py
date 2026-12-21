"""Example demonstrating model-specific token counting with TokenizerFactory."""

from __future__ import annotations

import json

from contextforge.config.settings import Settings
from contextforge.core.exceptions import ContextForgeError
from contextforge.core.token_counter_factory import TokenizerFactory


def main() -> None:
    """Count tokens using real tokenizers and show unsupported-model error handling."""
    factory = TokenizerFactory(Settings(hf_offline=True))
    sample = "ContextForge counts real tokens without character heuristics."

    results: list[dict[str, object]] = []
    for model_name in ("gpt-4o-mini", "gpt-4", "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            counter = factory.create(model_name)
            results.append(
                {
                    "model": counter.model_name,
                    "backend": counter.backend,
                    "tokenizer": counter.tokenizer_id,
                    "tokens": counter.count_tokens(sample),
                }
            )
        except ContextForgeError as exc:
            results.append({"model": model_name, "error": exc.code, "message": exc.message})

    try:
        factory.create("nonexistent-model-name")
    except ContextForgeError as exc:
        results.append(
            {"model": "nonexistent-model-name", "error": exc.code, "message": exc.message}
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
