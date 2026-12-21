"""Benchmark model-specific token counting initialization, caching, and throughput."""

from __future__ import annotations

import json
import statistics
import time
import tracemalloc

from contextforge.config.settings import Settings
from contextforge.core.token_counter_factory import TokenizerFactory


def benchmark_token_counting() -> dict[str, object]:
    """Measure cold initialization, cached lookup, and batch tokenization latency."""
    settings = Settings(hf_offline=True)
    sample_texts = [
        f"Constraint {idx}: Always validate untrusted inputs and use PostgreSQL for storage."
        for idx in range(200)
    ]

    tracemalloc.start()

    # Cold factory creation + first counter initialization (tiktoken).
    factory = TokenizerFactory(settings)
    t0 = time.perf_counter()
    counter = factory.create("gpt-4o-mini")
    cold_init_ms = (time.perf_counter() - t0) * 1000.0

    # Warm cached factory lookup.
    warm_samples: list[float] = []
    for _ in range(50):
        start = time.perf_counter()
        factory.create("gpt-4o-mini")
        warm_samples.append((time.perf_counter() - start) * 1000.0)

    # Batch token counting throughput.
    start = time.perf_counter()
    total_tokens = sum(counter.count_tokens(text) for text in sample_texts)
    batch_ms = (time.perf_counter() - start) * 1000.0

    # Repeat batch to measure steady-state throughput.
    repeat_runs: list[float] = []
    for _ in range(10):
        start = time.perf_counter()
        for text in sample_texts:
            counter.count_tokens(text)
        repeat_runs.append((time.perf_counter() - start) * 1000.0)

    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "model": counter.model_name,
        "backend": counter.backend,
        "tokenizer": counter.tokenizer_id,
        "cold_init_ms": round(cold_init_ms, 3),
        "warm_lookup_median_ms": round(statistics.median(warm_samples), 5),
        "items_per_batch": len(sample_texts),
        "total_tokens_per_batch": total_tokens,
        "first_batch_ms": round(batch_ms, 3),
        "steady_batch_median_ms": round(statistics.median(repeat_runs), 3),
        "items_per_second": round(len(sample_texts) / (statistics.median(repeat_runs) / 1000.0), 1),
        "traced_memory_current_kib": round(current_mem / 1024.0, 1),
        "traced_memory_peak_kib": round(peak_mem / 1024.0, 1),
    }


if __name__ == "__main__":
    print(json.dumps(benchmark_token_counting(), indent=2))
