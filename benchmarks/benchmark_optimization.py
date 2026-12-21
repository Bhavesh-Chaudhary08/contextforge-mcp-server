"""Benchmark embedding generation, similarity, analysis, and optimization scalability."""

from __future__ import annotations

import json
import time
import tracemalloc

from contextforge.config.settings import Settings
from contextforge.core.runtime import ContextForgeRuntime
from contextforge.models.context import ContextItem, ContextRole


def _build_dataset(size: int) -> list[ContextItem]:
    topics = [
        "Use FastAPI for the asynchronous HTTP API layer.",
        "Store relational state in PostgreSQL with parameterized queries.",
        "Never commit API keys or secrets to version control.",
        "Write strict type hints compatible with MyPy strict mode.",
        "Keep response latency below 150 milliseconds at p95.",
        "Document public modules and configuration variables clearly.",
    ]
    items: list[ContextItem] = [
        ContextItem(
            id="sys-0",
            content="You are a senior Python backend engineer.",
            role=ContextRole.SYSTEM,
        )
    ]
    for index in range(1, size):
        topic = topics[index % len(topics)]
        role = ContextRole.MANDATORY if index % 7 == 0 else ContextRole.GENERAL
        items.append(
            ContextItem(
                id=f"item-{index}",
                content=f"[Note {index}] {topic}",
                role=role,
            )
        )
    return items


def benchmark_optimization() -> dict[str, object]:
    """Measure model initialization, cache speedup, and scaling across context sizes."""
    settings = Settings(hf_offline=True, embedding_cache_size=4096)
    runtime = ContextForgeRuntime(settings)
    task = "Design a fast, secure Python backend using FastAPI and PostgreSQL"

    # Measure cold embedding model load + first embed.
    t0 = time.perf_counter()
    runtime.similarity_engine.embed_one(task)
    embedding_cold_init_ms = (time.perf_counter() - t0) * 1000.0

    # Measure uncached vs cached embedding lookup on 20 sentences.
    probe_texts = [f"Probe sentence number {i} for cache benchmark." for i in range(20)]
    t0 = time.perf_counter()
    runtime.similarity_engine.embed(probe_texts)
    uncached_embed_20_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    runtime.similarity_engine.embed(probe_texts)
    cached_embed_20_ms = (time.perf_counter() - t0) * 1000.0

    scalability: list[dict[str, object]] = []
    for size in (15, 30, 60):
        items = _build_dataset(size)
        # Clear item embedding cache entries before each size run so embedding cost is realistic,
        # while keeping the loaded model in memory.
        runtime.similarity_engine.clear_cache()

        tracemalloc.start()
        t_sim = time.perf_counter()
        runtime.similarity_engine.similarity_matrix([item.content for item in items])
        sim_ms = (time.perf_counter() - t_sim) * 1000.0

        t_analyze = time.perf_counter()
        analysis = runtime.analyzer.analyze(items, task=task)
        analyze_ms = (time.perf_counter() - t_analyze) * 1000.0

        budget = max(100, analysis.tokens.total_tokens // 2)
        t_opt = time.perf_counter()
        opt = runtime.optimizer.optimize(items, budget_tokens=budget, task=task)
        opt_ms = (time.perf_counter() - t_opt) * 1000.0

        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        scalability.append(
            {
                "items": size,
                "input_tokens": analysis.tokens.total_tokens,
                "budget_tokens": budget,
                "retained_items": opt.statistics.retained_items,
                "saved_tokens": opt.statistics.saved_tokens,
                "strategy": opt.statistics.strategy.value if opt.statistics.strategy else None,
                "similarity_matrix_ms": round(sim_ms, 2),
                "analyze_ms": round(analyze_ms, 2),
                "optimize_ms": round(opt_ms, 2),
                "peak_traced_kib": round(peak_mem / 1024.0, 1),
            }
        )

    return {
        "embedding_model": settings.embedding_model,
        "embedding_cold_init_ms": round(embedding_cold_init_ms, 2),
        "uncached_embed_20_ms": round(uncached_embed_20_ms, 2),
        "cached_embed_20_ms": round(cached_embed_20_ms, 4),
        "scalability": scalability,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark_optimization(), indent=2))
