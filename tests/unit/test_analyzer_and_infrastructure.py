"""Tests for ContextAnalyzer, ContextForgeRuntime, logging, cache, and tool helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from contextforge.config.settings import Settings
from contextforge.core.context_analyzer import ContextAnalyzer
from contextforge.core.exceptions import InputValidationError
from contextforge.core.runtime import ContextForgeRuntime
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.core.token_counter_factory import TokenizerFactory
from contextforge.infrastructure.logging import configure_logging, get_logger
from contextforge.infrastructure.model_cache import (
    configure_tiktoken_cache,
    default_cache_dir,
    ensure_cache_dir,
    resolve_cache_dir,
)
from contextforge.mcp.tools.common import fallback_error, run_core
from contextforge.models.context import ContextItem
from contextforge.models.responses import ToolErrorInfo


def test_context_analyzer_full_and_focused_methods(
    test_settings: Settings,
    tokenizer_factory: TokenizerFactory,
    embedding_engine: SemanticSimilarityEngine,
    sample_items: list[ContextItem],
    sample_task: str,
) -> None:
    analyzer = ContextAnalyzer(test_settings, tokenizer_factory, embedding_engine)

    empty_report = analyzer.analyze([])
    assert empty_report.summary.total_items == 0
    assert empty_report.embeddings is None
    assert empty_report.warnings

    assert analyzer.score_relevance([], None) == ([], None)
    assert analyzer.prioritize([], None) == ([], None)

    report = analyzer.analyze(sample_items, task=sample_task)
    assert report.model == test_settings.default_model
    assert report.summary.total_items == len(sample_items)
    assert report.summary.total_tokens > 0
    assert report.summary.duplicate_pairs >= 2
    assert report.embeddings is not None
    assert report.embeddings.dimension == 384

    dups = analyzer.detect_duplicates(sample_items)
    assert dups.total_pairs == report.duplicates.total_pairs

    conflicts = analyzer.detect_conflicts(["Use Redis.", "Do not use Redis."])
    assert conflicts.direct_count == 1

    protection = analyzer.protect_instructions(["Never store secrets."])
    assert protection.protected_count == 1

    scores, cleaned_task = analyzer.score_relevance(sample_items, f"  {sample_task}  ")
    assert cleaned_task == sample_task
    assert len(scores) == len(sample_items)

    prioritized, _ = analyzer.prioritize(sample_items, sample_task)
    assert len(prioritized) == len(sample_items)


def test_runtime_lazily_creates_and_reuses_services(test_settings: Settings) -> None:
    runtime = ContextForgeRuntime(test_settings)
    assert runtime.tokenizer_factory is runtime.tokenizer_factory
    assert runtime.similarity_engine is runtime.similarity_engine
    assert runtime.analyzer is runtime.analyzer
    assert runtime.optimizer is runtime.optimizer
    assert runtime.retention_evaluator is runtime.retention_evaluator


def test_logging_writes_to_stderr_and_namespaces_loggers() -> None:
    root = configure_logging("debug")
    assert root.level == logging.DEBUG
    assert root.propagate is False
    assert get_logger("contextforge") is root
    child = get_logger("unit_test_module")
    assert child.name == "contextforge.unit_test_module"


def test_model_cache_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert default_cache_dir().name == "cache" or default_cache_dir().name == "contextforge"
    custom = tmp_path / "models"
    assert resolve_cache_dir(Settings(model_cache_dir=custom)) == custom
    assert resolve_cache_dir(Settings()) == default_cache_dir()

    created = ensure_cache_dir(tmp_path / "nested" / "dir")
    assert created.is_dir()

    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.delenv("DATA_GYM_CACHE_DIR", raising=False)
    tiktoken_dir = configure_tiktoken_cache(custom)
    assert tiktoken_dir == custom / "tiktoken"
    assert tiktoken_dir.is_dir()


async def test_mcp_common_run_core_and_fallback_error() -> None:
    err = ToolErrorInfo(code="custom", message="msg")
    assert fallback_error(err) is err
    default_err = fallback_error(None)
    assert default_err.code == "internal_error"

    value, err_out = await run_core("ok_tool", lambda: 42)
    assert value == 42
    assert err_out is None

    def fail_domain() -> int:
        raise InputValidationError("Bad input", details={"field": "x"})

    value, err_out = await run_core("bad_tool", fail_domain)
    assert value is None
    assert err_out is not None
    assert err_out.code == "invalid_input"
    assert err_out.details == {"field": "x"}

    def fail_unexpected() -> int:
        raise RuntimeError("secret internal stack details")

    value, err_out = await run_core("crash_tool", fail_unexpected)
    assert value is None
    assert err_out is not None
    assert err_out.code == "internal_error"
    assert "secret internal" not in err_out.message
