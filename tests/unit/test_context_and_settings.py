"""Tests for context models, preparation helpers, and configuration."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from contextforge.config.settings import (
    RelevanceWeights,
    RetentionWeights,
    Settings,
    clear_settings_cache,
    get_settings,
)
from contextforge.core.context_utils import (
    coerce_item,
    prepare_document,
    prepare_items,
    resolve_item_id,
)
from contextforge.core.exceptions import InputValidationError
from contextforge.models.context import ContextDocument, ContextItem, ContextRole, PriorityLevel


def test_context_item_defaults_and_resolved_id() -> None:
    item = ContextItem(content="Use FastAPI.")
    assert item.role == ContextRole.GENERAL
    assert item.priority is None
    assert item.mandatory is False
    assert item.id is None
    resolved = resolve_item_id(item, 2)
    assert resolved == "item-3"
    explicit = ContextItem(id="custom-1", content="Use FastAPI.", role=ContextRole.SYSTEM)
    assert resolve_item_id(explicit, 0) == "custom-1"


def test_context_item_rejects_invalid_values() -> None:
    with pytest.raises(ValidationError):
        ContextItem(content="   ")
    with pytest.raises(ValidationError):
        ContextItem(content="bad\x00content")
    with pytest.raises(ValidationError):
        ContextItem(content="Use FastAPI.", id="bad id!")
    with pytest.raises(ValidationError):
        ContextItem(content="Use FastAPI.", priority=9)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ContextItem(content="Use FastAPI.", depends_on=["  "])


def test_context_item_priority_and_metadata() -> None:
    item = ContextItem(
        content="Never log secrets.",
        priority=PriorityLevel.CRITICAL,
        mandatory=True,
        metadata={"protected": True},
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert item.priority == PriorityLevel.CRITICAL
    assert item.mandatory is True
    assert item.metadata["protected"] is True


def test_document_task_is_normalized() -> None:
    assert ContextDocument(task="   ").task is None
    assert ContextDocument(task="  Build API  ").task == "Build API"


def test_coerce_item_accepts_strings_and_rejects_other_types() -> None:
    assert coerce_item("Hello").content == "Hello"
    item = ContextItem(content="Hello")
    assert coerce_item(item) is item
    with pytest.raises(InputValidationError):
        coerce_item("   ")
    with pytest.raises(InputValidationError):
        coerce_item(123)  # type: ignore[arg-type]


def test_prepare_items_assigns_unique_ids() -> None:
    settings = Settings()
    items = prepare_items(
        [
            "First",
            ContextItem(content="Second", id="item-1"),
            "Third",
            ContextItem(content="Fourth", id="named"),
        ],
        settings,
    )
    assert [item.id for item in items] == ["item-1-2", "item-1", "item-3", "named"]


def test_prepare_items_rejects_duplicate_explicit_ids() -> None:
    settings = Settings()
    with pytest.raises(InputValidationError) as exc_info:
        prepare_items(
            [ContextItem(content="A", id="dup"), ContextItem(content="B", id="dup")],
            settings,
        )
    assert exc_info.value.code == "invalid_input"
    assert exc_info.value.details["item_id"] == "dup"


def test_prepare_items_enforces_limits() -> None:
    with pytest.raises(InputValidationError):
        prepare_items(["one", "two", "three"], Settings(max_items=2))
    with pytest.raises(InputValidationError):
        prepare_items(["x" * 11], Settings(max_item_chars=10))
    with pytest.raises(InputValidationError):
        prepare_items(["12345", "67890"], Settings(max_total_chars=9))


def test_prepare_document_trims_task_and_enforces_task_limit() -> None:
    settings = Settings()
    document = prepare_document(["Hello"], "  Do the task  ", settings)
    assert document.task == "Do the task"
    assert prepare_document(["Hello"], "   ", settings).task is None
    assert prepare_document(["Hello"], None, settings).task is None
    with pytest.raises(InputValidationError):
        prepare_document(["Hello"], "x" * 11, Settings(max_task_chars=10))


def test_settings_defaults_are_sensible() -> None:
    settings = Settings()
    assert settings.default_model == "gpt-4o-mini"
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.semantic_threshold == pytest.approx(0.85)
    assert settings.max_items == 1000
    assert sum(settings.relevance_weights.as_dict().values()) == pytest.approx(1.0)
    assert sum(settings.retention_weights.as_dict().values()) == pytest.approx(1.0)


def test_settings_read_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTEXTFORGE_ENVIRONMENT", "test")
    monkeypatch.setenv("CONTEXTFORGE_LOG_LEVEL", "debug")
    monkeypatch.setenv("CONTEXTFORGE_SEMANTIC_THRESHOLD", "0.75")
    monkeypatch.setenv("CONTEXTFORGE_RELEVANCE_WEIGHTS__IMPORTANCE", "0.25")
    monkeypatch.setenv("CONTEXTFORGE_HF_OFFLINE", "true")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.environment == "test"
    assert settings.log_level == "DEBUG"
    assert settings.semantic_threshold == pytest.approx(0.75)
    assert settings.relevance_weights.importance == pytest.approx(0.25)
    assert settings.hf_offline is True


def test_settings_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValidationError):
        Settings(default_model="   ")
    with pytest.raises(ValidationError):
        Settings(embedding_model="")
    with pytest.raises(ValidationError):
        Settings(semantic_threshold=1.5)
    with pytest.raises(ValidationError):
        Settings(log_level="LOUD")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(recency_half_life_days=0)


def test_weight_models_require_positive_total() -> None:
    with pytest.raises(ValidationError):
        RelevanceWeights(
            task_relevance=0,
            importance=0,
            recency=0,
            mandatory=0,
            uniqueness=0,
            instruction_priority=0,
            dependency=0,
            user_priority=0,
        )
    with pytest.raises(ValidationError):
        RetentionWeights(mandatory=0, constraint=0, information=0, unique=0, relevant=0)


def test_settings_getter_caches_and_resets(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_settings_cache()
    first = get_settings()
    second = get_settings()
    assert first is second
    monkeypatch.setenv("CONTEXTFORGE_LOG_LEVEL", "WARNING")
    clear_settings_cache()
    assert get_settings().log_level == "WARNING"
    clear_settings_cache()


def test_device_and_cache_dir_normalization(tmp_path: object) -> None:
    from pathlib import Path

    cache = Path(str(tmp_path)) / "cache"
    settings = Settings(embedding_device="  CPU ", model_cache_dir=str(cache))
    assert settings.embedding_device == "cpu"
    assert settings.model_cache_dir == cache
    assert Settings(embedding_device="   ").embedding_device == "auto"
