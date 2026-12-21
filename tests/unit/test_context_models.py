import pytest
from pydantic import ValidationError

from contextforge.models import (
    ContextItem,
    ContextOptimizationRequest,
)


def test_context_item_creation():
    item = ContextItem(
        content="Use Python for backend development.",
        priority=5,
    )

    assert item.priority == 5
    assert item.source is None
    assert item.content == "Use Python for backend development."


def test_context_item_strips_whitespace():
    item = ContextItem(content="  Important information  ")

    assert item.content == "Important information"


def test_context_item_rejects_empty_content():
    with pytest.raises(ValidationError):
        ContextItem(content="")


def test_context_item_validator_rejects_whitespace_content():
    with pytest.raises(ValidationError):
        ContextItem(content="   ")


def test_context_item_rejects_invalid_priority():
    with pytest.raises(ValidationError):
        ContextItem(content="Test content", priority=10)


def test_context_item_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        ContextItem(
            content="Test content",
            unknown_field="not allowed",
        )


def test_optimization_request_creation():
    item = ContextItem(content="Important business information.")

    request = ContextOptimizationRequest(
        items=[item],
        token_budget=4000,
    )

    assert len(request.items) == 1
    assert request.token_budget == 4000


def test_optimization_request_rejects_empty_items():
    with pytest.raises(ValidationError):
        ContextOptimizationRequest(
            items=[],
            token_budget=4000,
        )


def test_optimization_request_rejects_invalid_budget():
    item = ContextItem(content="Test content")

    with pytest.raises(ValidationError):
        ContextOptimizationRequest(
            items=[item],
            token_budget=0,
        )


def test_context_metadata_is_independent():
    first = ContextItem(content="First")
    second = ContextItem(content="Second")

    first.metadata["category"] = "technical"

    assert "category" not in second.metadata
