from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ContextItem(BaseModel):
    """Represents an individual piece of AI context."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    content: str = Field(
        min_length=1,
        max_length=100_000,
        description="The actual information stored in this context item.",
    )

    source: str | None = Field(
        default=None,
        max_length=500,
        description="Optional origin of the context.",
    )

    priority: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Importance level from 1 (lowest) to 5 (highest).",
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional structured information.",
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value:
            raise ValueError("Context content cannot be empty.")
        return value


class ContextOptimizationRequest(BaseModel):
    """Represents a request to optimize multiple context items."""

    model_config = ConfigDict(extra="forbid")

    items: list[ContextItem] = Field(
        min_length=1,
        max_length=500,
        description="Context items to evaluate and optimize.",
    )

    token_budget: int = Field(
        gt=0,
        le=1_000_000,
        description="Maximum allowed token budget.",
    )
