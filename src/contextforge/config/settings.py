"""Application settings loaded from environment variables and an optional .env file.

All variables use the ``CONTEXTFORGE_`` prefix. Nested models use the double
underscore delimiter, for example ``CONTEXTFORGE_RELEVANCE_WEIGHTS__IMPORTANCE``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
EnvironmentName = Literal["development", "staging", "production", "test"]


class RelevanceWeights(BaseModel):
    """Weights for the multi-signal relevance score.

    Defaults were chosen to give task relevance the largest share, keep
    mandatory instructions and user priorities strong, and let recency and
    dependency signals act as small tie breakers. The weights are configurable
    through environment variables and are always reported with every score.
    """

    model_config = ConfigDict(extra="forbid")

    task_relevance: float = Field(default=0.30, ge=0.0, le=1.0)
    importance: float = Field(default=0.15, ge=0.0, le=1.0)
    recency: float = Field(default=0.05, ge=0.0, le=1.0)
    mandatory: float = Field(default=0.15, ge=0.0, le=1.0)
    uniqueness: float = Field(default=0.10, ge=0.0, le=1.0)
    instruction_priority: float = Field(default=0.10, ge=0.0, le=1.0)
    dependency: float = Field(default=0.05, ge=0.0, le=1.0)
    user_priority: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _require_positive_total(self) -> Self:
        if self.total() <= 0.0:
            raise ValueError("Relevance weights must sum to a value greater than zero.")
        return self

    def total(self) -> float:
        """Return the sum of all configured weights."""
        return float(
            self.task_relevance
            + self.importance
            + self.recency
            + self.mandatory
            + self.uniqueness
            + self.instruction_priority
            + self.dependency
            + self.user_priority
        )

    def as_dict(self) -> dict[str, float]:
        """Return the weights as a plain dictionary."""
        return {
            "task_relevance": self.task_relevance,
            "importance": self.importance,
            "recency": self.recency,
            "mandatory": self.mandatory,
            "uniqueness": self.uniqueness,
            "instruction_priority": self.instruction_priority,
            "dependency": self.dependency,
            "user_priority": self.user_priority,
        }


class RetentionWeights(BaseModel):
    """Weights for the information retention score.

    Mandatory instructions dominate the score, followed by semantic
    information retention. The weights are configurable.
    """

    model_config = ConfigDict(extra="forbid")

    mandatory: float = Field(default=0.35, ge=0.0, le=1.0)
    constraint: float = Field(default=0.20, ge=0.0, le=1.0)
    information: float = Field(default=0.25, ge=0.0, le=1.0)
    unique: float = Field(default=0.10, ge=0.0, le=1.0)
    relevant: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _require_positive_total(self) -> Self:
        if self.total() <= 0.0:
            raise ValueError("Retention weights must sum to a value greater than zero.")
        return self

    def total(self) -> float:
        """Return the sum of all configured weights."""
        return float(
            self.mandatory + self.constraint + self.information + self.unique + self.relevant
        )

    def as_dict(self) -> dict[str, float]:
        """Return the weights as a plain dictionary."""
        return {
            "mandatory": self.mandatory,
            "constraint": self.constraint,
            "information": self.information,
            "unique": self.unique,
            "relevant": self.relevant,
        }


class Settings(BaseSettings):
    """Runtime configuration for the ContextForge server and core engine."""

    model_config = SettingsConfigDict(
        env_prefix="CONTEXTFORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        case_sensitive=False,
        protected_namespaces=(),
    )

    environment: EnvironmentName = "development"
    log_level: LogLevel = "INFO"

    default_model: str = "gpt-4o-mini"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "auto"
    embedding_batch_size: int = Field(default=32, ge=1, le=1024)
    embedding_cache_size: int = Field(default=4096, ge=0, le=1_000_000)

    # Semantic and duplicate thresholds (calibrated for all-MiniLM-L6-v2; see docs).
    semantic_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    near_duplicate_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    partial_overlap_containment_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    partial_overlap_similarity_floor: float = Field(default=0.60, ge=0.0, le=1.0)
    candidate_similarity_floor: float = Field(default=0.45, ge=-1.0, le=1.0)

    # Conflict detection thresholds.
    negation_core_threshold: float = Field(default=0.82, ge=0.0, le=1.0)
    negation_potential_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    negation_candidate_floor: float = Field(default=0.35, ge=-1.0, le=1.0)
    antonym_overlap_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    directive_qualifier_threshold: float = Field(default=0.60, ge=0.0, le=1.0)

    # Relevance and priority thresholds.
    relevance_weights: RelevanceWeights = Field(default_factory=RelevanceWeights)
    recency_half_life_days: float = Field(default=30.0, gt=0.0)
    priority_high_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    priority_medium_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    priority_low_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    task_relevance_category_threshold: float = Field(default=0.45, ge=0.0, le=1.0)

    # Retention evaluation.
    retention_weights: RetentionWeights = Field(default_factory=RetentionWeights)
    retention_relevance_threshold: float = Field(default=0.50, ge=0.0, le=1.0)

    # Optimizer limits.
    optimizer_exact_item_limit: int = Field(default=60, ge=0, le=10_000)
    optimizer_exact_capacity_limit: int = Field(default=200_000, ge=1, le=10_000_000)

    # Input safety limits.
    max_items: int = Field(default=1000, ge=1, le=100_000)
    max_item_chars: int = Field(default=100_000, ge=1, le=10_000_000)
    max_total_chars: int = Field(default=2_000_000, ge=1, le=100_000_000)
    max_task_chars: int = Field(default=20_000, ge=1, le=1_000_000)

    # Model cache and offline behaviour.
    hf_offline: bool = False
    model_cache_dir: Path | None = None

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("default_model", "embedding_model")
    @classmethod
    def _non_empty_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model name must not be empty.")
        return cleaned

    @field_validator("embedding_device")
    @classmethod
    def _normalize_device(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            return "auto"
        return cleaned

    @field_validator("model_cache_dir")
    @classmethod
    def _expand_cache_dir(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        return value.expanduser()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear the cached settings instance (used by tests)."""
    get_settings.cache_clear()
