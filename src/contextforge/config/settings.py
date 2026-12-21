import os
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True, slots=True)
class Settings:
    """Central application configuration."""

    app_name: str = "ContextForge MCP Server"
    environment: str = "development"
    log_level: str = "INFO"

    default_token_budget: int = 4000
    semantic_similarity_threshold: float = 0.85

    embedding_model: str = "all-MiniLM-L6-v2"

    cache_enabled: bool = True
    cache_max_size: int = 1000

    @classmethod
    def from_environment(cls) -> "Settings":
        """Load configuration from environment variables."""

        return cls(
            environment=os.getenv("CONTEXTFORGE_ENV", "development"),
            log_level=os.getenv("CONTEXTFORGE_LOG_LEVEL", "INFO"),
            default_token_budget=int(os.getenv("CONTEXTFORGE_TOKEN_BUDGET", "4000")),
            semantic_similarity_threshold=float(
                os.getenv("CONTEXTFORGE_SIMILARITY_THRESHOLD", "0.85")
            ),
            embedding_model=os.getenv(
                "CONTEXTFORGE_EMBEDDING_MODEL",
                "all-MiniLM-L6-v2",
            ),
            cache_enabled=os.getenv("CONTEXTFORGE_CACHE_ENABLED", "true").lower()
            in {"true", "1", "yes"},
            cache_max_size=int(os.getenv("CONTEXTFORGE_CACHE_MAX_SIZE", "1000")),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached application settings instance."""

    return Settings.from_environment()
