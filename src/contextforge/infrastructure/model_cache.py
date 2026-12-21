"""Model cache location helpers.

Hugging Face libraries use their standard cache unless
``CONTEXTFORGE_MODEL_CACHE_DIR`` is set. tiktoken uses a dedicated
``tiktoken`` subdirectory so encoding files are cached consistently.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from contextforge.config.settings import Settings


def default_cache_dir() -> Path:
    """Return the platform-appropriate default cache directory for ContextForge."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
        return root / "ContextForge" / "cache"
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "contextforge"


def resolve_cache_dir(settings: Settings) -> Path:
    """Resolve the cache directory for tokenizers and tokenizer artifacts."""
    if settings.model_cache_dir is not None:
        return settings.model_cache_dir.expanduser()
    return default_cache_dir()


def ensure_cache_dir(path: Path) -> Path:
    """Create the directory if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_tiktoken_cache(cache_dir: Path) -> Path:
    """Point tiktoken at a stable cache directory unless the user already chose one.

    tiktoken reads ``TIKTOKEN_CACHE_DIR`` or ``DATA_GYM_CACHE_DIR`` from the
    environment. Existing values are respected.
    """
    tiktoken_dir = ensure_cache_dir(cache_dir / "tiktoken")
    if not os.environ.get("TIKTOKEN_CACHE_DIR") and not os.environ.get("DATA_GYM_CACHE_DIR"):
        os.environ["TIKTOKEN_CACHE_DIR"] = str(tiktoken_dir)
    return tiktoken_dir
