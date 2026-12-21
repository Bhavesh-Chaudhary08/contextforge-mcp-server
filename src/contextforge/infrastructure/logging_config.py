import logging
import sys

from contextforge.config import get_settings


def configure_logging() -> None:
    """Configure centralized application logging."""

    settings = get_settings()

    log_level = getattr(
        logging,
        settings.log_level.upper(),
        logging.INFO,
    )

    logger = logging.getLogger("contextforge")
    logger.setLevel(log_level)
    logger.propagate = False

    # Avoid duplicate handlers when configuration is called repeatedly.
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)

        formatter = logging.Formatter(
            fmt=("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        handler.setFormatter(formatter)
        logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced ContextForge logger."""

    return logging.getLogger(f"contextforge.{name}")
