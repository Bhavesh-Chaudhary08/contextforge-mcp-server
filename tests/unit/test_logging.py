import logging

from contextforge.infrastructure import (
    configure_logging,
    get_logger,
)


def test_logger_uses_contextforge_namespace():
    logger = get_logger("core")

    assert logger.name == "contextforge.core"


def test_configure_logging_creates_handler():
    configure_logging()

    logger = logging.getLogger("contextforge")

    assert logger.handlers
    assert logger.level == logging.INFO
    assert logger.propagate is False


def test_logging_record_is_captured(caplog):
    configure_logging()

    logger = get_logger("test")

    with caplog.at_level(logging.INFO, logger="contextforge"):
        logger.info("Test logging message")

    assert "Test logging message" in caplog.text
    assert "contextforge.test" in caplog.text


def test_repeated_configuration_does_not_duplicate_handlers():
    configure_logging()

    logger = logging.getLogger("contextforge")
    initial_handler_count = len(logger.handlers)

    configure_logging()

    assert len(logger.handlers) == initial_handler_count
