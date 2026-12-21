"""Context item preparation and validation helpers."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import ValidationError

from contextforge.config.settings import Settings
from contextforge.core.exceptions import InputValidationError
from contextforge.models.context import ContextDocument, ContextItem


def resolve_item_id(item: ContextItem, index: int) -> str:
    """Return the explicit item id or a deterministic positional id."""
    return item.id if item.id is not None else f"item-{index + 1}"


def coerce_item(value: ContextItem | str) -> ContextItem:
    """Convert a plain string or an already validated item into a ContextItem."""
    if isinstance(value, ContextItem):
        return value
    if isinstance(value, str):
        try:
            return ContextItem(content=value)
        except ValidationError as exc:
            raise InputValidationError(
                "Invalid context item: " + _summarize_validation_error(exc)
            ) from exc
    raise InputValidationError(
        "Each context item must be a string or an object with a 'content' field."
    )


def _summarize_validation_error(exc: ValidationError) -> str:
    messages: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = str(error.get("msg", "invalid value"))
        messages.append(f"{location}: {message}" if location else message)
    return "; ".join(messages) if messages else "validation failed"


def prepare_items(
    items: Sequence[ContextItem | str],
    settings: Settings,
    *,
    label: str = "context",
) -> list[ContextItem]:
    """Validate limits, assign unique ids, and return concrete context items.

    Explicit item ids must be unique. Missing ids are assigned as
    ``item-<position>``; if that collides with an explicit id, a numeric suffix
    is added.
    """
    normalized: list[ContextItem] = []
    for raw in items:
        try:
            normalized.append(coerce_item(raw))
        except InputValidationError:
            raise
        except ValidationError as exc:  # pragma: no cover - defensive, coerce wraps
            raise InputValidationError(_summarize_validation_error(exc)) from exc

    if len(normalized) > settings.max_items:
        raise InputValidationError(
            f"The {label} contains {len(normalized)} items; the configured limit is "
            f"{settings.max_items}.",
            details={"item_count": len(normalized), "max_items": settings.max_items},
        )

    explicit_ids: set[str] = set()
    total_chars = 0
    for index, item in enumerate(normalized):
        if item.id is not None:
            if item.id in explicit_ids:
                raise InputValidationError(
                    f"Duplicate item id '{item.id}'. Item ids must be unique.",
                    details={"item_id": item.id, "index": index},
                )
            explicit_ids.add(item.id)
        if len(item.content) > settings.max_item_chars:
            raise InputValidationError(
                f"Item at index {index} has {len(item.content)} characters; the configured "
                f"limit is {settings.max_item_chars}.",
                details={"index": index, "chars": len(item.content)},
            )
        total_chars += len(item.content)

    if total_chars > settings.max_total_chars:
        raise InputValidationError(
            f"The {label} contains {total_chars} characters in total; the configured limit is "
            f"{settings.max_total_chars}.",
            details={"total_chars": total_chars, "max_total_chars": settings.max_total_chars},
        )

    used_ids: set[str] = set(explicit_ids)
    prepared: list[ContextItem] = []
    for index, item in enumerate(normalized):
        if item.id is not None:
            prepared.append(item)
            continue
        base = f"item-{index + 1}"
        candidate = base
        suffix = 2
        while candidate in used_ids:
            candidate = f"{base}-{suffix}"
            suffix += 1
        used_ids.add(candidate)
        prepared.append(item.model_copy(update={"id": candidate}))
    return prepared


def prepare_document(
    items: Sequence[ContextItem | str],
    task: str | None,
    settings: Settings,
) -> ContextDocument:
    """Validate and prepare a document with resolved item ids."""
    cleaned_task = task.strip() if isinstance(task, str) else None
    if cleaned_task == "":
        cleaned_task = None
    if cleaned_task is not None and len(cleaned_task) > settings.max_task_chars:
        raise InputValidationError(
            f"The task description has {len(cleaned_task)} characters; the configured limit is "
            f"{settings.max_task_chars}.",
            details={"chars": len(cleaned_task)},
        )
    return ContextDocument(items=prepare_items(items, settings), task=cleaned_task)
