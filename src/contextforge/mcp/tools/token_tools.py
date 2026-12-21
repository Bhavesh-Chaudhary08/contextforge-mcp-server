"""Token counting tool."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from contextforge.core.context_utils import prepare_items, resolve_item_id
from contextforge.core.exceptions import InputValidationError
from contextforge.core.runtime import ContextForgeRuntime
from contextforge.mcp.tools.common import fallback_error, run_core
from contextforge.models.analysis import ItemTokenCount
from contextforge.models.context import ContextItem
from contextforge.models.responses import CountTokensResponse

_READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def register_token_tools(server: MCPServer[Any], runtime: ContextForgeRuntime) -> None:
    """Register token counting tools on the MCP server."""

    @server.tool(
        name="count_tokens",
        title="Count tokens",
        annotations=_READ_ONLY,
    )
    async def count_tokens(
        text: Annotated[
            str | None,
            Field(description="A single text to tokenize. Provide text, items, or both."),
        ] = None,
        items: Annotated[
            list[ContextItem | str] | None,
            Field(
                description=(
                    "Context items to tokenize item by item. Each item is a string or an "
                    "object with at least a 'content' field."
                )
            ),
        ] = None,
        model: Annotated[
            str | None,
            Field(
                description=(
                    "Model name used to select the tokenizer. OpenAI-compatible names use "
                    "tiktoken (for example gpt-4o-mini). Hugging Face ids use the 'hf:' "
                    "prefix or an 'org/model' form. Defaults to the server default model."
                )
            ),
        ] = None,
    ) -> CountTokensResponse:
        """Count tokens with the real tokenizer for the requested model.

        Returns the tokenizer backend, the concrete tokenizer id (encoding name
        or Hugging Face model id), per-item counts, and the total. Unsupported
        or invalid models return structured errors; the tool never falls back
        to an approximate character-based estimate.
        """
        settings = runtime.settings
        model_name = model if model is not None else settings.default_model

        def work() -> CountTokensResponse:
            if text is None and items is None:
                raise InputValidationError("Provide either 'text' or 'items' (or both).")
            if text is not None and not isinstance(text, str):
                raise InputValidationError("'text' must be a string.")
            counter = runtime.tokenizer_factory.create(model_name)
            text_count: int | None = None
            item_counts: list[ItemTokenCount] = []
            if text is not None:
                text_count = counter.count_tokens(text)
            if items is not None:
                prepared = prepare_items(items, settings)
                item_counts = [
                    ItemTokenCount(
                        item_id=resolve_item_id(item, index),
                        token_count=counter.count_tokens(item.content),
                    )
                    for index, item in enumerate(prepared)
                ]
            total = (text_count or 0) + sum(entry.token_count for entry in item_counts)
            return CountTokensResponse(
                success=True,
                model=counter.model_name,
                backend=counter.backend,
                tokenizer=counter.tokenizer_id,
                text_token_count=text_count,
                items=item_counts,
                total_tokens=total,
            )

        result, error = await run_core("count_tokens", work)
        if error is not None or result is None:
            return CountTokensResponse(success=False, error=fallback_error(error), model=model_name)
        return result
