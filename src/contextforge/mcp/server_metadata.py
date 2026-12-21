"""Static server metadata shared by the server factory and system tools."""

from __future__ import annotations

SERVER_NAME = "contextforge"
SERVER_TITLE = "ContextForge MCP Server"
SERVER_DESCRIPTION = (
    "Intelligent context engineering and optimization tools for MCP hosts: "
    "model-specific token counting, semantic duplicate and conflict detection, "
    "explainable relevance scoring, instruction protection, budget-aware "
    "optimization, and information retention evaluation."
)
SERVER_INSTRUCTIONS = (
    "ContextForge exposes explicit, read-only tools for working with LLM context. "
    "Call get_server_info first to discover the active configuration. "
    "Use count_tokens before sending large context to learn exact token counts for a model. "
    "Use analyze_context for a full audit (tokens, duplicates, conflicts, relevance, priority). "
    "Use detect_duplicates and detect_conflicts for focused semantic checks; conflicting "
    "statements are always reported and preserved, never merged or deleted. "
    "Use protect_instructions to see which instructions are protected. "
    "Use optimize_context with a token budget to select the most valuable context while "
    "keeping protected instructions, unique information, and both sides of conflicts. "
    "Use evaluate_retention after optimization to measure information loss. "
    "The server never intercepts prompts automatically and never calls an LLM. "
    "Semantic tools use a local sentence-transformers embedding model; when it cannot be "
    "loaded, tools return a structured 'embedding_model_unavailable' error. "
    "Every tool returns structured JSON with a success flag and an error object."
)
