# API & Tool Reference

All ContextForge MCP tools return structured JSON containing `success: bool` and `error: ToolErrorInfo | null`.

## Input Item Schema (`ContextItem | str`)

Tools accepting `items` accept either plain strings or objects with:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `content` | `str` | required | Non-empty text without null bytes |
| `id` | `str \| null` | `null` | Stable identifier (`item-<n>` assigned if omitted) |
| `role` | `ContextRole` | `"general"` | `system`, `mandatory`, `user_preference`, `task`, `history`, `background`, `general` |
| `priority` | `1 \| 2 \| 3 \| 4 \| null` | `null` | `1=LOW`, `2=MEDIUM`, `3=HIGH`, `4=CRITICAL` |
| `mandatory` | `bool` | `false` | Forces instruction protection |
| `source` | `str \| null` | `null` | Optional origin label |
| `timestamp` | `datetime \| null` | `null` | Used for recency scoring |
| `depends_on` | `list[str]` | `[]` | Item IDs required whenever this item is kept |
| `metadata` | `dict[str, Any]` | `{}` | Set `{"protected": true}` to force protection |

---

## Registered MCP Tools (10)

### 1. `get_server_info`
- **Arguments**: none
- **Returns**: `ServerInfoResponse` (`name`, `version`, `description`, `instructions`, `tools`, `capabilities`, `configuration`).

### 2. `count_tokens`
- **Arguments**: `text: str | None`, `items: list[ContextItem | str] | None`, `model: str | None`
- **Returns**: `CountTokensResponse` (`model`, `backend`, `tokenizer`, `text_token_count`, `items`, `total_tokens`).
- **Errors**: `invalid_input`, `invalid_model`, `unsupported_model`, `tokenizer_unavailable`, `tokenization_error`.

### 3. `analyze_context`
- **Arguments**: `items: list[ContextItem | str]`, `task: str | None`, `model: str | None`
- **Returns**: `AnalyzeContextResponse` wrapping `ContextAnalysisReport` (`tokens`, `protection`, `duplicates`, `conflicts`, `relevance`, `priority`, `embeddings`, `summary`, `warnings`).

### 4. `detect_duplicates`
- **Arguments**: `items: list[ContextItem | str]`
- **Returns**: `DetectDuplicatesResponse` (`embedding_model`, `pairs`, `total_pairs`, `conflict_blocked`, `warnings`).
- **Classifications**: `exact`, `normalized`, `near`, `semantic`, `partial_overlap`.
- **Actions**: `remove_duplicate`, `merge_manually`, `keep_both_conflict`.

### 5. `detect_conflicts`
- **Arguments**: `items: list[ContextItem | str]`
- **Returns**: `DetectConflictsResponse` (`conflicts`, `total`, `direct_count`, `potential_count`, `warnings`).
- **Conflict Types**: `direct_contradiction`, `incompatible_constraint`, `competing_instruction`, `potential_conflict`.

### 6. `score_context_relevance`
- **Arguments**: `items: list[ContextItem | str]`, `task: str | None`
- **Returns**: `ScoreRelevanceResponse` (`task`, `scores`, `configured_weights`, `warnings`).
- **Signals**: `task_relevance`, `importance`, `recency`, `mandatory`, `uniqueness`, `instruction_priority`, `dependency`, `user_priority`.

### 7. `prioritize_context`
- **Arguments**: `items: list[ContextItem | str]`, `task: str | None`
- **Returns**: `PrioritizeContextResponse` (`task`, `prioritized`, `warnings`).
- **Categories** (in rank order): `system_instruction`, `mandatory_constraint`, `user_preference`, `task_information`, `relevant_history`, `general_background`, `low_relevance`.

### 8. `protect_instructions`
- **Arguments**: `items: list[ContextItem | str]`
- **Returns**: `ProtectInstructionsResponse` (`report` with `protected_ids`, `unprotected_ids`, `assessments` including `reasons`, `evidence`, `explanation`).

### 9. `optimize_context`
- **Arguments**: `items: list[ContextItem | str]`, `budget_tokens: int`, `task: str | None`, `model: str | None`
- **Returns**: `OptimizeContextResponse` (`result`: `OptimizationResult` with `status`, `feasible`, `retained`, `removed`, `optimized_context`, `conflicts`, `warnings`, `statistics`).
- **Error on infeasible budget**: `success=false`, `error.code="budget_infeasible"`.

### 10. `evaluate_retention`
- **Arguments**: `original_items: list[ContextItem | str]`, `retained_items: list[ContextItem | str]`
- **Returns**: `EvaluateRetentionResponse` (`report`: `RetentionReport` with `overall_score`, `components`, `retained_item_ids`, `lost_items`, `protected_item_ids`, `protected_lost_item_ids`, `warnings`, `explanation`).
