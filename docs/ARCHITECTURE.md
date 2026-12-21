# ContextForge Architecture

ContextForge is a standalone Model Context Protocol (MCP) server for intelligent context engineering, analysis, and budget-aware optimization.

## Architectural Boundary

ContextForge is strictly an explicit tool provider over MCP STDIO transport:

- It does **not** intercept LLM requests automatically.
- It does **not** wrap or proxy downstream LLM APIs.
- It does **not** call an LLM internally.

```mermaid
flowchart TD
    Host["AI Client / MCP Host"] -->|MCP STDIO JSON-RPC| Server["ContextForge MCP Server"]
    Server --> Runtime["ContextForgeRuntime (Lazy Thread-Safe Container)"]
    Runtime --> TF["TokenizerFactory (tiktoken + Hugging Face)"]
    Runtime --> SE["SemanticSimilarityEngine (L2-normalized embeddings + LRU cache)"]
    Runtime --> Analyzer["ContextAnalyzer"]
    Runtime --> Optimizer["ContextOptimizer"]
    Runtime --> Retention["RetentionEvaluator"]

    Analyzer --> Protector["InstructionProtector"]
    Analyzer --> Conflict["ConflictDetector"]
    Analyzer --> Duplicate["DuplicateDetector"]
    Analyzer --> Scorer["RelevanceScorer"]
    Analyzer --> Priority["PriorityAnalyzer"]

    Optimizer --> Protector
    Optimizer --> Conflict
    Optimizer --> Duplicate
    Optimizer --> Scorer
    Optimizer --> Priority
    Optimizer --> Budget["BudgetOptimizer (0/1 Knapsack / Greedy)"]
```

## Layering

1. **MCP Boundary (`src/contextforge/mcp/`)**:
   - `server.py` wires `MCPServer` metadata and registers five focused tool modules (`system`, `token_tools`, `semantic_tools`, `analysis_tools`, `optimization_tools`).
   - `tools/common.py` executes synchronous core logic inside `anyio.to_thread.run_sync` and maps `ContextForgeError` subclasses to structured `ToolErrorInfo` payloads while hiding unexpected tracebacks from clients.
2. **Core Engine (`src/contextforge/core/`)**:
   - **Token Counting**: `TokenizerFactory` validates model names (rejecting path-like inputs), selects `TiktokenTokenCounter` or `HuggingFaceTokenCounter`, caches initialized counters, and never substitutes character-based heuristics.
   - **Semantic Similarity**: `SemanticSimilarityEngine` batches texts through an `EmbeddingProvider`, applies L2 normalization, computes cosine similarity, and caches normalized vectors in a bounded LRU cache.
   - **Conflict-Aware Duplicate Detection**: `DuplicateDetector` classifies exact, normalized, near, semantic, and partial-overlap pairs. Every non-exact candidate is evaluated by `ConflictDetector` first; conflicting pairs receive `keep_both_conflict` and are never marked for removal.
   - **Contradiction Detection**: `ConflictDetector` identifies explicit negations, opposite directive families, incompatible numeric bounds, and competing instructions, returning confidence scores, evidence, and `is_direct` flags.
   - **Instruction Protection**: `InstructionProtector` protects `system`/`mandatory` roles, explicit `mandatory=True` flags, `metadata.protected=True`, `HIGH`/`CRITICAL` priorities, explicit constraint patterns, and negative directives.
   - **Multi-Signal Relevance & Prioritization**: `RelevanceScorer` computes normalized, explainable scores across up to 8 configurable signals (redistributing missing signals such as absent `task` or `timestamp`), and `PriorityAnalyzer` groups items into seven ordered categories.
   - **Budget-Aware Optimization**: `ContextOptimizer` resolves non-conflicting duplicates, remaps dependencies, locks protected items + their transitive dependencies, checks budget feasibility, and delegates selection to `BudgetOptimizer`:
     - Exact 0/1 knapsack dynamic programming (`exact_knapsack`, `optimality_guaranteed=True`) when there are no free dependencies and item count/capacity stay within configured limits.
     - Deterministic greedy approximation (`greedy_approximation` or `dependency_greedy`, `optimality_guaranteed=False`) otherwise.
   - **Retention Evaluation**: `RetentionEvaluator` evaluates retention across five weighted dimensions (`mandatory`, `constraint`, `information`, `unique`, `relevant`) and reports lost items with severity and best semantic match.
3. **Models & Configuration (`src/contextforge/models/`, `src/contextforge/config/`)**:
   - Strict Pydantic v2 models validate inputs at external boundaries (`extra="forbid"` on context items and weights).
   - `Settings` loads `CONTEXTFORGE_*` environment variables and `.env` files.
4. **Infrastructure (`src/contextforge/infrastructure/`)**:
   - `SentenceTransformerEmbeddingProvider` loads local `sentence-transformers` models with offline support (`hf_offline`).
   - `model_cache.py` resolves platform cache paths and configures `TIKTOKEN_CACHE_DIR`.
   - `logging.py` directs all logs exclusively to `stderr` so `stdout` remains clean for MCP STDIO framing.
