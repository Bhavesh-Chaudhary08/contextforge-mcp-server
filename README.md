# ContextForge MCP Server

**Intelligent Context Engineering and Optimization over the Model Context Protocol (MCP)**

ContextForge is a standalone Python MCP server that equips AI hosts and developer workflows with explicit, explainable tools to measure, audit, protect, and budget-optimize LLM prompt context without ever silently discarding critical instructions or overwriting contradictory statements.

---

## Problem Statement

LLM applications routinely accumulate bloated, noisy, and conflicting context from system prompts, user preferences, retrieved documents, and conversation history. Naive truncation or character-count heuristics cause silent failures:

- Critical system rules or negative constraints (`Do not...`, `Never...`) get truncated when a context window fills up.
- Contradictory instructions get silently merged or dropped instead of surfaced.
- Semantic paraphrases waste tokens while unique low-level details are evicted.
- Token estimates based on `chars / 4` drift significantly from real model tokenizers.

## Why ContextForge Exists

ContextForge treats prompt context as structured engineering data rather than an opaque string. Every analysis and optimization decision is backed by real model tokenizers, local sentence-transformer embeddings, conflict-aware deduplication, instruction protection, exact 0/1 knapsack or documented greedy selection, and transparent per-item explanations.

> **Architectural Boundary:** ContextForge is a standalone MCP server. The MCP client/host explicitly discovers and invokes ContextForge tools. This repository does **not** implement automatic prompt interception or wrap downstream LLM API calls.

---

## Architecture Overview

```mermaid
flowchart TD
    Host["AI Client / MCP Host"] -->|STDIO JSON-RPC| Server["ContextForge MCP Server"]
    Server --> Runtime["ContextForgeRuntime"]
    Runtime --> Tokenizers["TokenizerFactory (tiktoken + Hugging Face)"]
    Runtime --> Embeddings["SemanticSimilarityEngine (all-MiniLM-L6-v2)"]
    Runtime --> Analyzer["ContextAnalyzer"]
    Runtime --> Optimizer["ContextOptimizer"]
    Runtime --> Retention["RetentionEvaluator"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete module breakdown and design rationale.

---

## Features

1. **Model-Specific Token Counting**: Exact token counts via `tiktoken` (OpenAI-compatible models) and `transformers` `AutoTokenizer` (Hugging Face models), with cached counter instances and strict model validation (no silent character-based fallback).
2. **Semantic Similarity Engine**: Local L2-normalized embedding generation (`sentence-transformers/all-MiniLM-L6-v2` by default), cosine similarity scoring, and bounded LRU caching.
3. **Conflict-Aware Duplicate Detection**: Distinguishes exact, normalized, near, semantic, and partial-overlap duplicates while checking every non-exact pair for conflicts first (`keep_both_conflict`).
4. **Contradiction Detection**: Identifies explicit negations, opposite directive families, incompatible numeric bounds, and competing choices with confidence scores and evidence—preserving both sides.
5. **Explainable Multi-Signal Relevance Scoring**: Scores items across up to 8 configurable signals (`task_relevance`, `importance`, `recency`, `mandatory`, `uniqueness`, `instruction_priority`, `dependency`, `user_priority`), redistributing weights cleanly when optional inputs are absent.
6. **Context Prioritization**: Ranks items across 7 ordered priority tiers (`system_instruction`, `mandatory_constraint`, `user_preference`, `task_information`, `relevant_history`, `general_background`, `low_relevance`).
7. **Instruction Protection**: Automatically protects system/mandatory roles, explicit `mandatory` flags, `metadata.protected=true`, `HIGH`/`CRITICAL` priorities, explicit constraints, and negative directives.
8. **Budget-Aware Optimization**: Uses exact 0/1 knapsack dynamic programming when within configured limits (`optimality_guaranteed=True`) and deterministic greedy approximations for larger inputs or dependency graphs (`optimality_guaranteed=False`), refusing unsafe budgets via `budget_infeasible`.
9. **Information Retention Evaluation**: Evaluates retention across 5 weighted dimensions (`mandatory`, `constraint`, `information`, `unique`, `relevant`) and reports lost items with severity and best semantic match.
10. **Unified Context Analysis**: Runs the full read-only audit pipeline in a single structured report.

---

## Technology Stack

- **Python 3.12+**
- **Official MCP Python SDK** (`mcp>=2.0,<3`) over STDIO transport
- **Pydantic v2** & `pydantic-settings` for validation and environment config
- **tiktoken** & **Hugging Face Transformers** for real tokenization
- **Sentence Transformers** & **NumPy** for local semantic embeddings and similarity
- **pytest**, **pytest-asyncio**, **pytest-cov**, **Ruff**, **MyPy (strict)**

---

## Installation

### Virtual Environment & Dependencies (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,tokenizers]"
```

### Virtual Environment & Dependencies (Linux / macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,tokenizers]"
```

See [docs/INSTALLATION.md](docs/INSTALLATION.md) for minimal installs and offline cache configuration.

---

## Running the Server

```bash
python -m contextforge
```

Or via console entry points:

```bash
contextforge
```

---

## MCP Client Configuration

Add ContextForge to an MCP host configuration (such as Claude Desktop):

```json
{
  "mcpServers": {
    "contextforge": {
      "command": "/path/to/contextForge-MCP/.venv/bin/python",
      "args": ["-m", "contextforge"],
      "env": {
        "CONTEXTFORGE_LOG_LEVEL": "INFO",
        "CONTEXTFORGE_HF_OFFLINE": "false"
      }
    }
  }
}
```

On Windows, set `"command"` to `D:\\contextForge-MCP\\.venv\\Scripts\\python.exe`. See [docs/USAGE.md](docs/USAGE.md) for details.

---

## Tool Reference

| Tool | Purpose |
| --- | --- |
| `get_server_info` | Returns server metadata, capabilities, active thresholds, weights, and registered tools |
| `count_tokens` | Counts exact tokens for text and/or items using `tiktoken` or Hugging Face tokenizers |
| `analyze_context` | Runs the full read-only context analysis pipeline |
| `detect_duplicates` | Detects exact, normalized, near, semantic, and partial-overlap pairs with conflict checks |
| `detect_conflicts` | Reports contradictions, incompatible numeric bounds, and competing instructions |
| `score_context_relevance` | Computes normalized, explainable 8-signal relevance scores |
| `prioritize_context` | Categorizes and ranks items across 7 priority tiers |
| `protect_instructions` | Identifies protected instructions and explains protection reasons |
| `optimize_context` | Optimizes context for a token budget while protecting mandatory rules and conflicts |
| `evaluate_retention` | Evaluates information retention and reports lost items and severity |

Full parameter and response schemas are documented in [docs/API_REFERENCE.md](docs/API_REFERENCE.md).

---

## Usage Examples

Runnable Python scripts live in `examples/`:

- [examples/basic_usage.py](examples/basic_usage.py) — full analysis, optimization, and retention workflow
- [examples/token_counting.py](examples/token_counting.py) — `tiktoken` and Hugging Face token counting + error handling
- [examples/context_optimization.py](examples/context_optimization.py) — conflict-preserving optimization under a budget

Run an example:

```bash
python examples/basic_usage.py
```

### Example Input and Output

Running `python examples/basic_usage.py` on 5 sample items (system instruction, duplicate FastAPI items, mandatory rule, and off-topic history) with `budget_tokens=45` produces:

```json
{
  "analysis_summary": {
    "total_items": 5,
    "total_tokens": 39,
    "protected_items": 2,
    "duplicate_pairs": 1,
    "conflict_pairs": 0,
    "direct_conflicts": 0,
    "potential_conflicts": 0,
    "priority_counts": {
      "system_instruction": 1,
      "mandatory_constraint": 1,
      "task_information": 2,
      "low_relevance": 1
    }
  },
  "optimization_status": "ok",
  "retained_ids": [
    "sys",
    "api-1",
    "rule",
    "noise"
  ],
  "removed": [
    {
      "id": "api-2",
      "reason_code": "duplicate"
    }
  ],
  "saved_tokens": 10,
  "retention_score": 1.0
}
```

---

## Configuration Reference

Copy [.env.example](.env.example) to `.env` to override defaults. Every setting uses the `CONTEXTFORGE_` prefix:

| Variable | Default | Description |
| --- | --- | --- |
| `CONTEXTFORGE_ENVIRONMENT` | `development` | `development`, `staging`, `production`, or `test` |
| `CONTEXTFORGE_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |
| `CONTEXTFORGE_DEFAULT_MODEL` | `gpt-4o-mini` | Default tokenizer model |
| `CONTEXTFORGE_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local sentence-transformers model |
| `CONTEXTFORGE_EMBEDDING_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, or `mps` |
| `CONTEXTFORGE_SEMANTIC_THRESHOLD` | `0.85` | Cosine similarity threshold for semantic duplicates/retention |
| `CONTEXTFORGE_HF_OFFLINE` | `false` | Disable Hugging Face Hub network downloads |
| `CONTEXTFORGE_MODEL_CACHE_DIR` | `null` | Optional custom cache directory |
| `CONTEXTFORGE_OPTIMIZER_EXACT_ITEM_LIMIT` | `60` | Maximum free items for exact 0/1 knapsack |
| `CONTEXTFORGE_RELEVANCE_WEIGHTS__*` | see `.env.example` | Per-signal relevance weights |
| `CONTEXTFORGE_RETENTION_WEIGHTS__*` | see `.env.example` | Per-component retention weights |

---

## Testing

Run unit and STDIO integration tests and check code quality gates:

```bash
python -m pytest -v
python -m pytest --cov=contextforge --cov-report=term-missing
ruff check .
ruff format --check .
mypy src/
```

---

## Benchmarks

Run the benchmarks locally to measure real timings on your hardware:

```bash
python benchmarks/benchmark_token_counting.py
python benchmarks/benchmark_optimization.py
```

Measured local results (Windows 11, Python 3.12.7, CPU, `CONTEXTFORGE_HF_OFFLINE=true`):

- **Token Counting (`gpt-4o-mini` / `o200k_base`)**:
  - Cold factory + tokenizer init: `942.729 ms`
  - Warm cached factory lookup (median): `0.005 ms`
  - Steady-state 200-item batch (3,200 tokens): `1.995 ms` (~100,263 items/sec)
- **Embeddings & Optimization (`sentence-transformers/all-MiniLM-L6-v2`)**:
  - Cold embedding model load + first encode: `9910.53 ms`
  - Uncached 20-sentence batch: `32.34 ms` vs cached lookup: `0.0675 ms` (~479x speedup)
  - Full pipeline scaling (`analyze` + `optimize` with 50% token budget):
    - 15 items (221 tokens): `analyze=1111.56 ms`, `optimize=27.96 ms`, `saved=121 tokens`
    - 30 items (448 tokens): `analyze=153.79 ms`, `optimize=91.34 ms`, `saved=289 tokens`
    - 60 items (903 tokens): `analyze=421.73 ms`, `optimize=291.47 ms`, `saved=653 tokens`

---

## Project Structure

```text
contextForge-MCP/
├── src/contextforge/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config/
│   ├── core/
│   ├── infrastructure/
│   ├── mcp/
│   │   └── tools/
│   └── models/
├── tests/
│   ├── fixtures/
│   ├── integration/
│   └── unit/
├── docs/
├── examples/
├── benchmarks/
├── .env.example
├── .gitignore
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## Limitations

- **Conflict Detection Scope**: Rule- and embedding-based negation, opposite-directive, numeric-bound, and competing-choice detection cannot catch arbitrary implicit semantic contradictions across unrelated phrasing without an NLI cross-encoder or LLM.
- **Exact Knapsack Bounds**: Inputs exceeding `optimizer_exact_item_limit` (default 60) or `optimizer_exact_capacity_limit` (default 200,000), or containing dependencies between free items, use a deterministic greedy approximation (`optimality_guaranteed=false`).
- **Offline First-Run Requirement**: Hugging Face tokenizers and `sentence-transformers` models must be cached locally at least once before `CONTEXTFORGE_HF_OFFLINE=true` succeeds.
- **STDIO Transport**: Primary supported MCP transport is STDIO; HTTP/SSE transport is not enabled by default.

---

## Roadmap

- Optional NLI cross-encoder backend for deeper contradiction detection
- Additional tokenizer adapters (e.g., SentencePiece/Anthropic-compatible local tokenizers when offline packages exist)
- Streamable HTTP MCP transport option alongside STDIO
- Richer multi-item dependency visualization in analysis reports

---

## Contributing

Contributions are welcome! Please review [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md), ensure all tests, coverage, Ruff, and strict MyPy checks pass before opening a pull request, and keep documentation synchronized with actual behavior.

---

## License

MIT License — see [LICENSE](LICENSE).
