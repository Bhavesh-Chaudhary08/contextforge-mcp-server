# Installation Guide

## Prerequisites

- **Python 3.12 or newer**
- `pip` (or `uv`)
- Optional local model cache or network access on first run to download `sentence-transformers/all-MiniLM-L6-v2` and `tiktoken` encodings (after caching, set `CONTEXTFORGE_HF_OFFLINE=true` for offline runs).

## Windows PowerShell Setup

```powershell
git clone <your-contextforge-mcp-server-repo-url>
cd contextForge-MCP
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,tokenizers]"
```

## Linux / macOS Setup

```bash
git clone <your-contextforge-mcp-server-repo-url>
cd contextForge-MCP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,tokenizers]"
```

## Minimal Install (Without Hugging Face Tokenizers / Embeddings)

```bash
pip install -e .
```

> **Note:** `tiktoken` token counting, `get_server_info`, and `protect_instructions` work without `transformers` or `sentence-transformers`. Semantic tools (`analyze_context`, `detect_duplicates`, `detect_conflicts`, `score_context_relevance`, `prioritize_context`, `optimize_context`, `evaluate_retention`) require the `tokenizers` extra (`sentence-transformers`) and return a structured `embedding_model_unavailable` error if it is missing.

## Configuration

Copy `.env.example` to `.env` if you want persistent local overrides:

```bash
cp .env.example .env
```

All settings use the `CONTEXTFORGE_` prefix. Key environment variables:

- `CONTEXTFORGE_LOG_LEVEL`: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`
- `CONTEXTFORGE_DEFAULT_MODEL`: default model for token counting (default `gpt-4o-mini`)
- `CONTEXTFORGE_EMBEDDING_MODEL`: local sentence-transformers model (default `sentence-transformers/all-MiniLM-L6-v2`)
- `CONTEXTFORGE_HF_OFFLINE`: `true` or `false` (default `false`)
- `CONTEXTFORGE_MODEL_CACHE_DIR`: optional custom cache directory

## Verify Installation

```bash
python -m contextforge --help  # or run the test suite:
python -m pytest -v
```
