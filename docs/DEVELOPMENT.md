# Development Guide

## Project Layout

- `src/contextforge/config/`: Pydantic `Settings` (`CONTEXTFORGE_*` environment variables)
- `src/contextforge/core/`: Tokenizer backends/factory, similarity engine, duplicate/conflict detectors, scorer, priority analyzer, instruction protector, budget optimizer, retention evaluator, unified analyzer & optimizer, runtime container
- `src/contextforge/infrastructure/`: `SentenceTransformerEmbeddingProvider`, cache path helpers, `stderr` logging setup
- `src/contextforge/models/`: Pydantic v2 data and MCP response schemas
- `src/contextforge/mcp/`: `MCPServer` wiring and tool registration
- `tests/unit/` and `tests/integration/`: Unit tests and real STDIO MCP integration tests
- `examples/` and `benchmarks/`: Runnable usage examples and performance benchmarks

## Quality Gates

Run all checks from the repository root with the virtual environment active:

```bash
python -m pytest -v
python -m pytest --cov=contextforge --cov-report=term-missing
ruff check .
ruff format --check .
mypy src/
```

## Coding Standards

- Python 3.12+ with strict typing (`mypy --strict` configured in `pyproject.toml`).
- Formatting and linting enforced with Ruff (`line-length = 100`).
- Never write to `stdout` in library or server code; use `contextforge.infrastructure.logging.get_logger` (writes to `stderr`).
- Never silently drop protected instructions or automatically delete conflicting statements.
- Keep business logic inside `src/contextforge/core/` and keep `src/contextforge/mcp/` thin.

## Running Benchmarks

```bash
python benchmarks/benchmark_token_counting.py
python benchmarks/benchmark_optimization.py
```
