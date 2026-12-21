# Usage Guide

## Starting the MCP Server

ContextForge runs over STDIO transport:

```bash
python -m contextforge
```

Or via the installed console script:

```bash
contextforge
# or
contextforge-mcp-server
```

All logs are written to `stderr`; `stdout` carries MCP protocol messages exclusively.

## Connecting an MCP Client (Claude Desktop / Compatible Hosts)

Add ContextForge to your MCP client configuration (for example `claude_desktop_config.json`), pointing `command` to your virtual environment's Python executable:

### Windows

```json
{
  "mcpServers": {
    "contextforge": {
      "command": "D:\\contextForge-MCP\\.venv\\Scripts\\python.exe",
      "args": ["-m", "contextforge"],
      "env": {
        "CONTEXTFORGE_LOG_LEVEL": "INFO",
        "CONTEXTFORGE_HF_OFFLINE": "false"
      }
    }
  }
}
```

### Linux / macOS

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

## Recommended Tool Workflow

1. **`get_server_info`**: Inspect active thresholds, weights, tokenizer backends, and input safety limits (does not load the embedding model).
2. **`count_tokens`**: Measure exact token usage for a target model (`gpt-4o-mini`, `hf:bert-base-uncased`, `sentence-transformers/all-MiniLM-L6-v2`).
3. **`analyze_context`**: Run a full read-only audit of tokens, protected instructions, duplicates, conflicts, relevance scores, and priority tiers.
4. **`optimize_context`**: Supply `items`, `budget_tokens`, and an optional `task` to select the highest-value subset within budget while keeping protected instructions, dependencies, and both sides of conflicts.
5. **`evaluate_retention`**: Compare the original items against the retained items to audit semantic and instruction retention and inspect any lost items.

## Running Python Examples

```bash
python examples/basic_usage.py
python examples/token_counting.py
python examples/context_optimization.py
```
