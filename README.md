# openCotpus

Agent for Chinese IM.

## Quick Start

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager

### Install

```bash
# Clone the repo
git clone https://github.com/YeJiangnan/openCotpus.git
cd openCotpus

# Create venv and install all dependencies
uv sync

# Install dev dependencies
uv sync --extra dev

# Copy env config and fill in your API keys
cp .env.example .env
```

### Configure

Edit `.env` to set your LLM provider:

```dotenv
LLM_PROVIDER=anthropic          # or openai
ANTHROPIC_API_KEY=sk-ant-xxx
# OPENAI_API_KEY=sk-xxx
```

To use MCP tools, create a `mcp.config` in the project root (see `mcp.config.example`).

### Run

```bash
# Start the CLI chatbot
uv run opencotpus
```

### Test

```bash
# Run all tests
uv run pytest

# Run with verbose output
uv run pytest -v

# Run a specific test file
uv run pytest tests/agent/tools/test_mcp.py -v

# Run tests with coverage
uv run pytest --cov=agent --cov=gateway
```

### Build

```bash
# Build the package
uv build

# The wheel and sdist will be in dist/
```

## Project Structure

```
openCotpus/
├── gateway/                # Conversation interfaces
│   └── cli/                # CLI entry point
│       └── app.py
├── agent/                  # Core agent logic
│   ├── agent.py            # ReAct main loop
│   ├── model/              # LLM abstraction + vendor adapters
│   ├── tools/              # Shell, File, MCP, SubAgent tools
│   ├── memory/             # Conversation history storage
│   ├── observability/      # Tracing (Span/Trace) + exporters
│   ├── skills/             # Industry-standard skills integration
│   └── common/             # Config, logger, exceptions
├── tests/                  # Pytest unit tests (mirrors source paths)
├── pyproject.toml
├── .env.example
└── mcp.config.example
```

## CLI Commands

| Command    | Description                 |
|------------|-----------------------------|
| `/help`    | Show available commands     |
| `/clear`   | Clear conversation history  |
| `/history` | Show recent messages        |
| `/exit`    | Exit the session            |

## Observability

All model calls, tool executions, and memory lookups are traced as Spans. Traces are persisted to:

- **SQLite** — `.opencotpus/traces.db` (default)
- **JSONL** — `.opencotpus/traces.jsonl`
- **Console** — colored real-time output (dev mode)

Query traces:

```bash
uv run opencotpus trace show <trace_id>
uv run opencotpus trace list --kind MODEL --limit 10
```

## License

MIT
