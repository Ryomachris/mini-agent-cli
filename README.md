# mini-agent-cli

A lightweight Python coding agent CLI built from scratch.

This project explores how coding agents work without an agent framework.
Run `mini-agent` for status or `mini-agent --help` for help without an API key.
Use `mini-agent chat` for interactive text conversations. The CLI does not
execute tools.

## Getting started

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
these commands from the repository root. The project requires Python 3.12+
and selects Python 3.12 by default.

```sh
uv sync --locked
uv run mini-agent --help
uv run mini-agent
```

## Interactive chat

Set the [model configuration](#model-configuration) before starting a chat.
Sending a message makes a live request and may incur charges.

```sh
uv run mini-agent chat
uv run mini-agent chat --system "Explain Python concepts with short examples."
```

Enter one message per line. Each request includes the optional system message
and all successful turns in the current session. Failed turns are discarded.
History lives in memory and is lost when you exit.

| Command | Action |
| --- | --- |
| `/help` | Show available commands |
| `/clear` | Clear conversation history, keeping the system message |
| `/exit` | End the session |

Blank lines are ignored. Lines starting with `/` after trimming whitespace are
handled locally, including unknown commands. To ask about an absolute path,
put a few words before it. Ctrl+C or end of input also ends the session.

## Project structure

- `src/mini_agent_cli/cli.py` defines the Typer application.
- `src/mini_agent_cli/repl.py` reads input and handles local commands.
- `src/mini_agent_cli/rendering.py` displays replies as plain text and escapes
  terminal controls.
- `src/mini_agent_cli/conversation.py` manages in-memory message history.
- `src/mini_agent_cli/config.py` loads and validates model settings on demand.
- `src/mini_agent_cli/llm.py` defines messages, responses, provider errors and
  the `LLMProvider` protocol.
- `src/mini_agent_cli/openai_provider.py` implements synchronous text generation
  with the OpenAI Responses API.
- `src/mini_agent_cli/tools.py` implements synchronous workspace-scoped
  `read`, `write`, `edit` and `execute` tools.
- `tests/` covers the CLI, conversations, rendering, settings, provider and
  basic tools offline.
- `pyproject.toml` defines the command, dependencies and development tools.
- `uv.lock` records the resolved dependencies for local development and CI.

## Model configuration

Only starting a chat loads these settings in the CLI. Status, help (including
`mini-agent chat --help`) and offline tests work without them.

| Variable | Required | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | Yes | API key for the chosen endpoint |
| `OPENAI_MODEL` | Yes | Name of a model available to your account |
| `OPENAI_BASE_URL` | No | API root, defaults to `https://api.openai.com/v1` |

Set these in the process environment. The project does not load `.env` files.
Keep keys out of source control and logs. A custom endpoint receives your key
and messages, so use a trusted service that supports `POST /responses`.
Include any required path such as `/v1`. Use HTTPS except for local development
on `localhost`, `127.0.0.1` or `[::1]`. Omit the variable to use the default.

This Python example makes a live request and may incur charges.

```python
from mini_agent_cli.config import Config
from mini_agent_cli.llm import LLMProvider, Message
from mini_agent_cli.openai_provider import OpenAIProvider


def ask(provider: LLMProvider, prompt: str) -> str:
    return provider.generate([Message(role="user", content=prompt)]).text


provider = OpenAIProvider(Config.from_env())
print(ask(provider, "Explain Python generators in one sentence."))
```

## Basic tools

`WorkspaceTools` provides synchronous file and command operations directly from
Python without an API key or CLI integration.

```python
import sys
from pathlib import Path

from mini_agent_cli.tools import WorkspaceTools

tools = WorkspaceTools(Path("."))
tools.write("hello.txt", "hello world\n")
print(tools.read("hello.txt").content)
tools.edit("hello.txt", "world", "agent")
result = tools.execute([sys.executable, "-c", "print('ok')"], timeout=5)
print(result.exit_code, result.stdout.strip())
```

Limitations:

- Tools are synchronous and callable from Python only; the CLI and model
  provider do not invoke them yet.
- `read`, `write` and `edit` work with UTF-8 text files inside the configured
  workspace root and reject path traversal and symlink escapes.
- `execute` runs commands from the workspace root with `shell=False` and no
  process sandboxing. It is intended for trusted callers only: commands can
  access resources outside the workspace, and model-generated commands must not
  be executed.

## Development

Run the same checks as CI after syncing dependencies.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest
uv run --locked mini-agent --help
```

Use `uv run ruff format .` to format code and `uv build` to create a source
distribution and wheel in `dist/`.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and
[AGENTS.md](AGENTS.md) for coding agent instructions.

## License

[MIT](LICENSE)
