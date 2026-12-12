# mini-agent-cli

A lightweight Python coding agent CLI built from scratch.

This project explores how coding agents work without an agent framework.
The CLI currently displays a status message and help. It does not call a model
or execute tools. No API key is required.

## Getting started

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
these commands from the repository root. The project requires Python 3.12+
and selects Python 3.12 by default.

```sh
uv sync --locked
uv run mini-agent --help
uv run mini-agent
```

## Project structure

- `src/mini_agent_cli/cli.py` defines the Typer application.
- `src/mini_agent_cli/config.py` loads and validates model settings on demand.
- `src/mini_agent_cli/llm.py` defines messages, responses, provider errors and
  the `LLMProvider` protocol.
- `src/mini_agent_cli/openai_provider.py` implements synchronous text generation
  with the OpenAI Responses API.
- `tests/test_cli.py` checks startup and help output.
- `pyproject.toml` defines the command, dependencies and development tools.
- `uv.lock` records the resolved dependencies for local development and CI.

## Model configuration

Only Python code that calls `Config.from_env()` needs these environment
variables. The CLI and offline tests work without them.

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
