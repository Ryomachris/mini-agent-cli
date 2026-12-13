# mini-agent-cli

A lightweight Python coding agent CLI built from scratch.

This project explores how coding agents work without an agent framework.
Run `mini-agent` for status or `mini-agent --help` for help without an API key.
Use `mini-agent chat` for text-only conversations, `mini-agent chat --tools`
for multi-turn interactive agent sessions or `mini-agent run TASK` for a single
task with permission-checked tools.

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
uv run mini-agent chat --tools --workspace . --max-requests 5
```

By default, `mini-agent chat` is text-only and offers no workspace tools. Pass
`--tools` to enable the four workspace tools (`read`, `write`, `edit` and
`execute`) with the same [per-call approval](#run-one-agent-task) and default
[permission policy](#authorizing-a-tool-call) as `mini-agent run`. `--workspace`
(default `.`) and `--max-requests` (default `5`, counted per turn) require
`--tools`.

Enter one message per line. Each request includes the optional system message
and all completed turns in the current session. With `--tools`, completed turns
also retain their intermediate tool calls and outputs so follow-up turns do not
need to re-read files, which means file contents and command output continue to
be sent to the provider until `/clear` or exit. Incomplete or interrupted turns
are not saved to conversation history, though earlier filesystem side effects
persist. Ctrl+C during an active `--tools` turn, including at an approval
prompt, cancels the turn and returns to `You>`. Answer `n` to deny only the
current call. Ctrl+C or end of input at `You>` ends the session. History
lives in memory and is lost when you exit.

| Command | Action |
| --- | --- |
| `/help` | Show available commands |
| `/clear` | Clear conversation history, keeping the system message |
| `/exit` | End the session |

Blank lines are ignored. Lines starting with `/` after trimming whitespace are
handled locally, including unknown commands. To ask about an absolute path,
put a few words before it.

## Run one agent task

Set the [model configuration](#model-configuration) first. Each invocation
starts with fresh history and can make multiple billable model requests.

```sh
uv run mini-agent run "Summarize README.md"
uv run mini-agent run "Create notes.txt with a short project overview" --workspace .
uv run mini-agent run "Explain the test instructions" --max-requests 10
uv run mini-agent run "Read README.md and summarize it" --workspace . --max-requests 5
```

Provide a nonblank task and an existing workspace directory (default current
directory). The positive request limit defaults to five, including the first
request and failed attempts. A final batch of tool calls at the limit is
skipped. One request can contain several calls.

**Choose a trusted workspace and provider.** Ordinary files may be read
automatically. The [sensitive name checks](#authorizing-a-tool-call) cannot
identify every secret. File contents and command output may be sent to the
provider repeatedly. **Approved commands are not sandboxed** and can access
environment variables and files outside the workspace.

Review each proposed write, edit or command separately. Check the call ID,
workspace, resolved file target, full text or individual command arguments
and any defaults. Quoted values escape controls and backslashes. At
`Approve this action? [y/N]`, type `y` or `yes` and press Enter to approve
only that call. Case and surrounding spaces or tabs are ignored. Other answers,
blank input, Ctrl+C during approval, EOF and failed prompts deny the call.
Both stdin and stderr must be interactive. Redirecting either denies review
without printing the proposed arguments. Piping `yes` cannot grant approval.
Automatic reads and policy denials do not prompt.

Wait for each prompt before typing. After displaying the review, the CLI
discards queued input and reads one short line directly from the Windows
console or a POSIX terminal in canonical mode. It bypasses Python's buffered
input. Unsupported terminals, failed input checks and incomplete lines deny
approval. Do not paste multiple answers. A terminal may still deliver pasted
text after the queue has been cleared.

Only the final answer goes to stdout. Warnings, reviews, errors and the
ordered tool summary go to stderr. Redirect stdout to save just the answer.

| Exit | Meaning |
| --- | --- |
| 0 | `completed` with a final answer, even if a tool failed or was denied |
| 1 | Configuration or runtime failure, `max_requests`, `invalid_response` or `provider_error` |
| 2 | Invalid command arguments |
| 130 | Task interrupted outside approval during execution |

Check the summary for each tool status and command exit code. An executed
command can return a nonzero code. Earlier changes persist after failure or
interruption. If execution is interrupted before the agent returns a result,
the summary may be unavailable.

## Project structure

- `src/mini_agent_cli/cli.py` defines the Typer application.
- `src/mini_agent_cli/repl.py` reads input and handles local commands.
- `src/mini_agent_cli/approval.py` asks for one terminal decision per review.
- `src/mini_agent_cli/terminal_input.py` clears queued input and reads approval
  lines directly from the terminal.
- `src/mini_agent_cli/rendering.py` displays replies, reviews and summaries
  and escapes terminal controls.
- `src/mini_agent_cli/conversation.py` manages in-memory message history.
- `src/mini_agent_cli/agent.py` runs bounded single-turn tasks and multi-turn
  agent sessions with permission checks.
- `src/mini_agent_cli/config.py` loads and validates model settings on demand.
- `src/mini_agent_cli/llm.py` defines messages, steps, responses, provider
  errors and provider protocols.
- `src/mini_agent_cli/openai_provider.py` uses the OpenAI Responses API to
  return text and structured tool requests.
- `src/mini_agent_cli/tool_types.py` defines the tool schema types shared by
  the registry and the provider interface.
- `src/mini_agent_cli/tools.py` implements synchronous workspace-scoped
  `read`, `write`, `edit` and `execute` tools.
- `src/mini_agent_cli/tool_registry.py` lists tool definitions and validates
  arguments before dispatching calls to an existing `WorkspaceTools` instance.
- `src/mini_agent_cli/permissions.py` defines the default policy and review context.
- `src/mini_agent_cli/tool_executor.py` authorizes one untrusted request at a time.
- `tests/` covers the CLI, conversations, rendering, settings, provider and
  basic tools offline.
- `pyproject.toml` defines the command, dependencies and development tools.
- `uv.lock` records the resolved dependencies for local development and CI.

## Model configuration

Starting a chat or running a task loads these settings. Status, help
(including `mini-agent run --help`) and offline tests work without them.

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

- Tools are synchronous. `mini-agent run` and `mini-agent chat --tools` route
  calls through the executor.
- `read`, `write` and `edit` work with UTF-8 text files inside the configured
  workspace root and reject path traversal and symlink escapes.
- `execute` runs commands from the workspace root with `shell=False` and no
  process sandboxing. It is intended for trusted callers only: commands can
  access resources outside the workspace. Route model requests through
  `ToolExecutor` for permission checks and per-call approval.

## Tool registry

Trusted Python callers can discover the four tools and invoke them by name.
From the repository root, this example lists the definitions and reads this file.

```python
import json
from pathlib import Path

from mini_agent_cli.tool_registry import ToolRegistry
from mini_agent_cli.tools import ReadResult, WorkspaceTools

registry = ToolRegistry(WorkspaceTools(Path(".")))
print(json.dumps(registry.list_tools(), indent=2))

result = registry.invoke("read", {"path": "README.md"})
if isinstance(result, ReadResult):
    print(result.content if result.ok else result.error)
```

Each definition contains a name, a description and a JSON Schema for its
`parameters` (Draft 2020-12). Listing definitions performs no file or command
operations. Pass a Python dictionary to `invoke`, using a list for `argv`.
Omitting `overwrite` preserves existing files. The default timeout is 30 seconds.

Unknown tools and invalid arguments raise `ValueError` before execution.
Valid calls return the original tool result, including failures such as a missing
file. For `execute`, a completed process has `ok=True` even when its exit code
is nonzero. A launch failure has `ok=False` and `exit_code=None`.

**Trusted callers only.** Validation does not authorize commands or confine
subprocesses to the workspace. Never pass model output directly to the registry.
The `chat` command stays text-only unless `--tools` is passed.

## Inspecting model tool requests

Python callers choose which definitions to offer on each request. By default
the provider offers no tools, and `mini-agent chat` without `--tools` stays
text-only.

This example makes one live model request and may incur charges. It offers
only `read` and inspects any requests without opening the requested file.

```python
from pathlib import Path

from mini_agent_cli.config import Config
from mini_agent_cli.llm import Message
from mini_agent_cli.openai_provider import OpenAIProvider
from mini_agent_cli.tool_registry import ToolRegistry
from mini_agent_cli.tools import WorkspaceTools

registry = ToolRegistry(WorkspaceTools(Path(".")))
provider = OpenAIProvider(Config.from_env())
read_tools = [tool for tool in registry.list_tools() if tool["name"] == "read"]

response = provider.generate(
    [Message("user", "Read README.md and summarize it.")],
    tools=read_tools,
)
print(repr(response.text))
for call in response.tool_calls:
    print(repr(call.call_id), repr(call.name), repr(call.arguments))
```

The model can return text, one or more tool requests, or both. The provider
preserves call order and each `call_id` for future result correlation. A
call-only response has empty text. No tool runs and no result goes back to
the model.

**Treat all requests as untrusted data.** A missing or blank call ID, an
unadvertised name, or arguments that fail to decode to a JSON object cause
the entire response to fail with `LLMAPIError`. Tool-specific checks such as
required arguments remain in the registry. Never forward requests directly
to `invoke`.

The provider converts copies of the registry definitions to Responses API
[function tools](https://developers.openai.com/api/docs/guides/function-calling/).
It sets `strict: false` to keep optional fields out of `required` and removes
schema `default` annotations. Omitted arguments stay absent, preserving the
tool defaults of `overwrite=False` and a 30-second timeout.

For `execute.argv`, the provider sends a nonempty array of strings
(`minItems: 1`, `items: {"type": "string"}`). It describes the nonblank
program name requirement in words to avoid relying on Draft 2020-12
`prefixItems` support. Later arguments may be empty strings. The registry
retains the original schema and validates the first item separately.

## Authorizing a tool call

Pass one untrusted `ToolCall` to `ToolExecutor.execute()` from Python. The
provider never executes tools, and `mini-agent chat` without `--tools` stays
text-only.

| Request | Default decision |
| --- | --- |
| Ordinary workspace read | ALLOW |
| Sensitive read, unsafe file path or unknown tool | DENY |
| Valid write, edit or command | ASK |

The executor checks arguments and workspace boundaries before review. The
default policy checks both the requested and resolved file names for reads.
It blocks `.env`, `.env.*`, `id_rsa`, `id_ed25519` and `*.key` case-insensitively.
This small list cannot identify every secret or hard link. Writes and edits
to sensitive names still require review.

This offline example reads the README and declines a proposed write.

```python
from pathlib import Path

from mini_agent_cli.llm import ToolCall
from mini_agent_cli.permissions import PermissionRequest
from mini_agent_cli.tool_executor import ToolExecutor
from mini_agent_cli.tool_registry import ToolRegistry
from mini_agent_cli.tools import WorkspaceTools


def review(request: PermissionRequest) -> bool:
    # A trusted application can present request.call, workspace_root and
    # resolved_path to its reviewer here. Decline by default.
    return False


registry = ToolRegistry(WorkspaceTools(Path(".")))
executor = ToolExecutor(registry, approval_handler=review)
read = executor.execute(ToolCall("r1", "read", {"path": "README.md"}))
print(read.call_id, read.status.value)
write = executor.execute(
    ToolCall("w1", "write", {"path": "notes.txt", "content": "hello"})
)
print(write.call_id, write.status.value)
```

Use `policy=` to inject a trusted replacement with a `decide(request)` method.
The policy and reviewer receive separate copies of the call ID, name, arguments
and workspace context. Only an explicit `True` approves an ASK request. Missing,
cancelled or failing reviews deny execution. Repeating a call requires a fresh
decision. The executor rechecks file targets before dispatch, but filesystem
changes can still race with the actual operation.

The outcome preserves the call ID, name, permission decision and status.
`INVALID` and `DENIED` mean no dispatch. Inspect `error` for the reason.
`EXECUTED` and `FAILED` preserve the typed `result` when the tool returned one.
Check `ExecuteResult.exit_code` even for `EXECUTED`. A nonzero exit code still
means the process completed. Unexpected dispatch exceptions yield `FAILED`
without a result and are never retried.

**Approval does not sandbox commands.** An approved process can access files
outside the workspace, including secrets. Review the complete command and its
arguments. Direct calls to `ToolRegistry.invoke()` and `WorkspaceTools` bypass
the policy and remain for trusted callers only.

## Running a bounded agent task

Use `Agent.run()` from Python to let a model request tools and continue with
their results. This offline example uses a fake provider and a temporary
workspace. It offers only `read` and needs no model configuration.

```python
import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from mini_agent_cli.agent import Agent
from mini_agent_cli.llm import AgentStep, LLMResponse, Message, ToolCall
from mini_agent_cli.tool_executor import ToolExecutor
from mini_agent_cli.tool_registry import ToolRegistry
from mini_agent_cli.tool_types import ToolDefinition
from mini_agent_cli.tools import WorkspaceTools


class FakeProvider:
    def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition],
        steps: Sequence[AgentStep],
    ) -> LLMResponse:
        if not steps:
            call = ToolCall("r1", "read", {"path": "README.md"})
            return LLMResponse("Checking the README.", (call,))

        output = steps[-1].outputs[0]
        data = json.loads(output.output)
        if data["status"] != "executed":
            return LLMResponse("I could not read the README.")
        return LLMResponse(data["result"]["content"])


with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "README.md").write_text("Run uv run pytest.", encoding="utf-8")
    registry = ToolRegistry(WorkspaceTools(root))
    agent = Agent(
        FakeProvider(),
        tools=[t for t in registry.list_tools() if t["name"] == "read"],
        executor=ToolExecutor(registry),
        max_requests=3,
    )
    result = agent.run("How do I run tests?")
    print(result.answer)  # Run uv run pytest.
    print(result.stop_reason.value, result.request_count)  # completed 2
    print(result.outcomes[0].status.value)  # executed
```

Each run starts with fresh history. The positive request limit defaults to
five and counts the first request and failed attempts. Only nonblank text
without calls completes the task. If the last response requests tools, the
agent stops with `max_requests` before executing that batch.

Before dispatch, the agent checks the entire batch for unadvertised names,
blank IDs and IDs repeated anywhere in this run. It passes accepted calls to
`ToolExecutor.execute()` in order. Each call gets its own argument and
permission checks. The next request includes one JSON output per call,
including denials, invalid arguments and failures. Inspect command exit codes
even for `executed` results. A new ID can request the same action again.

`AgentProvider.generate()` receives the original messages, selected definitions
and all previous steps. With `store=False`, `OpenAIProvider` replays each
response's output items in order, including reasoning and intermediate text,
then appends each `function_call_output` with its original `call_id`.

Agent validation errors stop the run with `invalid_response`. Provider errors,
including responses rejected by the adapter, yield `provider_error`. Check
`result.outcomes` for earlier actions. **Side effects persist** even if a later
request fails. The loop never retries or rolls back tools.

**Real runs may send file contents and command output to the provider**
on every subsequent request. Offer only necessary tools and treat their
outputs as untrusted data. The request limit does not bound the number of
calls per batch or the size of the history. Approval does not sandbox a
process or prevent it from accessing files outside the workspace.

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
