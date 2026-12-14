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
uv run mini-agent chat --no-stream
uv run mini-agent chat --system "Explain Python concepts with short examples."
uv run mini-agent chat --tools --workspace . --max-requests 5
uv run mini-agent chat --tools --read-only
uv run mini-agent chat --tools --resume-last
uv run mini-agent sessions --workspace .
```

By default, `mini-agent chat` is text-only, offers no workspace tools, and
streams assistant text as it arrives (pass `--no-stream` to wait for the full
reply before printing). Pass `--tools` to enable `list_dir`, `glob`, `grep`,
`read`, `write`, `edit` and `execute` with the same
[per-call approval](#run-one-agent-task) and default
[permission policy](#authorizing-a-tool-call) as `mini-agent run`, plus optional
[session-scoped approvals](#authorizing-a-tool-call) (`[y/N/a]`) and runtime
mode switching (`/mode`). `--workspace` (default `.`), `--max-requests`
(default `5`, counted per turn) and `--read-only` (start with writes, edits
and commands disabled) require `--tools`.

Enter single-line messages at `You> `, or compose multi-line prompts in two
ways: end a line with `\` to continue at `...> ` (end with `\\` to send a
literal trailing `\`), or enter `"""` on its own line to start and finish a
multi-line block that preserves blank lines, indentation, code blocks,
backslashes and lines starting with `/`. Each submitted prompt is limited to
128 KiB (UTF-8). Plain chat sends all completed turns in the current session.
With `--tools`, retained turns also include intermediate tool calls and
outputs, and live request and tool progress is printed to `stderr` without
showing unapproved tool arguments. File contents and command output can be
sent to the provider repeatedly until compaction, `/clear` or exit. Incomplete
or interrupted turns are not saved to conversation history, though earlier
filesystem side effects persist. Ctrl+C during an active `--tools` turn,
including at an approval prompt, cancels the turn and returns to `You>`.
Answer `n` to deny only the current call. Ctrl+C during multi-line input
cancels only the current draft and returns to `You>`. Ctrl+C or end of input
at `You>` ends the session (and end of input during multi-line entry discards
the unclosed draft cleanly before exiting).

Completed turns are saved automatically as atomic JSONL checkpoints in your
user-local state directory outside the workspace (`%LOCALAPPDATA%\mini-agent-cli\sessions`
on Windows, `~/Library/Application Support/mini-agent-cli/sessions` on macOS,
or `${XDG_STATE_HOME:-~/.local/state}/mini-agent-cli/sessions` on Linux;
override with `MINI_AGENT_DATA_DIR`). API keys and base URLs are never written
to session files. Pass `--no-save` to disable automatic saving. Use
`mini-agent sessions` offline (no API credentials required) to list saved
sessions, and `--resume SESSION_ID` or `--resume-last` on `mini-agent chat` to
continue a checkpoint. Tool sessions and plain chat sessions are strictly
isolated, tool sessions require a matching workspace, and resumed sessions
always start with an empty in-memory approval store so previously approved
writes, edits or commands require fresh interactive approval.

Normal user messages (excluding blank lines, slash commands and tool approval
answers) are also recorded in local input history at
`<state_dir>/input_history.jsonl` (using the same user-local state directory
and `MINI_AGENT_DATA_DIR` override, written with `0o600` permissions on POSIX
and bounded to 500 entries / 256 KiB). Pass `--no-save` to keep input history
in memory only for the current session without writing to disk. On interactive
POSIX terminals, single-line history is loaded into `readline` for Up/Down
arrow recall without modifying `~/.python_history`; native Windows consoles
retain per-session Up/Down recall, and `/history` shows recent entries on all
platforms.

| Command | Action |
| --- | --- |
| `/help` | Show available commands and input tips |
| `/status` | Show session ID, persistence state, turns, reported tokens and (`--tools`) context budget usage |
| `/save` | Save the current session immediately and display its ID and path |
| `/sessions` | List recent saved sessions for the active mode (and workspace with `--tools`) |
| `/history` | Show recent user input history |
| `/mode` | Show or switch tool mode (`edit` or `read-only`, `--tools` only) |
| `/permissions` | Show or clear active in-memory session approvals (`--tools` only) |
| `/changes` | Show in-memory workspace file changes and diffs (`--tools` only; optional `path` filter) |
| `/undo` | Undo workspace file changes from the last agent turn (`--tools` only, `edit` mode) |
| `/compact` | Compact older completed turns locally without a model request (`--tools` only) |
| `/clear` | Clear conversation history (keeping the system message), clear in-memory session approvals and undo checkpoints, and detach to a new session ID |
| `/exit` | End the session |

Blank lines are ignored. Single-line input starting with `/` after trimming
whitespace is handled locally, including unknown commands. To send text
starting with `/` (such as an absolute file path), wrap it in a `"""`
multi-line block or put a few words before it.

### File changes and undo (`--tools`)

In `chat --tools`, approved `write` and `edit` calls record pre-change workspace
file snapshots strictly in memory per turn. Use `/changes` (or `/changes PATH`
for one relative path) to review diffs accumulated during the active session,
and `/undo` to restore modified files and delete newly created files from the
most recent turn without altering conversation history.

- **In-memory only and `--resume`:** Undo checkpoints are never written to disk;
  `/clear` discards them, and resumed sessions (`--resume` or `--resume-last`)
  always start with zero undo checkpoints.
- **Incomplete or interrupted turns:** File writes and edits applied before a
  turn stops early or is interrupted with Ctrl+C still create an in-memory
  checkpoint so `/undo` can roll back that incomplete turn.
- **Conflict detection:** Before applying `/undo`, each target file is checked
  against its expected post-turn state; if the file was modified externally (or
  a symlink/non-regular file is encountered), `/undo` refuses to overwrite it
  and reports the conflicted paths.
- **Read-only mode:** `/changes` stays available in `read-only` mode, while
  `/undo` is blocked until you switch back with `/mode edit`.
- **Command side effects:** Approved `execute` commands are not included in
  file diffs and cannot be automatically undone; `/changes` and `/undo` warn
  when commands ran during those turns.

## Agent budgets and usage

```sh
uv run mini-agent chat --tools --max-requests 8 --max-tool-calls 12 --max-context-bytes 262144
uv run mini-agent run "Explain the CLI" --max-tool-calls 6
```

Limits apply independently to each `run` task and each `chat --tools` turn.
Plain chat does not accept these options.

| Option | Default | Behavior |
| --- | ---: | --- |
| `--max-requests` | 5 | Counts attempted model calls. A tool batch on the last request is skipped. |
| `--max-tool-calls` | 20 | Counts all submitted calls, including denied and failed calls. An over-budget batch is skipped in full. |
| `--max-context-bytes` | 262144 | Checks local UTF-8 JSON size before each model request. |

The local size includes messages, tool definitions, tool calls and outputs,
and provider replay data. The provider's wire format and model token limits
can differ. When history no longer fits, the agent keeps system instructions,
the current turn and the most recent complete turns that fit. It may add
short excerpts from older messages as an assistant summary. This local
operation makes no model request. Older decisions and tool details may be
lost. Re-read files when necessary. A successful turn commits the shortened
history. An unsuccessful turn leaves the previous history intact.

If the current turn and required instructions and tools alone exceed the
budget, the agent stops before sending another request. Earlier tool effects
persist. Narrow the task or increase the budget. Request summaries on stderr
show input and output tokens summed over responses that reported valid
counts. Missing counts are excluded, so the figures may be partial.

## Workspace instructions and search

Both `run` and `chat --tools` start with coding instructions and automatically
include the workspace root's `AGENTS.md` in the system message sent to the
provider. Review this file before using a workspace. Nested files are not
loaded automatically. Missing guidance is optional. Unreadable files, links,
non-regular files, invalid UTF-8 and files over 32 KiB produce a diagnostic
and the session continues without that guidance. Explicit `chat --system`
instructions take priority over project guidance. Neither can grant approval.
`/clear` keeps the startup instructions. Restart to reload them.

The model can explore the workspace without command approval. For example,
try `uv run mini-agent run "Find the Python files defining ToolRegistry"`.
The equivalent Python tool calls work offline.

```python
from mini_agent_cli.tools import WorkspaceTools

tools = WorkspaceTools(".")
print(tools.list_dir(".").entries)
print(tools.glob("src/**/*.py").entries)
print(tools.grep("class ToolRegistry", "**/*.py").matches)
```

- `list_dir` lists immediate children. Directories end in `/`.
- `glob` returns files. Patterns are workspace-relative and case-sensitive.
  Use `*`, `?` and character classes within names, and `**` for zero or more
  path components. Patterns allow up to 1,024 characters and 64 components.
- `grep` searches for a case-sensitive, single-line literal up to 1,024
  characters. The optional pattern defaults to `**/*`. Each matching line
  yields a relative path, one-based line number and up to 300 characters.
  It skips linked files, files over 256 KiB, invalid UTF-8 and NUL-containing
  files. Each search reads at most 8 MiB.

Discovery skips symlinks, junctions, sensitive names, `.git`, `.venv`,
`node_modules`, `__pycache__`, `.pytest_cache`, `.ruff_cache`, `.mypy_cache`
and `.uv-cache`. It does not interpret `.gitignore`. Results are sorted and
limited to 100 entries or matches. Each scan visits up to 10,000 directory
entries. Check `truncated` for result, scan or total read limits, and narrow
the pattern if necessary. Search results can be sent to the provider.

## Run one agent task

Set the [model configuration](#model-configuration) first. Each invocation
starts with fresh history and can make multiple billable model requests.

```sh
uv run mini-agent run "Summarize README.md"
uv run mini-agent run "Inspect the repository" --read-only
uv run mini-agent run "Create notes.txt with a short project overview" --workspace .
uv run mini-agent run "Explain the test instructions" --max-requests 10
uv run mini-agent run "Read README.md and summarize it" --workspace . --max-requests 5
```

Provide a nonblank task and an existing workspace directory (default current
directory). Pass `--read-only` to offer only read and search tools (`read`,
`list_dir`, `glob`, `grep`) and deny `write`, `edit` and `execute` in policy.
The positive request limit defaults to five, including the first
request and failed attempts. A final batch of tool calls at the limit is
skipped. One request can contain several calls.

**Choose a trusted workspace and provider.** Ordinary files may be read
automatically. The [sensitive name checks](#authorizing-a-tool-call) cannot
identify every secret. File contents and command output may be sent to the
provider repeatedly. **Approved commands are not sandboxed** and can access
environment variables and files outside the workspace.

Write and edit reviews include a unified diff when available. The preview
accepts up to 32 KiB and 400 lines per side and stops at 80 diff records
or 6,000 characters before terminal escaping. A missing or truncated preview
does not change authorization. The file can change after preview.

Review each proposed write, edit or command separately. Check the call ID,
workspace, resolved file target, full text or individual command arguments
and any defaults. Quoted values escape controls and backslashes. In `run`,
at `Approve this action? [y/N]`, type `y` or `yes` and press Enter to approve
only that call. In `chat --tools`, eligible calls show the exact session
scope and prompt `Approve this action? [y/N/a]`: answer `y` / `yes` for one
call, or `a` / `always` to also remember that exact scope in memory for the
rest of the session (`write` or `edit` on non-sensitive workspace files, or
`execute` with the exact same `argv` list; sensitive targets always prompt
with `[y/N]` only). Case and surrounding spaces or tabs are ignored. Other answers,
blank input, Ctrl+C during approval, EOF and failed prompts deny the call.
Both stdin and stderr must be interactive. Redirecting either denies review
without printing the proposed arguments. Piping `yes` or `a` cannot grant approval.
Automatic reads and policy denials do not prompt.

Wait for each prompt before typing. After displaying the review, the CLI
discards queued input and reads one short line directly from the Windows
console or a POSIX terminal in canonical mode. It bypasses Python's buffered
input. Unsupported terminals, failed input checks and incomplete lines deny
approval. Do not paste multiple answers. A terminal may still deliver pasted
text after the queue has been cleared.

Only the final answer goes to stdout (buffered until the final response is
validated so intermediate text and failed requests never pollute redirected
output). Warnings, live request and tool progress, reviews, errors and the
ordered tool summary go to stderr. Progress lines omit unapproved tool arguments
and tool output payloads. Redirect stdout to save just the answer.

| Exit | Meaning |
| --- | --- |
| 0 | `completed` with a final answer, even if a tool failed or was denied |
| 1 | Configuration or runtime failure, `max_requests`, `max_tool_calls`, `context_limit`, `invalid_response` or `provider_error` |
| 2 | Invalid command arguments |
| 130 | Task interrupted outside approval during execution |

Check the summary for each tool status and command exit code. An executed
command can return a nonzero code. Earlier changes persist after failure or
interruption. If execution is interrupted before the agent returns a result,
the summary may be unavailable.

## Project structure

- `src/mini_agent_cli/cli.py` defines the Typer application.
- `src/mini_agent_cli/repl.py` reads input and handles local commands.
- `src/mini_agent_cli/repl_input.py` handles multi-line prompt reading,
  persistent input history and optional POSIX `readline` integration.
- `src/mini_agent_cli/approval.py` asks for one terminal decision per review.
- `src/mini_agent_cli/diff.py` previews proposed writes and edits.
- `src/mini_agent_cli/instructions.py` builds the CLI coding prompt.
- `src/mini_agent_cli/search.py` implements directory, file and text searches.
- `src/mini_agent_cli/file_reads.py` checks and bounds reads for these features.
- `src/mini_agent_cli/terminal_input.py` clears queued input and reads approval
  lines directly from the terminal.
- `src/mini_agent_cli/rendering.py` displays replies, reviews and summaries
  and escapes terminal controls.
- `src/mini_agent_cli/conversation.py` manages in-memory message history.
- `src/mini_agent_cli/checkpoints.py` tracks in-memory workspace file snapshots
  and diffs for `/changes` and `/undo`.
- `src/mini_agent_cli/sessions.py` persists and validates local session checkpoints.
- `src/mini_agent_cli/context.py` measures and compacts tool-session history.
- `src/mini_agent_cli/read_page.py` paginates UTF-8 text.
- `src/mini_agent_cli/command_capture.py` bounds command output.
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

### Reading large files and command output

`read` returns up to 200 lines by default and at most 32 KiB of UTF-8 per
page. Set `limit` from 1 to 1,000. The zero-based `offset` counts lines and
`column` counts Unicode characters within the first line. Both default to 0.
Use both continuation values to resume inside a long line.

```python
page = tools.read("README.md")
while page.ok:
    print(page.content, end="")
    if page.next_offset is None or page.next_column is None:
        break
    page = tools.read("README.md", offset=page.next_offset, column=page.next_column)
```

`execute` retains up to 32 KiB each of stdout and stderr. Check
`stdout_truncated` and `stderr_truncated` before interpreting results.
Timeouts retain available output and stop the direct child. Descendants can
continue running.

### Limitations

- Tools are synchronous. `mini-agent run` and `mini-agent chat --tools` route
  calls through the executor.
- `read`, `write` and `edit` work with UTF-8 text files inside the configured
  workspace root and reject path traversal and symlink escapes.
- `execute` runs commands from the workspace root with `shell=False` and no
  process sandboxing. It is intended for trusted callers only: commands can
  access resources outside the workspace. Route model requests through
  `ToolExecutor` for permission checks and per-call approval.

## Tool registry

Trusted Python callers can discover the workspace tools and invoke them by name.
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
| Workspace discovery and text search | ALLOW |
| Sensitive read, unsafe file path or unknown tool | DENY |
| Mutating tool (`write`, `edit`, `execute`) in `read-only` mode | DENY |
| Matching session-approved rule in `chat --tools` (`edit` mode) | ALLOW |
| Valid write, edit or command without matching session rule | ASK |

The executor checks arguments and workspace boundaries before review. The
default policy checks both the requested and resolved file names for reads.
It blocks `.env`, `.env.*`, `id_rsa`, `id_ed25519` and `*.key` case-insensitively.
This small list cannot identify every secret or hard link. Writes and edits
to sensitive names still require per-call review (`[y/N]` only) and are never
eligible for session-scoped approval.

In `chat --tools`, session-scoped approvals are stored strictly in memory
(`SessionApprovalStore` cannot be serialized and is never written to
`sessions/*.jsonl` or `input_history.jsonl`). Answering `a` / `always` grants
session scope only for `write` on non-sensitive workspace files, `edit` on
non-sensitive workspace files, or `execute` with an **exact `argv` match**
(no wildcards or prefix matching). Session approvals are cleared automatically
by `/permissions clear`, `/mode read-only`, `/clear`, or exiting, and `--resume`
always starts with an empty approval store. Switching `/mode read-only` in
`chat --tools` also hides mutating tools from the model on subsequent turns.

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
outputs as untrusted data. Set `max_tool_calls` and `max_context_bytes` on
`Agent` or `AgentSession` to adjust the [budgets](#agent-budgets-and-usage),
and pass `on_event` to observe live request and tool lifecycle events
(`RequestStartedEvent`, `RequestFinishedEvent`, `ToolStartedEvent`,
`ToolFinishedEvent`), or `on_text_delta` to stream assistant text deltas from
providers that support streaming (such as `OpenAIProvider`). Observer exceptions
are isolated so progress reporting cannot abort an active turn. Approval does
not sandbox a process or prevent it from accessing files outside the workspace.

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
