"""Terminal presentation for chat, interactive agent sessions and single tasks."""

import json
from collections.abc import Sequence
from pathlib import Path
from unicodedata import category

from rich.console import Console
from rich.text import Text

from .agent import AgentResult, AgentStopReason
from .permissions import PermissionRequest
from .tool_executor import ToolExecutionOutcome
from .tools import ExecuteResult

console = Console()
errors = Console(stderr=True)


def sanitize_terminal_text(text: str) -> str:
    """Keep line breaks and tabs, escape other C0, DEL and C1 controls."""
    return "".join(
        f"\\x{ord(char):02x}"
        if (char < " " and char not in "\n\t") or "\x7f" <= char <= "\x9f"
        else char
        for char in text.replace("\r\n", "\n")
    )


def show_reply(text: str) -> None:
    console.print("[bold]Assistant>[/bold]")
    console.print(Text(sanitize_terminal_text(text)), soft_wrap=True)


def show_error(message: str) -> None:
    errors.print(Text("Error: " + sanitize_terminal_text(message), style="red"))


def show_help() -> None:
    console.print(
        "Available commands:\n"
        "  /help    Show available commands\n"
        "  /clear   Clear conversation history\n"
        "  /exit    Exit chat"
    )


def show_welcome() -> None:
    console.print("[bold]mini-agent chat[/bold]\nType /help for available commands.")


def show_cleared() -> None:
    console.print("Conversation history cleared.")


def show_goodbye() -> None:
    console.print("Goodbye!")


def _review_value(value: object) -> str:
    """Quote strings and preserve argument boundaries and invisible characters."""
    encoded = json.dumps(value, ensure_ascii=False)
    return "".join(
        ascii(char)[1:-1] if not char.isprintable() else char for char in encoded
    )


def show_agent_chat_start(workspace_root: Path) -> None:
    errors.print(
        Text(
            f"mini-agent chat --tools\n"
            f"Workspace: {_review_value(str(workspace_root))}\n"
            "Ordinary workspace files may be read automatically.\n"
            "File contents and command output stay in session history until /clear.\n"
            "Writes, edits and commands require approval.\n"
            "Approved commands are NOT sandboxed."
        ),
        soft_wrap=True,
    )


def show_run_start(workspace_root: Path) -> None:
    errors.print(
        Text(
            f"mini-agent run\nWorkspace: {_review_value(str(workspace_root))}\n"
            "Ordinary workspace files may be read automatically.\n"
            "File contents and command output may be sent to the model provider.\n"
            "Writes, edits and commands require approval.\n"
            "Approved commands are NOT sandboxed."
        ),
        soft_wrap=True,
    )


def show_approval_request(request: PermissionRequest) -> None:
    call = request.call
    lines = [
        "Approval required",
        f"  Tool: {_review_value(call.name)}",
        f"  Call ID: {_review_value(call.call_id)}",
        f"  Workspace: {_review_value(str(request.workspace_root))}",
    ]
    if request.resolved_path is not None:
        lines.append(f"  Target: {_review_value(str(request.resolved_path))}")
    lines.append("  Arguments:")
    for key, value in call.arguments.items():
        if key == "argv" and isinstance(value, list):
            for index, arg in enumerate(value):
                lines.append(f"    argv[{index}]: {_review_value(arg)}")
        else:
            lines.append(f"    {key}: {_review_value(value)}")
    if call.name == "write" and "overwrite" not in call.arguments:
        lines.append("    overwrite: false (default)")
    if call.name == "execute":
        if "timeout" not in call.arguments:
            lines.append("    timeout: 30 (default, seconds)")
        lines.append("  Warning: This command is not sandboxed.")
    errors.print(Text("\n".join(lines)), soft_wrap=True)


def show_approval_prompt() -> None:
    errors.print(Text("Approve this action? [y/N] "), end="", soft_wrap=True)


def _sanitize_answer_text(text: str) -> str:
    return "".join(
        ascii(char)[1:-1] if category(char) in {"Cf", "Cs"} else char
        for char in sanitize_terminal_text(text)
    )


def show_agent_reply(text: str) -> None:
    console.print("[bold]Assistant>[/bold]")
    console.print(Text(_sanitize_answer_text(text)), soft_wrap=True)


def show_run_answer(answer: str) -> None:
    console.print(Text(_sanitize_answer_text(answer)), soft_wrap=True)


def _format_outcome_lines(
    outcomes: Sequence[ToolExecutionOutcome], *, indent: str = "    "
) -> list[str]:
    lines: list[str] = []
    for index, outcome in enumerate(outcomes, start=1):
        line = f"{indent}{index}. {outcome.name}  {outcome.status.value}"
        command = outcome.result
        if isinstance(command, ExecuteResult) and command.exit_code is not None:
            line += f" (exit {command.exit_code})"
        lines.append(line)
    return lines


def show_turn_outcomes(outcomes: Sequence[ToolExecutionOutcome]) -> None:
    if not outcomes:
        return
    lines = [f"Tools ({len(outcomes)}):", *_format_outcome_lines(outcomes, indent="  ")]
    errors.print(Text(sanitize_terminal_text("\n".join(lines))), soft_wrap=True)


def show_incomplete_turn(result: AgentResult) -> None:
    lines = [
        "Turn summary",
        f"  Requests: {result.request_count}",
        f"  Tools: {len(result.outcomes)}",
        *_format_outcome_lines(result.outcomes),
        f"  Stop: {result.stop_reason.value}",
    ]
    errors.print(Text(sanitize_terminal_text("\n".join(lines))), soft_wrap=True)
    show_error(result.error or "Maximum model request limit reached.")
    errors.print(
        Text(
            "Turn not saved to conversation history. "
            "Earlier filesystem changes may persist."
        ),
        soft_wrap=True,
    )


def show_turn_aborted(message: str, outcomes: Sequence[ToolExecutionOutcome]) -> None:
    show_turn_outcomes(outcomes)
    show_error(message)
    errors.print(
        Text(
            "Turn not saved to conversation history. "
            "Earlier filesystem changes may persist."
        ),
        soft_wrap=True,
    )


def show_run_summary(result: AgentResult) -> None:
    lines = [
        "Summary",
        f"  Requests: {result.request_count}",
        f"  Tools: {len(result.outcomes)}",
        *_format_outcome_lines(result.outcomes),
        f"  Stop: {result.stop_reason.value}",
    ]
    errors.print(Text(sanitize_terminal_text("\n".join(lines))), soft_wrap=True)
    if result.stop_reason is not AgentStopReason.COMPLETED:
        show_error(result.error or "Maximum model request limit reached.")
        errors.print("Earlier filesystem changes may persist.")
