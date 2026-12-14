"""Terminal presentation for chat, interactive agent sessions and single tasks."""

import json
from collections.abc import Sequence
from pathlib import Path
from unicodedata import category

from rich.console import Console
from rich.text import Text

from .agent import (
    AgentEvent,
    AgentResult,
    AgentStopReason,
    RequestFinishedEvent,
    RequestStartedEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
)
from .checkpoints import ChangesSummary, UndoResult
from .diff import preview_diff
from .llm import TokenUsage
from .permissions import ExecutionMode, PermissionRequest, SessionApprovalRule
from .sessions import SessionStatus, SessionSummary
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
    errors.print(
        Text("Error: " + sanitize_terminal_text(message), style="red"),
        soft_wrap=True,
    )


def show_warning(message: str) -> None:
    errors.print(
        Text("Warning: " + sanitize_terminal_text(message), style="yellow"),
        soft_wrap=True,
    )


def show_help(*, tools: bool = False) -> None:
    lines = [
        "Available commands:",
        "  /help         Show available commands",
        "  /status       Show current session status",
        "  /save         Save the current session now",
        "  /sessions     List saved sessions",
        "  /history      Show recent input history",
    ]
    if tools:
        lines.extend(
            [
                "  /mode         Show or switch tool mode (edit or read-only)",
                "  /permissions  Show or clear in-memory session approvals",
                "  /changes      Show workspace file changes made in this session",
                "  /undo         Undo workspace file changes from the last agent turn",
                "  /compact      Compact older completed turns locally",
            ]
        )
    lines.extend(
        [
            "  /clear        Clear conversation history and start a new session",
            "  /exit         Exit chat",
            "",
            "Input tips:",
            "  End a line with \\ to continue on the next line "
            "(use \\\\ for a literal trailing \\).",
            '  Enter """ on its own line to start and finish a multi-line block.',
        ]
    )
    console.print(Text("\n".join(lines)), soft_wrap=True)


def show_welcome() -> None:
    console.print("[bold]mini-agent chat[/bold]\nType /help for available commands.")


def show_cleared(*, cleared_approvals: int = 0, cleared_checkpoints: int = 0) -> None:
    lines = ["Conversation history cleared."]
    if cleared_approvals > 0:
        noun = "approval" if cleared_approvals == 1 else "approvals"
        lines.append(f"Cleared {cleared_approvals} in-memory session {noun}.")
    if cleared_checkpoints > 0:
        noun = "checkpoint" if cleared_checkpoints == 1 else "checkpoints"
        lines.append(f"Cleared {cleared_checkpoints} in-memory undo {noun}.")
    if len(lines) == 1:
        console.print(lines[0])
        return
    console.print(Text("\n".join(lines)), soft_wrap=True)


def show_goodbye() -> None:
    console.print("Goodbye!")


def _review_value(value: object) -> str:
    """Quote strings and preserve argument boundaries and invisible characters."""
    encoded = json.dumps(value, ensure_ascii=False)
    return "".join(
        ascii(char)[1:-1] if not char.isprintable() else char for char in encoded
    )


def show_agent_chat_start(
    workspace_root: Path,
    *,
    session_id: str | None = None,
    resumed_turns: int | None = None,
    auto_save: bool = True,
    read_only: bool = False,
) -> None:
    lines = [
        "mini-agent chat --tools",
        f"Workspace: {_review_value(str(workspace_root))}",
    ]
    if session_id is not None:
        if resumed_turns is not None:
            turn_label = "1 turn" if resumed_turns == 1 else f"{resumed_turns} turns"
            lines.append(
                f"Session: {_review_value(session_id)} (resumed, {turn_label})"
            )
        else:
            lines.append(f"Session: {_review_value(session_id)}")
        if auto_save:
            lines.append("Completed turns are saved locally outside the workspace.")
        else:
            lines.append("Automatic session saving is disabled (--no-save).")
    lines.extend(
        [
            "Ordinary workspace files may be read automatically.",
            "Root AGENTS.md and search results may be sent to the model provider.",
            "File contents and command output stay in session history until /clear.",
        ]
    )
    if read_only:
        lines.append("Mode: read-only (writes, edits and commands are disabled).")
    else:
        lines.extend(
            [
                "Writes, edits and commands require approval.",
                "Approved commands are NOT sandboxed.",
            ]
        )
    errors.print(Text("\n".join(lines)), soft_wrap=True)


def _format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KiB"
    return f"{size / (1024 * 1024):.1f} MiB"


def _format_timestamp(timestamp: str) -> str:
    cleaned = _sanitize_answer_text(timestamp)
    if len(cleaned) >= 19 and cleaned[10] == "T":
        return cleaned[:10] + " " + cleaned[11:19] + "Z"
    return cleaned


def show_session_resumed(summary: SessionSummary, *, auto_save: bool) -> None:
    turn_label = "1 turn" if summary.turn_count == 1 else f"{summary.turn_count} turns"
    lines = [
        f"Resumed session {_review_value(summary.session_id)} ({turn_label}).",
    ]
    if not auto_save:
        lines.append(
            "Automatic session saving is disabled (--no-save); "
            "original checkpoint will not be modified."
        )
    errors.print(Text("\n".join(lines)), soft_wrap=True)


def show_model_change_notice(previous_model: str, current_model: str) -> None:
    errors.print(
        Text(
            f"Note: Session was last saved with model {_review_value(previous_model)}; "
            f"continuing with {_review_value(current_model)}."
        ),
        soft_wrap=True,
    )


def show_session_saved(session_id: str, path: Path) -> None:
    console.print(
        Text(
            f"Saved session {_review_value(session_id)} to {_review_value(str(path))}."
        ),
        soft_wrap=True,
    )


def show_session_status(status: SessionStatus) -> None:
    mode_label = "chat --tools" if status.mode == "tools" else "chat"
    save_state = "saved" if status.saved else "unsaved"
    auto_label = "on" if status.auto_save else "off"
    lines = [
        "Session status",
        f"  Session ID: {_review_value(status.session_id)}",
        f"  Mode: {mode_label}",
        f"  Persistence: {save_state} (auto-save {auto_label})",
    ]
    if status.execution_mode is not None:
        lines.append(f"  Tool mode: {_sanitize_answer_text(status.execution_mode)}")
    if status.session_approval_count is not None:
        lines.append(
            "  Session approvals: "
            f"{status.session_approval_count} active (in-memory only)"
        )
    if status.checkpoint_turns is not None:
        lines.append(f"  Undo checkpoints: {status.checkpoint_turns} (in-memory only)")
    if status.path is not None:
        lines.append(f"  File: {_review_value(str(status.path))}")
    if status.model is not None:
        lines.append(f"  Model: {_review_value(status.model)}")
    if status.workspace_root is not None:
        lines.append(f"  Workspace: {_review_value(str(status.workspace_root))}")
    lines.append(f"  History: {status.turn_count} turns ({status.history_items} items)")
    if status.context_bytes is not None and status.max_context_bytes is not None:
        percent = (status.context_bytes / status.max_context_bytes) * 100
        lines.append(
            "  Context: "
            f"{_format_bytes(status.context_bytes)} / "
            f"{_format_bytes(status.max_context_bytes)} ({percent:.1f}%)"
        )
    if status.max_requests is not None and status.max_tool_calls is not None:
        lines.append(
            f"  Per-turn limits: {status.max_requests} requests, "
            f"{status.max_tool_calls} tool calls"
        )
    if status.usage is not None:
        lines.append(
            f"  Reported tokens: {status.usage.input_tokens} input, "
            f"{status.usage.output_tokens} output, "
            f"{status.usage.total_tokens} total"
        )
    console.print(Text("\n".join(lines)), soft_wrap=True)


def show_sessions_list(
    sessions: Sequence[SessionSummary],
    *,
    current_session_id: str | None = None,
    show_workspace: bool = False,
) -> None:
    if not sessions:
        console.print("No saved sessions found.")
        return
    lines = [f"Saved sessions ({len(sessions)}):"]
    for item in sessions:
        marker = "*" if item.session_id == current_session_id else " "
        turn_label = "1 turn" if item.turn_count == 1 else f"{item.turn_count} turns"
        line = (
            f"{marker} {_sanitize_answer_text(item.session_id)}  "
            f"[{item.mode}]  {_format_timestamp(item.updated_at)}  {turn_label}"
        )
        if item.preview:
            line += f"  {_review_value(item.preview)}"
        lines.append(line)
        if show_workspace and item.workspace_root is not None:
            lines.append(f"    workspace: {_review_value(item.workspace_root)}")
    console.print(Text("\n".join(lines)), soft_wrap=True)


def _format_history_preview(raw_text: str, max_chars: int) -> str:
    preview = (
        _sanitize_answer_text(raw_text)
        .replace("\n", "\\n")
        .replace("\t", "\\t")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    if max_chars <= 0:
        return ""
    if len(preview) <= max_chars:
        return preview
    if max_chars < 4:
        return preview[:max_chars]
    return preview[: max_chars - 3] + "..."


def show_input_history(
    entries: Sequence[tuple[int, str]],
    *,
    persisted: bool = True,
    max_preview_chars: int = 120,
) -> None:
    if not entries:
        message = (
            "No input history yet."
            if persisted
            else "No input history yet (in-memory only)."
        )
        console.print(Text(message), soft_wrap=True)
        return
    header = (
        "Recent input history:"
        if persisted
        else "Recent input history (in-memory only):"
    )
    lines = [header]
    for index, raw_text in entries:
        preview = _format_history_preview(raw_text, max_preview_chars)
        lines.append(f"  {index}. {preview}")
    console.print(Text("\n".join(lines)), soft_wrap=True)


def show_multiline_cancelled() -> None:
    errors.print(Text("Multi-line input cancelled."), soft_wrap=True)


def show_manual_compacted(before_bytes: int, after_bytes: int) -> None:
    console.print(
        Text(
            f"Compacted history: {_format_bytes(before_bytes)} -> "
            f"{_format_bytes(after_bytes)}."
        ),
        soft_wrap=True,
    )


def show_nothing_to_compact() -> None:
    console.print("Nothing older to compact.")


def show_run_start(workspace_root: Path, *, read_only: bool = False) -> None:
    lines = [
        "mini-agent run",
        f"Workspace: {_review_value(str(workspace_root))}",
        "Ordinary workspace files may be read automatically.",
        "Root AGENTS.md and search results may be sent to the model provider.",
        "File contents and command output may be sent to the model provider.",
    ]
    if read_only:
        lines.append("Mode: read-only (writes, edits and commands are disabled).")
    else:
        lines.extend(
            [
                "Writes, edits and commands require approval.",
                "Approved commands are NOT sandboxed.",
            ]
        )
    errors.print(Text("\n".join(lines)), soft_wrap=True)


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
    if call.name in ("write", "edit"):
        lines.append("  Diff preview:")
        lines.extend(
            "    " + line
            for line in _sanitize_answer_text(preview_diff(request)).split("\n")
        )
    if call.name == "execute":
        if "timeout" not in call.arguments:
            lines.append("    timeout: 30 (default, seconds)")
        lines.append("  Warning: This command is not sandboxed.")
    errors.print(Text("\n".join(lines)), soft_wrap=True)


def show_approval_prompt(*, session_scope: str | None = None) -> None:
    if session_scope is None:
        errors.print(Text("Approve this action? [y/N] "), end="", soft_wrap=True)
        return
    errors.print(
        Text(
            f"Session scope if you answer 'a': {_sanitize_answer_text(session_scope)}"
        ),
        soft_wrap=True,
    )
    errors.print(Text("Approve this action? [y/N/a] "), end="", soft_wrap=True)


def show_mode(
    mode: ExecutionMode, *, changed: bool = False, cleared_approvals: int = 0
) -> None:
    if mode is ExecutionMode.READ_ONLY:
        summary = "Tool mode: read-only (writes, edits and commands are disabled)."
    else:
        summary = "Tool mode: edit (writes, edits and commands require approval)."
    if changed:
        summary = f"Switched {summary[0].lower()}{summary[1:]}"
    lines = [summary]
    if cleared_approvals > 0:
        noun = "approval" if cleared_approvals == 1 else "approvals"
        lines.append(f"Cleared {cleared_approvals} in-memory session {noun}.")
    console.print(Text("\n".join(lines)), soft_wrap=True)


def show_permissions(mode: ExecutionMode, rules: Sequence[SessionApprovalRule]) -> None:
    lines = [f"Tool mode: {_sanitize_answer_text(mode.value)}"]
    if not rules:
        lines.append("Session approvals (in-memory only): none.")
    else:
        lines.append(f"Session approvals (in-memory only, {len(rules)} active):")
        for index, rule in enumerate(rules, start=1):
            lines.append(f"  {index}. {_sanitize_answer_text(rule.describe())}")
    console.print(Text("\n".join(lines)), soft_wrap=True)


def show_permissions_cleared(count: int) -> None:
    if count == 0:
        console.print(Text("No active session approvals to clear."), soft_wrap=True)
        return
    noun = "approval" if count == 1 else "approvals"
    console.print(
        Text(f"Cleared {count} in-memory session {noun}."),
        soft_wrap=True,
    )


def show_changes(summary: ChangesSummary) -> None:
    if not summary.files:
        if summary.path_filter is not None:
            console.print(
                Text(f"No recorded changes for {_review_value(summary.path_filter)}."),
                soft_wrap=True,
            )
            return
        lines = ["No workspace file changes recorded in this session."]
        if summary.executed_commands:
            lines.append(
                "Note: Approved commands executed during those turns "
                "are not included in file diffs."
            )
        console.print(Text("\n".join(lines)), soft_wrap=True)
        return

    file_label = "1 file" if len(summary.files) == 1 else f"{len(summary.files)} files"
    turn_label = "1 turn" if summary.turn_count == 1 else f"{summary.turn_count} turns"
    lines = [f"Session file changes ({file_label} across {turn_label}):"]
    for item in summary.files:
        turns_text = ", ".join(str(turn) for turn in item.turns)
        turn_prefix = "turn" if len(item.turns) == 1 else "turns"
        header = (
            f"  {_review_value(item.relative_path)} "
            f"[{_sanitize_answer_text(item.status)}]"
        )
        if turns_text:
            header += f" ({turn_prefix} {turns_text})"
        if item.sensitive:
            header += " [sensitive]"
        lines.append(header)
        if item.diff_text:
            lines.extend(
                f"    {line}"
                for line in _sanitize_answer_text(item.diff_text).split("\n")
            )
    if summary.executed_commands:
        lines.append(
            "Note: Approved commands executed during those turns "
            "are not included in file diffs."
        )
    console.print(Text("\n".join(lines)), soft_wrap=True)


def show_undo_result(result: UndoResult) -> None:
    if not result.ok:
        show_error(result.error or "Could not undo changes.")
        if result.conflicts:
            conflict_lines = ["Conflicted paths:"]
            conflict_lines.extend(
                f"  {_review_value(path)}" for path in result.conflicts
            )
            errors.print(Text("\n".join(conflict_lines)), soft_wrap=True)
        return

    turn_label = str(result.turn_index) if result.turn_index is not None else "last"
    if result.committed:
        header = f"Undid file changes from turn {turn_label}:"
    else:
        header = f"Undid file changes from incomplete turn {turn_label}:"
    lines = [header]
    for path in result.restored:
        lines.append(f"  Restored: {_review_value(path)}")
    for path in result.deleted:
        lines.append(f"  Deleted: {_review_value(path)}")
    lines.append("Conversation history was not modified.")
    console.print(Text("\n".join(lines)), soft_wrap=True)
    if result.executed_commands:
        show_warning(
            "Commands executed during that turn cannot be automatically undone."
        )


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


class StreamReplyWriter:
    """Incrementally render sanitized assistant text to stdout."""

    def __init__(self, *, escape_format_chars: bool = False) -> None:
        self._escape_format_chars = escape_format_chars
        self._started = False
        self._pending_cr = False
        self._ended_with_newline = False
        self._finished = False

    @property
    def has_output(self) -> bool:
        return self._started

    def reset(self) -> None:
        self._started = False
        self._pending_cr = False
        self._ended_with_newline = False
        self._finished = False

    def _sanitize(self, text: str) -> str:
        if self._escape_format_chars:
            return _sanitize_answer_text(text)
        return sanitize_terminal_text(text)

    def write(self, delta: str) -> None:
        if not delta or self._finished:
            return
        chunk = delta
        prefix = ""
        if self._pending_cr:
            if chunk.startswith("\n"):
                prefix = "\n"
                chunk = chunk[1:]
            else:
                prefix = r"\x0d"
        next_pending_cr = chunk.endswith("\r")
        if next_pending_cr:
            chunk = chunk[:-1]
        rendered = prefix + self._sanitize(chunk)
        if not self._started:
            console.print("[bold]Assistant>[/bold]")
            self._started = True
        self._pending_cr = next_pending_cr
        if rendered:
            console.print(Text(rendered), end="", soft_wrap=True)
            console.file.flush()
            self._ended_with_newline = rendered.endswith("\n")

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        if not self._started:
            return
        if self._pending_cr:
            self._pending_cr = False
            console.print(Text(r"\x0d"), end="", soft_wrap=True)
            self._ended_with_newline = False
        if not self._ended_with_newline:
            console.print(Text("\n"), end="", soft_wrap=True)
            self._ended_with_newline = True
        console.file.flush()


class AgentStreamRenderer:
    """Coordinate live streamed text with agent progress events in chat --tools."""

    def __init__(self) -> None:
        self._writer = StreamReplyWriter(escape_format_chars=True)
        self._streamed_last_request = False

    @property
    def streamed_last_request(self) -> bool:
        return self._streamed_last_request

    def reset_turn(self) -> None:
        self._writer.reset()
        self._streamed_last_request = False

    def on_text_delta(self, delta: str) -> None:
        self._writer.write(delta)
        if self._writer.has_output:
            self._streamed_last_request = True

    def on_event(self, event: AgentEvent) -> None:
        if isinstance(event, RequestStartedEvent):
            self._writer.reset()
            self._streamed_last_request = False
        elif isinstance(event, RequestFinishedEvent):
            try:
                self._writer.finish()
            except (OSError, ValueError):
                pass
        show_agent_event(event)

    def finish_turn(self) -> None:
        try:
            self._writer.finish()
        except (OSError, ValueError):
            pass


def _format_outcome_lines(
    outcomes: Sequence[ToolExecutionOutcome], *, indent: str = "    "
) -> list[str]:
    lines: list[str] = []
    for index, outcome in enumerate(outcomes, start=1):
        line = f"{indent}{index}. {outcome.name}  {outcome.status.value}"
        details: list[str] = []
        command = outcome.result
        if isinstance(command, ExecuteResult) and command.exit_code is not None:
            details.append(f"exit {command.exit_code}")
        if outcome.approved_by_session:
            details.append("session-approved")
        if details:
            line += f" ({', '.join(details)})"
        lines.append(line)
    return lines


def show_turn_outcomes(outcomes: Sequence[ToolExecutionOutcome]) -> None:
    if not outcomes:
        return
    lines = [f"Tools ({len(outcomes)}):", *_format_outcome_lines(outcomes, indent="  ")]
    errors.print(Text(sanitize_terminal_text("\n".join(lines))), soft_wrap=True)


def show_usage(usage: TokenUsage | None) -> None:
    if usage is not None:
        errors.print(
            f"Reported tokens: {usage.input_tokens} input, "
            f"{usage.output_tokens} output, {usage.total_tokens} total",
            soft_wrap=True,
        )


def show_compacted() -> None:
    errors.print("Earlier conversation history was compacted.")


def show_agent_event(event: AgentEvent) -> None:
    match event:
        case RequestStartedEvent(request_number=num, max_requests=limit):
            line = f"[Request {num}/{limit}] Waiting for model..."
        case RequestFinishedEvent(
            request_number=num,
            max_requests=limit,
            tool_call_count=calls,
            duration_seconds=duration,
            failed=failed,
        ):
            elapsed = f"{max(0.0, duration):.2f}s"
            if failed:
                line = f"[Request {num}/{limit}] Request failed ({elapsed})"
            elif calls > 0:
                label = "1 tool call" if calls == 1 else f"{calls} tool calls"
                line = f"[Request {num}/{limit}] Received {label} ({elapsed})"
            else:
                line = f"[Request {num}/{limit}] Completed ({elapsed})"
        case ToolStartedEvent(call_index=index, max_tool_calls=limit, name=name):
            line = f"[Tool {index}/{limit}] Starting {name}..."
        case ToolFinishedEvent(
            call_index=index,
            max_tool_calls=limit,
            outcome=outcome,
            duration_seconds=duration,
        ):
            elapsed = f"{max(0.0, duration):.2f}s"
            command = outcome.result
            details: list[str] = []
            if isinstance(command, ExecuteResult) and command.exit_code is not None:
                details.append(f"exit {command.exit_code}")
            if outcome.approved_by_session:
                details.append("session-approved")
            details.append(elapsed)
            detail = ", ".join(details)
            line = (
                f"[Tool {index}/{limit}] {outcome.name}: "
                f"{outcome.status.value} ({detail})"
            )
    errors.print(Text(_sanitize_answer_text(line), style="dim"), soft_wrap=True)


def show_incomplete_turn(result: AgentResult) -> None:
    lines = [
        "Turn summary",
        f"  Requests: {result.request_count}",
        f"  Tools: {len(result.outcomes)}",
        *_format_outcome_lines(result.outcomes),
        f"  Stop: {result.stop_reason.value}",
    ]
    errors.print(Text(sanitize_terminal_text("\n".join(lines))), soft_wrap=True)
    show_usage(result.usage)
    if result.context_compacted:
        show_compacted()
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
    show_usage(result.usage)
    if result.context_compacted:
        show_compacted()
    if result.stop_reason is not AgentStopReason.COMPLETED:
        show_error(result.error or "Maximum model request limit reached.")
        errors.print("Earlier filesystem changes may persist.")
