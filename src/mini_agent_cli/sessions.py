"""Local session persistence and validation using atomic JSONL files."""

from __future__ import annotations

import json
import os
import re
import secrets
import stat
import sys
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Never

from .file_reads import is_link, is_regular_file, read_checked
from .llm import (
    AgentStep,
    HistoryItem,
    LLMResponse,
    Message,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolOutput,
)

SCHEMA_VERSION = 1
MAX_HEADER_BYTES = 8 * 1024
MAX_SESSION_BYTES = 16 * 1024 * 1024
MAX_HISTORY_ITEMS = 10_000
MAX_SEEN_CALL_IDS = 50_000
PREVIEW_CHARS = 80
DEFAULT_LIST_LIMIT = 20

_SESSION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{index}" for index in range(1, 10)),
        *(f"lpt{index}" for index in range(1, 10)),
    }
)
_HEADER_KEYS = frozenset(
    {
        "type",
        "version",
        "session_id",
        "mode",
        "created_at",
        "updated_at",
        "workspace_root",
        "model",
        "turn_count",
        "usage",
        "preview",
    }
)
_STATE_KEYS = frozenset({"type", "seen_call_ids"})
_MESSAGE_KEYS = frozenset({"type", "role", "content"})
_STEP_KEYS = frozenset({"type", "response", "outputs"})
_RESPONSE_KEYS = frozenset({"text", "tool_calls", "provider_items", "usage"})
_TOOL_CALL_KEYS = frozenset({"call_id", "name", "arguments"})
_TOOL_OUTPUT_KEYS = frozenset({"call_id", "output"})
_USAGE_KEYS = frozenset({"input_tokens", "output_tokens"})

type SessionMode = Literal["chat", "tools"]


class SessionError(Exception):
    """Base error for session storage operations with terminal-safe messages."""


class SessionNotFoundError(SessionError):
    """The requested session does not exist."""


class SessionCorruptError(SessionError):
    """A session file is unreadable, unsafe, or fails schema validation."""


class SessionModeMismatchError(SessionError):
    """The requested session belongs to a different chat mode."""


class SessionWorkspaceMismatchError(SessionError):
    """The requested tool session belongs to a different workspace."""


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    mode: SessionMode
    created_at: str
    updated_at: str
    workspace_root: str | None
    model: str | None
    turn_count: int
    usage: TokenUsage | None
    preview: str


@dataclass(frozen=True)
class SessionRecord:
    summary: SessionSummary
    history: tuple[HistoryItem, ...]
    seen_call_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SessionStatus:
    session_id: str
    mode: SessionMode
    model: str | None
    workspace_root: Path | None
    auto_save: bool
    saved: bool
    path: Path | None
    turn_count: int
    history_items: int
    usage: TokenUsage | None
    context_bytes: int | None = None
    max_context_bytes: int | None = None
    max_requests: int | None = None
    max_tool_calls: int | None = None
    execution_mode: str | None = None
    session_approval_count: int | None = None
    checkpoint_turns: int | None = None


def is_valid_session_id(session_id: str) -> bool:
    return (
        bool(_SESSION_ID_RE.fullmatch(session_id))
        and session_id.lower() not in _WINDOWS_RESERVED_NAMES
    )


def validate_session_id(session_id: str) -> str:
    if not is_valid_session_id(session_id):
        raise ValueError(
            "Session ID must use 1-64 lowercase letters, digits, '-' or '_'."
        )
    return session_id


def new_session_id(*, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(4)}"


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def normalize_workspace_key(workspace_root: Path | str) -> str:
    try:
        resolved = str(Path(workspace_root).resolve())
    except OSError:
        resolved = str(workspace_root)
    return os.path.normcase(resolved)


def default_state_dir() -> Path:
    """Resolve the user-local application state directory outside workspaces."""
    override = os.getenv("MINI_AGENT_DATA_DIR")
    if override is not None:
        cleaned = override.strip()
        if not cleaned or any(ord(char) < 32 or char == "\x7f" for char in cleaned):
            raise SessionError("MINI_AGENT_DATA_DIR must be a valid directory path.")
        return Path(cleaned).expanduser()

    if os.name == "nt":
        local_app_data = os.getenv("LOCALAPPDATA", "").strip()
        base = (
            Path(local_app_data)
            if local_app_data
            else Path.home() / "AppData" / "Local"
        )
        return base / "mini-agent-cli"

    xdg_state = os.getenv("XDG_STATE_HOME", "").strip()
    if xdg_state:
        return Path(xdg_state).expanduser() / "mini-agent-cli"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "mini-agent-cli"
    return Path.home() / ".local" / "state" / "mini-agent-cli"


def default_sessions_dir() -> Path:
    return default_state_dir() / "sessions"


def _reject_constant(value: str) -> Never:
    raise ValueError("Invalid JSON constant.")


def _parse_json_object(raw: str, label: str) -> dict[str, object]:
    try:
        parsed = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise SessionCorruptError(f"Invalid JSON in {label}.") from None
    if not isinstance(parsed, dict):
        raise SessionCorruptError(f"Expected a JSON object in {label}.")
    return parsed


def _require_keys(obj: dict[str, object], expected: frozenset[str], label: str) -> None:
    if set(obj.keys()) != expected:
        raise SessionCorruptError(f"Unexpected fields in {label}.")


def _require_str(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise SessionCorruptError(f"{label} must be a string.")
    return value


def _require_nonblank_str(value: object, label: str) -> str:
    text = _require_str(value, label)
    if not text.strip():
        raise SessionCorruptError(f"{label} must not be blank.")
    return text


def _require_nonneg_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise SessionCorruptError(f"{label} must be a non-negative integer.")
    return value


def _parse_timestamp(value: object, label: str) -> str:
    text = _require_nonblank_str(value, label)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise SessionCorruptError(f"{label} must be an ISO-8601 timestamp.") from None
    if parsed.tzinfo is None:
        raise SessionCorruptError(f"{label} must include timezone information.")
    return text


def _timestamp_sort_key(timestamp: str) -> datetime:
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).astimezone(UTC)


def _parse_usage(value: object, label: str) -> TokenUsage | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise SessionCorruptError(f"{label} must be an object or null.")
    _require_keys(value, _USAGE_KEYS, label)
    return TokenUsage(
        _require_nonneg_int(value["input_tokens"], f"{label}.input_tokens"),
        _require_nonneg_int(value["output_tokens"], f"{label}.output_tokens"),
    )


def _serialize_usage(usage: TokenUsage | None) -> dict[str, int] | None:
    if usage is None:
        return None
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }


def _make_preview(history: Sequence[HistoryItem], fallback: str = "") -> str:
    if fallback.strip():
        normalized = " ".join(fallback.split())
        return normalized[:PREVIEW_CHARS]
    for item in history:
        if isinstance(item, Message) and item.role == "user":
            normalized = " ".join(item.content.split())
            return normalized[:PREVIEW_CHARS]
    return ""


def count_completed_turns(history: Sequence[HistoryItem]) -> int:
    """Count user-initiated completed turns in session history."""
    return sum(
        1 for item in history if isinstance(item, Message) and item.role == "user"
    )


def validate_history(history: Sequence[HistoryItem], *, mode: SessionMode) -> int:
    """Validate committed session history grammar and return completed turn count."""
    items = tuple(history)
    index = 0
    total = len(items)
    if index < total:
        first = items[index]
        if isinstance(first, Message) and first.role == "system":
            if not first.content.strip():
                raise SessionCorruptError("System message must not be blank.")
            index += 1

    # Optional compaction summary produced by context.fit_context / compact_history.
    if mode == "tools" and index < total:
        maybe_summary = items[index]
        if isinstance(maybe_summary, Message) and maybe_summary.role == "assistant":
            if not maybe_summary.content.strip():
                raise SessionCorruptError("Summary message must not be blank.")
            index += 1

    turns = 0
    while index < total:
        user = items[index]
        if not isinstance(user, Message) or user.role != "user":
            raise SessionCorruptError("Expected a user message to start a turn.")
        if not user.content.strip():
            raise SessionCorruptError("User message must not be blank.")
        index += 1

        while index < total and isinstance(items[index], AgentStep):
            if mode != "tools":
                raise SessionCorruptError("Tool steps are not allowed in plain chat.")
            step = items[index]
            assert isinstance(step, AgentStep)
            _validate_agent_step(step)
            index += 1

        if index >= total:
            raise SessionCorruptError("Session history contains an incomplete turn.")
        assistant = items[index]
        if not isinstance(assistant, Message) or assistant.role != "assistant":
            raise SessionCorruptError(
                "Expected an assistant message to complete a turn."
            )
        if not assistant.content.strip():
            raise SessionCorruptError("Assistant message must not be blank.")
        index += 1
        turns += 1

    if turns < 1:
        raise SessionCorruptError("Session must contain at least one completed turn.")
    return turns


def _validate_agent_step(step: AgentStep) -> None:
    calls = step.response.tool_calls
    outputs = step.outputs
    if not calls:
        raise SessionCorruptError("Agent step must include at least one tool call.")
    if len(outputs) != len(calls):
        raise SessionCorruptError("Agent step outputs must match tool calls.")
    seen_in_step: set[str] = set()
    for call, output in zip(calls, outputs, strict=True):
        if not isinstance(call.call_id, str) or not call.call_id.strip():
            raise SessionCorruptError("Tool call requires a nonblank call_id.")
        if call.call_id in seen_in_step:
            raise SessionCorruptError("Duplicate tool call ID in agent step.")
        seen_in_step.add(call.call_id)
        if not isinstance(call.name, str) or not call.name.strip():
            raise SessionCorruptError("Tool call requires a nonblank name.")
        if not isinstance(call.arguments, dict):
            raise SessionCorruptError("Tool call arguments must be a JSON object.")
        if output.call_id != call.call_id or not isinstance(output.output, str):
            raise SessionCorruptError(
                "Tool output must correlate with its tool call ID."
            )
    for item in step.response.provider_items:
        if not isinstance(item, dict):
            raise SessionCorruptError("Provider replay item must be a JSON object.")


def _parse_header(
    raw_line: bytes, *, expected_session_id: str | None = None
) -> SessionSummary:
    if len(raw_line) > MAX_HEADER_BYTES:
        raise SessionCorruptError("Session header exceeds the size limit.")
    try:
        text = raw_line.decode("utf-8")
    except UnicodeDecodeError:
        raise SessionCorruptError("Session header must be valid UTF-8.") from None
    obj = _parse_json_object(text, "session header")
    _require_keys(obj, _HEADER_KEYS, "session header")
    if obj["type"] != "session":
        raise SessionCorruptError("First record must be a session header.")
    version = obj["version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise SessionCorruptError("Unsupported session schema version.")

    raw_id = _require_nonblank_str(obj["session_id"], "session_id")
    if not is_valid_session_id(raw_id):
        raise SessionCorruptError("Invalid session_id in session header.")
    if expected_session_id is not None and raw_id != expected_session_id:
        raise SessionCorruptError("Session ID does not match filename.")

    raw_mode = obj["mode"]
    if raw_mode not in ("chat", "tools"):
        raise SessionCorruptError("Invalid session mode.")
    mode: SessionMode = "tools" if raw_mode == "tools" else "chat"

    created_at = _parse_timestamp(obj["created_at"], "created_at")
    updated_at = _parse_timestamp(obj["updated_at"], "updated_at")

    raw_workspace = obj["workspace_root"]
    workspace_root: str | None
    if mode == "tools":
        ws_text = _require_nonblank_str(raw_workspace, "workspace_root")
        if "\x00" in ws_text:
            raise SessionCorruptError("workspace_root must not contain NUL bytes.")
        workspace_root = ws_text
    else:
        if raw_workspace is not None:
            raise SessionCorruptError(
                "Plain chat sessions must not define workspace_root."
            )
        workspace_root = None

    raw_model = obj["model"]
    model: str | None
    if raw_model is None:
        model = None
    else:
        model = _require_nonblank_str(raw_model, "model")

    turn_count = _require_nonneg_int(obj["turn_count"], "turn_count")
    if turn_count < 1:
        raise SessionCorruptError("Session turn_count must be at least 1.")

    usage = _parse_usage(obj["usage"], "usage")
    preview = _require_str(obj["preview"], "preview")
    if len(preview) > PREVIEW_CHARS * 4:
        raise SessionCorruptError("Session preview exceeds maximum length.")

    return SessionSummary(
        session_id=raw_id,
        mode=mode,
        created_at=created_at,
        updated_at=updated_at,
        workspace_root=workspace_root,
        model=model,
        turn_count=turn_count,
        usage=usage,
        preview=preview,
    )


def _parse_message_record(obj: dict[str, object]) -> Message:
    _require_keys(obj, _MESSAGE_KEYS, "message record")
    raw_role = obj["role"]
    if raw_role not in ("system", "user", "assistant"):
        raise SessionCorruptError("Invalid message role.")
    role: MessageRole = (
        "system"
        if raw_role == "system"
        else "user"
        if raw_role == "user"
        else "assistant"
    )
    content = _require_nonblank_str(obj["content"], "message content")
    return Message(role=role, content=content)


def _parse_step_record(obj: dict[str, object]) -> AgentStep:
    _require_keys(obj, _STEP_KEYS, "agent_step record")
    raw_response = obj["response"]
    if not isinstance(raw_response, dict):
        raise SessionCorruptError("agent_step.response must be a JSON object.")
    _require_keys(raw_response, _RESPONSE_KEYS, "agent_step.response")

    text = _require_str(raw_response["text"], "response.text")
    raw_calls = raw_response["tool_calls"]
    if not isinstance(raw_calls, list) or not raw_calls:
        raise SessionCorruptError("response.tool_calls must be a non-empty list.")
    calls: list[ToolCall] = []
    for raw_call in raw_calls:
        if not isinstance(raw_call, dict):
            raise SessionCorruptError("Tool call entry must be a JSON object.")
        _require_keys(raw_call, _TOOL_CALL_KEYS, "tool_call")
        call_id = _require_nonblank_str(raw_call["call_id"], "tool_call.call_id")
        name = _require_nonblank_str(raw_call["name"], "tool_call.name")
        arguments = raw_call["arguments"]
        if not isinstance(arguments, dict):
            raise SessionCorruptError("tool_call.arguments must be a JSON object.")
        calls.append(ToolCall(call_id=call_id, name=name, arguments=arguments))

    raw_provider_items = raw_response["provider_items"]
    if not isinstance(raw_provider_items, list):
        raise SessionCorruptError("response.provider_items must be a list.")
    provider_items: list[dict[str, object]] = []
    for item in raw_provider_items:
        if not isinstance(item, dict):
            raise SessionCorruptError("Provider replay item must be a JSON object.")
        provider_items.append(item)

    usage = _parse_usage(raw_response["usage"], "response.usage")

    raw_outputs = obj["outputs"]
    if not isinstance(raw_outputs, list):
        raise SessionCorruptError("agent_step.outputs must be a list.")
    outputs: list[ToolOutput] = []
    for raw_output in raw_outputs:
        if not isinstance(raw_output, dict):
            raise SessionCorruptError("Tool output entry must be a JSON object.")
        _require_keys(raw_output, _TOOL_OUTPUT_KEYS, "tool_output")
        outputs.append(
            ToolOutput(
                call_id=_require_nonblank_str(
                    raw_output["call_id"], "tool_output.call_id"
                ),
                output=_require_str(raw_output["output"], "tool_output.output"),
            )
        )

    step = AgentStep(
        response=LLMResponse(
            text=text,
            tool_calls=tuple(calls),
            provider_items=tuple(provider_items),
            usage=usage,
        ),
        outputs=tuple(outputs),
    )
    _validate_agent_step(step)
    return step


def _parse_state_record(obj: dict[str, object], *, mode: SessionMode) -> frozenset[str]:
    if mode != "tools":
        raise SessionCorruptError("State records are only allowed in tool sessions.")
    _require_keys(obj, _STATE_KEYS, "state record")
    raw_ids = obj["seen_call_ids"]
    if not isinstance(raw_ids, list) or len(raw_ids) > MAX_SEEN_CALL_IDS:
        raise SessionCorruptError("state.seen_call_ids is invalid or too large.")
    parsed: set[str] = set()
    for raw_id in raw_ids:
        parsed.add(_require_nonblank_str(raw_id, "state.seen_call_ids[]"))
    return frozenset(parsed)


def _encode_json_line(payload: dict[str, object]) -> bytes:
    try:
        text = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError):
        raise SessionError("Session data could not be encoded as JSON.") from None
    return text.encode("utf-8")


def _serialize_record(record: SessionRecord) -> bytes:
    summary = record.summary
    try:
        validate_session_id(summary.session_id)
    except ValueError as exc:
        raise SessionError(str(exc)) from None
    turns = validate_history(record.history, mode=summary.mode)
    if summary.turn_count != turns:
        raise SessionError("Session turn_count does not match history.")
    if summary.mode == "tools":
        if not summary.workspace_root or not summary.workspace_root.strip():
            raise SessionError("Tool sessions require workspace_root.")
    elif summary.workspace_root is not None:
        raise SessionError("Plain chat sessions must not define workspace_root.")

    if len(record.history) > MAX_HISTORY_ITEMS:
        raise SessionError("Session history exceeds maximum item limit.")

    all_seen: set[str] = set(record.seen_call_ids)
    for item in record.history:
        if isinstance(item, AgentStep):
            all_seen.update(call.call_id for call in item.response.tool_calls)
    if summary.mode == "chat" and all_seen:
        raise SessionError("Plain chat sessions must not include tool call IDs.")
    if len(all_seen) > MAX_SEEN_CALL_IDS:
        raise SessionError("Session seen_call_ids exceeds maximum limit.")

    header_line = _encode_json_line(
        {
            "type": "session",
            "version": SCHEMA_VERSION,
            "session_id": summary.session_id,
            "mode": summary.mode,
            "created_at": summary.created_at,
            "updated_at": summary.updated_at,
            "workspace_root": summary.workspace_root,
            "model": summary.model,
            "turn_count": summary.turn_count,
            "usage": _serialize_usage(summary.usage),
            "preview": summary.preview[:PREVIEW_CHARS],
        }
    )
    if len(header_line) > MAX_HEADER_BYTES:
        raise SessionError("Session header exceeds the size limit.")

    lines: list[bytes] = [header_line]
    if all_seen:
        lines.append(
            _encode_json_line({"type": "state", "seen_call_ids": sorted(all_seen)})
        )
    for item in record.history:
        if isinstance(item, Message):
            lines.append(
                _encode_json_line(
                    {
                        "type": "message",
                        "role": item.role,
                        "content": item.content,
                    }
                )
            )
        else:
            lines.append(
                _encode_json_line(
                    {
                        "type": "agent_step",
                        "response": {
                            "text": item.response.text,
                            "tool_calls": [
                                {
                                    "call_id": call.call_id,
                                    "name": call.name,
                                    "arguments": call.arguments,
                                }
                                for call in item.response.tool_calls
                            ],
                            "provider_items": list(item.response.provider_items),
                            "usage": _serialize_usage(item.response.usage),
                        },
                        "outputs": [
                            {"call_id": out.call_id, "output": out.output}
                            for out in item.outputs
                        ],
                    }
                )
            )

    encoded = b"\n".join(lines) + b"\n"
    if len(encoded) > MAX_SESSION_BYTES:
        raise SessionError("Session exceeds the 16 MiB file size limit.")
    return encoded


def _ensure_safe_dir(directory: Path) -> Path:
    missing: list[Path] = []
    cursor = directory
    while True:
        try:
            info = cursor.lstat()
        except FileNotFoundError:
            missing.append(cursor)
            parent = cursor.parent
            if parent == cursor:
                raise SessionError("Could not resolve session directory.") from None
            cursor = parent
            continue
        except OSError:
            raise SessionError("Could not inspect session directory.") from None
        if is_link(info) or not stat.S_ISDIR(info.st_mode):
            raise SessionError(
                "Session directory must be a real directory without links."
            )
        break

    for part in reversed(missing):
        try:
            part.mkdir(mode=0o700)
            if os.name != "nt":
                os.chmod(part, 0o700)
        except FileExistsError:
            pass
        except OSError:
            raise SessionError("Could not create session directory.") from None
        try:
            created = part.lstat()
        except OSError:
            raise SessionError("Could not inspect session directory.") from None
        if is_link(created) or not stat.S_ISDIR(created.st_mode):
            raise SessionError(
                "Session directory must be a real directory without links."
            )

    return directory.resolve()


def _inspect_existing_dir(directory: Path) -> Path | None:
    try:
        info = directory.lstat()
    except FileNotFoundError:
        return None
    except OSError:
        raise SessionError("Could not inspect session directory.") from None
    if is_link(info) or not stat.S_ISDIR(info.st_mode):
        raise SessionError("Session directory must be a real directory without links.")
    return directory.resolve()


class SessionStore:
    """Persist and load validated session checkpoints under a local directory."""

    def __init__(self, sessions_dir: Path | None = None) -> None:
        self._sessions_dir = (
            sessions_dir if sessions_dir is not None else default_sessions_dir()
        )

    @property
    def sessions_dir(self) -> Path:
        return self._sessions_dir

    def path_for(self, session_id: str) -> Path:
        validate_session_id(session_id)
        return self._sessions_dir / f"{session_id}.jsonl"

    def _checked_target(self, resolved_dir: Path, session_id: str) -> Path:
        validate_session_id(session_id)
        target = resolved_dir / f"{session_id}.jsonl"
        if target.parent != resolved_dir:
            raise SessionError("Invalid session path.")
        return target

    def save(self, record: SessionRecord) -> Path:
        payload = _serialize_record(record)
        resolved_dir = _ensure_safe_dir(self._sessions_dir)
        target = self._checked_target(resolved_dir, record.summary.session_id)

        try:
            existing = target.lstat()
        except FileNotFoundError:
            existing = None
        except OSError:
            raise SessionError("Could not inspect target session file.") from None
        if existing is not None and not is_regular_file(existing):
            raise SessionError(
                "Target session path must be a regular file without links."
            )

        temp_path = resolved_dir / (
            f".{record.summary.session_id}.{secrets.token_hex(4)}.tmp"
        )
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        fd: int | None = None
        try:
            fd = os.open(temp_path, flags, 0o600)
            with os.fdopen(fd, "wb") as stream:
                fd = None
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if os.name != "nt":
                os.chmod(temp_path, 0o600)
            os.replace(temp_path, target)
        except OSError:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise SessionError("Could not write session file.") from None
        return target

    def _read_header(self, path: Path, *, expected_id: str) -> SessionSummary:
        try:
            initial = path.lstat()
        except FileNotFoundError:
            raise SessionNotFoundError("Session not found.") from None
        except OSError:
            raise SessionCorruptError("Could not inspect session file.") from None
        if not is_regular_file(initial):
            raise SessionCorruptError(
                "Session file must be a regular file without links."
            )
        if initial.st_size > MAX_SESSION_BYTES:
            raise SessionCorruptError("Session file exceeds the size limit.")
        try:
            chunk = read_checked(path, initial, MAX_HEADER_BYTES + 1)
        except OSError:
            raise SessionCorruptError("Could not read session header.") from None
        newline = chunk.find(b"\n")
        if newline == -1:
            if len(chunk) > MAX_HEADER_BYTES:
                raise SessionCorruptError("Session header exceeds the size limit.")
            header_bytes = chunk
        else:
            header_bytes = chunk[:newline]
        return _parse_header(header_bytes, expected_session_id=expected_id)

    def load(self, session_id: str) -> SessionRecord:
        try:
            validate_session_id(session_id)
        except ValueError as exc:
            raise SessionError(str(exc)) from None

        resolved_dir = _inspect_existing_dir(self._sessions_dir)
        if resolved_dir is None:
            raise SessionNotFoundError(f"Session '{session_id}' was not found.")
        target = self._checked_target(resolved_dir, session_id)
        try:
            initial = target.lstat()
        except FileNotFoundError:
            raise SessionNotFoundError(
                f"Session '{session_id}' was not found."
            ) from None
        except OSError:
            raise SessionCorruptError("Could not inspect session file.") from None
        if not is_regular_file(initial):
            raise SessionCorruptError(
                "Session file must be a regular file without links."
            )
        if initial.st_size > MAX_SESSION_BYTES:
            raise SessionCorruptError("Session file exceeds the 16 MiB size limit.")
        try:
            raw = read_checked(target, initial, MAX_SESSION_BYTES + 1)
        except OSError:
            raise SessionCorruptError("Could not read session file.") from None
        if len(raw) > MAX_SESSION_BYTES:
            raise SessionCorruptError("Session file exceeds the 16 MiB size limit.")

        raw_lines = raw.splitlines()
        if not raw_lines:
            raise SessionCorruptError("Session file is empty.")
        if len(raw_lines) > MAX_HISTORY_ITEMS + 2:
            raise SessionCorruptError("Session file exceeds maximum line count.")

        summary = _parse_header(raw_lines[0], expected_session_id=session_id)
        seen_ids: set[str] = set()
        history: list[HistoryItem] = []

        for line_index, raw_line in enumerate(raw_lines[1:], start=1):
            try:
                text = raw_line.decode("utf-8")
            except UnicodeDecodeError:
                raise SessionCorruptError("Session file must be valid UTF-8.") from None
            obj = _parse_json_object(text, f"session line {line_index + 1}")
            record_type = obj.get("type")
            if record_type == "state":
                if line_index != 1:
                    raise SessionCorruptError(
                        "State record is only allowed immediately after the header."
                    )
                seen_ids.update(_parse_state_record(obj, mode=summary.mode))
            elif record_type == "message":
                history.append(_parse_message_record(obj))
            elif record_type == "agent_step":
                if summary.mode != "tools":
                    raise SessionCorruptError(
                        "Tool steps are not allowed in plain chat."
                    )
                step = _parse_step_record(obj)
                history.append(step)
                seen_ids.update(call.call_id for call in step.response.tool_calls)
            else:
                raise SessionCorruptError("Unknown record type in session file.")

        if len(history) > MAX_HISTORY_ITEMS:
            raise SessionCorruptError("Session history exceeds maximum item limit.")
        if len(seen_ids) > MAX_SEEN_CALL_IDS:
            raise SessionCorruptError("Session seen_call_ids exceeds maximum limit.")

        turns = validate_history(history, mode=summary.mode)
        if turns != summary.turn_count:
            raise SessionCorruptError("Session turn_count does not match history.")

        return SessionRecord(
            summary=summary,
            history=deepcopy(tuple(history)),
            seen_call_ids=frozenset(seen_ids),
        )

    def list_sessions(
        self,
        *,
        mode: SessionMode | None = None,
        workspace_root: Path | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
    ) -> tuple[SessionSummary, ...]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")
        resolved_dir = _inspect_existing_dir(self._sessions_dir)
        if resolved_dir is None:
            return ()

        expected_workspace = (
            normalize_workspace_key(workspace_root)
            if workspace_root is not None
            else None
        )
        summaries: list[SessionSummary] = []
        try:
            entries = list(os.scandir(resolved_dir))
        except OSError:
            raise SessionError("Could not list session directory.") from None

        for entry in entries:
            name = entry.name
            if not name.endswith(".jsonl") or name.startswith("."):
                continue
            session_id = name[:-6]
            if not is_valid_session_id(session_id):
                continue
            try:
                summary = self._read_header(Path(entry.path), expected_id=session_id)
            except SessionError:
                # Skip corrupt or unsafe files so one bad file cannot break listing.
                continue
            if mode is not None and summary.mode != mode:
                continue
            if expected_workspace is not None:
                if (
                    summary.workspace_root is None
                    or normalize_workspace_key(summary.workspace_root)
                    != expected_workspace
                ):
                    continue
            summaries.append(summary)

        summaries.sort(
            key=lambda item: (_timestamp_sort_key(item.updated_at), item.session_id),
            reverse=True,
        )
        return tuple(summaries[:limit])

    def latest_session(
        self,
        *,
        mode: SessionMode,
        workspace_root: Path | None = None,
    ) -> SessionSummary | None:
        matches = self.list_sessions(
            mode=mode,
            workspace_root=workspace_root,
            limit=1,
        )
        return matches[0] if matches else None

    def load_for_resume(
        self,
        *,
        mode: SessionMode,
        session_id: str | None = None,
        workspace_root: Path | None = None,
    ) -> SessionRecord:
        """Load a session and enforce mode and workspace safety boundaries."""
        if session_id is None:
            latest = self.latest_session(
                mode=mode,
                workspace_root=workspace_root if mode == "tools" else None,
            )
            if latest is None:
                if mode == "tools":
                    raise SessionNotFoundError(
                        "No saved tool session was found for this workspace."
                    )
                raise SessionNotFoundError("No saved plain chat session was found.")
            target_id = latest.session_id
        else:
            target_id = session_id

        record = self.load(target_id)
        if record.summary.mode != mode:
            if record.summary.mode == "tools":
                raise SessionModeMismatchError(
                    "That session uses workspace tools. Re-run with --tools to resume it."
                )
            raise SessionModeMismatchError(
                "That session is a plain chat session. Omit --tools to resume it."
            )
        if mode == "tools":
            if workspace_root is None or record.summary.workspace_root is None:
                raise SessionWorkspaceMismatchError(
                    "Tool session is missing workspace metadata."
                )
            if normalize_workspace_key(
                record.summary.workspace_root
            ) != normalize_workspace_key(workspace_root):
                raise SessionWorkspaceMismatchError(
                    "Session belongs to a different workspace: "
                    f"{record.summary.workspace_root}. "
                    "Pass --workspace with that directory to resume it."
                )
        return record


class SessionTracker:
    """Coordinate session ID lifecycle and saving for an active REPL."""

    def __init__(
        self,
        store: SessionStore,
        *,
        mode: SessionMode,
        model: str | None,
        workspace_root: Path | None = None,
        auto_save: bool = True,
        resumed: SessionSummary | None = None,
    ) -> None:
        self._store = store
        self._mode: SessionMode = mode
        self._model = model
        self._workspace_root = (
            workspace_root.resolve() if workspace_root is not None else None
        )
        self._auto_save = auto_save
        if resumed is not None and auto_save:
            self._session_id = resumed.session_id
            self._created_at: str | None = resumed.created_at
            self._saved_path: Path | None = store.path_for(resumed.session_id)
            self._preview = resumed.preview
        else:
            self._session_id = new_session_id()
            self._created_at = None
            self._saved_path = None
            self._preview = resumed.preview if resumed is not None else ""

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def auto_save(self) -> bool:
        return self._auto_save

    @property
    def saved_path(self) -> Path | None:
        return self._saved_path

    @property
    def model(self) -> str | None:
        return self._model

    @property
    def workspace_root(self) -> Path | None:
        return self._workspace_root

    def save(
        self,
        history: Sequence[HistoryItem],
        *,
        seen_call_ids: frozenset[str] = frozenset(),
        usage: TokenUsage | None = None,
    ) -> Path:
        turns = count_completed_turns(history)
        if turns < 1:
            raise SessionError("No completed turns to save yet.")
        now = _utc_now_iso()
        created_at = self._created_at or now
        preview = _make_preview(history, fallback=self._preview)
        summary = SessionSummary(
            session_id=self._session_id,
            mode=self._mode,
            created_at=created_at,
            updated_at=now,
            workspace_root=(
                str(self._workspace_root) if self._workspace_root is not None else None
            ),
            model=self._model,
            turn_count=turns,
            usage=usage,
            preview=preview,
        )
        record = SessionRecord(
            summary=summary,
            history=tuple(history),
            seen_call_ids=seen_call_ids,
        )
        saved_path = self._store.save(record)
        self._created_at = created_at
        self._saved_path = saved_path
        self._preview = preview
        return saved_path

    def save_if_auto(
        self,
        history: Sequence[HistoryItem],
        *,
        seen_call_ids: frozenset[str] = frozenset(),
        usage: TokenUsage | None = None,
    ) -> Path | None:
        if not self._auto_save or count_completed_turns(history) < 1:
            return None
        return self.save(history, seen_call_ids=seen_call_ids, usage=usage)

    def save_if_persisted_and_auto(
        self,
        history: Sequence[HistoryItem],
        *,
        seen_call_ids: frozenset[str] = frozenset(),
        usage: TokenUsage | None = None,
    ) -> Path | None:
        if (
            not self._auto_save
            or self._saved_path is None
            or count_completed_turns(history) < 1
        ):
            return None
        return self.save(history, seen_call_ids=seen_call_ids, usage=usage)

    def list_recent(
        self, *, limit: int = DEFAULT_LIST_LIMIT
    ) -> tuple[SessionSummary, ...]:
        return self._store.list_sessions(
            mode=self._mode,
            workspace_root=self._workspace_root if self._mode == "tools" else None,
            limit=limit,
        )

    def reset(self) -> None:
        """Detach from any saved checkpoint and start a fresh session ID."""
        self._session_id = new_session_id()
        self._created_at = None
        self._saved_path = None
        self._preview = ""

    def build_status(
        self,
        *,
        turn_count: int,
        history_items: int,
        usage: TokenUsage | None,
        context_bytes: int | None = None,
        max_context_bytes: int | None = None,
        max_requests: int | None = None,
        max_tool_calls: int | None = None,
        execution_mode: str | None = None,
        session_approval_count: int | None = None,
        checkpoint_turns: int | None = None,
    ) -> SessionStatus:
        return SessionStatus(
            session_id=self._session_id,
            mode=self._mode,
            model=self._model,
            workspace_root=self._workspace_root,
            auto_save=self._auto_save,
            saved=self._saved_path is not None,
            path=self._saved_path or self._store.path_for(self._session_id),
            turn_count=turn_count,
            history_items=history_items,
            usage=usage,
            context_bytes=context_bytes,
            max_context_bytes=max_context_bytes,
            max_requests=max_requests,
            max_tool_calls=max_tool_calls,
            execution_mode=execution_mode,
            session_approval_count=session_approval_count,
            checkpoint_turns=checkpoint_turns,
        )
