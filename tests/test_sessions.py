import json
import os
import stat
from pathlib import Path
from unittest.mock import patch

import pytest

from mini_agent_cli import sessions as sessions_mod
from mini_agent_cli.llm import (
    AgentStep,
    HistoryItem,
    LLMResponse,
    Message,
    TokenUsage,
    ToolCall,
    ToolOutput,
)
from mini_agent_cli.sessions import (
    SCHEMA_VERSION,
    SessionCorruptError,
    SessionError,
    SessionMode,
    SessionModeMismatchError,
    SessionNotFoundError,
    SessionRecord,
    SessionStore,
    SessionSummary,
    SessionTracker,
    SessionWorkspaceMismatchError,
    default_sessions_dir,
    default_state_dir,
    is_valid_session_id,
    new_session_id,
)


def _make_tools_record(
    workspace: Path,
    *,
    session_id: str = "20261214-070000-a1b2c3d4",
    updated_at: str = "2026-12-14T07:00:00.000001Z",
    model: str | None = "test-model",
    preview: str = "Inspect README",
) -> SessionRecord:
    step = AgentStep(
        response=LLMResponse(
            text="Checking README...",
            tool_calls=(ToolCall("c1", "read", {"path": "README.md", "offset": 0}),),
            provider_items=(
                {"type": "reasoning", "id": "rs_1", "summary": []},
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "read",
                    "arguments": '{"path":"README.md","offset":0}',
                },
            ),
            usage=TokenUsage(12, 5),
        ),
        outputs=(ToolOutput("c1", '{"name":"read","status":"executed","result":{}}'),),
    )
    history: tuple[HistoryItem, ...] = (
        Message("system", "Coding instructions"),
        Message("assistant", "Earlier conversation turns were compacted."),
        Message("user", "Inspect README"),
        step,
        Message("assistant", "README checked."),
    )
    summary = SessionSummary(
        session_id=session_id,
        mode="tools",
        created_at="2026-12-14T07:00:00.000000Z",
        updated_at=updated_at,
        workspace_root=str(workspace.resolve()),
        model=model,
        turn_count=1,
        usage=TokenUsage(30, 11),
        preview=preview,
    )
    return SessionRecord(
        summary=summary,
        history=history,
        seen_call_ids=frozenset({"old-compacted-id", "c1"}),
    )


def _make_chat_record(
    *,
    session_id: str = "20261214-070100-11223344",
    updated_at: str = "2026-12-14T07:01:00.000001Z",
) -> SessionRecord:
    summary = SessionSummary(
        session_id=session_id,
        mode="chat",
        created_at="2026-12-14T07:01:00.000000Z",
        updated_at=updated_at,
        workspace_root=None,
        model="test-model",
        turn_count=1,
        usage=TokenUsage(8, 4),
        preview="Hello chat",
    )
    return SessionRecord(
        summary=summary,
        history=(
            Message("system", "Be brief"),
            Message("user", "Hello chat"),
            Message("assistant", "Hi there"),
        ),
    )


def test_tools_and_chat_round_trip_preserves_provider_items_and_seen_ids(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = SessionStore(tmp_path / "sessions")

    tools_record = _make_tools_record(workspace)
    saved_path = store.save(tools_record)
    assert (
        saved_path
        == store.sessions_dir.resolve() / f"{tools_record.summary.session_id}.jsonl"
    )
    assert not any(workspace.iterdir())

    loaded = store.load(tools_record.summary.session_id)
    assert loaded.summary == tools_record.summary
    assert loaded.history == tools_record.history
    assert loaded.seen_call_ids == frozenset({"old-compacted-id", "c1"})
    # LLMResponse.provider_items has compare=False, so verify explicitly.
    orig_step = tools_record.history[3]
    loaded_step = loaded.history[3]
    assert isinstance(orig_step, AgentStep) and isinstance(loaded_step, AgentStep)
    assert loaded_step.response.provider_items == orig_step.response.provider_items
    assert loaded_step.response.usage == TokenUsage(12, 5)

    chat_record = _make_chat_record()
    store.save(chat_record)
    loaded_chat = store.load(chat_record.summary.session_id)
    assert loaded_chat == chat_record


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        " ",
        "../escape",
        "dir/file",
        "dir\\file",
        ".hidden",
        "-dash",
        "UPPER",
        "a.b",
        "a" * 65,
        "con",
        "nul",
        "aux",
        "prn",
        "com1",
        "lpt9",
    ],
)
def test_reject_invalid_session_ids(bad_id: str, tmp_path: Path) -> None:
    assert not is_valid_session_id(bad_id)
    store = SessionStore(tmp_path / "sessions")
    with pytest.raises(SessionError):
        store.load(bad_id)


def test_default_state_dir_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "custom-data"
    monkeypatch.setenv("MINI_AGENT_DATA_DIR", str(custom))
    assert default_state_dir() == custom
    assert default_sessions_dir() == custom / "sessions"

    monkeypatch.setenv("MINI_AGENT_DATA_DIR", "  ")
    with pytest.raises(SessionError, match="MINI_AGENT_DATA_DIR"):
        default_state_dir()

    monkeypatch.setenv("MINI_AGENT_DATA_DIR", "bad\x1bpath")
    with pytest.raises(SessionError, match="MINI_AGENT_DATA_DIR"):
        default_state_dir()

    monkeypatch.delenv("MINI_AGENT_DATA_DIR", raising=False)
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app"))
        assert default_state_dir() == tmp_path / "local-app" / "mini-agent-cli"
    else:
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
        assert default_state_dir() == tmp_path / "xdg-state" / "mini-agent-cli"


def test_list_sessions_filters_sorts_and_skips_corrupt_files(tmp_path: Path) -> None:
    ws_a = tmp_path / "ws-a"
    ws_b = tmp_path / "ws-b"
    ws_a.mkdir()
    ws_b.mkdir()
    store = SessionStore(tmp_path / "sessions")

    older = _make_tools_record(
        ws_a,
        session_id="20261214-070000-00000001",
        updated_at="2026-12-14T07:00:00.100000Z",
    )
    newer = _make_tools_record(
        ws_a,
        session_id="20261214-070000-00000002",
        updated_at="2026-12-14T07:00:00.200000Z",
    )
    other_ws = _make_tools_record(
        ws_b,
        session_id="20261214-070000-00000003",
        updated_at="2026-12-14T08:00:00.000000+02:00",  # 06:00Z -> oldest in UTC
    )
    plain = _make_chat_record(
        session_id="20261214-070000-00000004",
        updated_at="2026-12-14T07:05:00.000000Z",
    )
    for rec in (older, newer, other_ws, plain):
        store.save(rec)

    # Plant a corrupt file and a hidden temp file; both must be skipped cleanly.
    (store.sessions_dir / "broken.jsonl").write_text("{not-json\n", encoding="utf-8")
    (store.sessions_dir / ".temp.jsonl").write_text("ignored", encoding="utf-8")

    all_items = store.list_sessions()
    assert [item.session_id for item in all_items] == [
        plain.summary.session_id,
        newer.summary.session_id,
        older.summary.session_id,
        other_ws.summary.session_id,
    ]
    ws_a_items = store.list_sessions(mode="tools", workspace_root=ws_a)
    assert [item.session_id for item in ws_a_items] == [
        newer.summary.session_id,
        older.summary.session_id,
    ]
    assert store.latest_session(mode="tools", workspace_root=ws_a) == newer.summary
    assert store.latest_session(mode="chat") == plain.summary

    # Explicitly loading the corrupt ID fails loudly.
    with pytest.raises(SessionCorruptError):
        store.load("broken")


def test_load_for_resume_enforces_mode_and_workspace_boundaries(tmp_path: Path) -> None:
    ws_a = tmp_path / "ws-a"
    ws_b = tmp_path / "ws-b"
    ws_a.mkdir()
    ws_b.mkdir()
    store = SessionStore(tmp_path / "sessions")

    tools_rec = _make_tools_record(ws_a)
    chat_rec = _make_chat_record()
    store.save(tools_rec)
    store.save(chat_rec)

    with pytest.raises(SessionModeMismatchError, match="--tools"):
        store.load_for_resume(mode="chat", session_id=tools_rec.summary.session_id)
    with pytest.raises(SessionModeMismatchError, match="Omit --tools"):
        store.load_for_resume(
            mode="tools",
            session_id=chat_rec.summary.session_id,
            workspace_root=ws_a,
        )
    with pytest.raises(SessionWorkspaceMismatchError, match="different workspace"):
        store.load_for_resume(
            mode="tools",
            session_id=tools_rec.summary.session_id,
            workspace_root=ws_b,
        )
    with pytest.raises(SessionNotFoundError):
        store.load_for_resume(mode="tools", workspace_root=ws_b)

    resumed = store.load_for_resume(mode="tools", workspace_root=ws_a)
    assert resumed.summary.session_id == tools_rec.summary.session_id


@pytest.mark.parametrize(
    ("lines", "expected_match"),
    [
        ([b"\xff\xfe"], "UTF-8"),
        ([b"[]"], "JSON object"),
        ([b'{"type":"session","version":99}'], "Unexpected fields"),
        (
            [
                json.dumps(
                    {
                        "type": "session",
                        "version": SCHEMA_VERSION + 1,
                        "session_id": "bad",
                        "mode": "chat",
                        "created_at": "2026-12-14T07:00:00Z",
                        "updated_at": "2026-12-14T07:00:00Z",
                        "workspace_root": None,
                        "model": "m",
                        "turn_count": 1,
                        "usage": None,
                        "preview": "hi",
                    }
                ).encode("utf-8")
            ],
            "schema version",
        ),
        (
            [
                json.dumps(
                    {
                        "type": "session",
                        "version": SCHEMA_VERSION,
                        "session_id": "other-id",
                        "mode": "chat",
                        "created_at": "2026-12-14T07:00:00Z",
                        "updated_at": "2026-12-14T07:00:00Z",
                        "workspace_root": None,
                        "model": "m",
                        "turn_count": 1,
                        "usage": None,
                        "preview": "hi",
                    }
                ).encode("utf-8")
            ],
            "does not match filename",
        ),
        (
            [
                json.dumps(
                    {
                        "type": "session",
                        "version": SCHEMA_VERSION,
                        "session_id": "bad",
                        "mode": "chat",
                        "created_at": "2026-12-14T07:00:00Z",
                        "updated_at": "2026-12-14T07:00:00Z",
                        "workspace_root": None,
                        "model": "m",
                        "turn_count": True,
                        "usage": None,
                        "preview": "hi",
                    }
                ).encode("utf-8")
            ],
            "non-negative integer",
        ),
    ],
)
def test_corrupt_headers_rejected(
    tmp_path: Path, lines: list[bytes], expected_match: str
) -> None:
    store = SessionStore(tmp_path / "sessions")
    store.sessions_dir.mkdir(parents=True)
    (store.sessions_dir / "bad.jsonl").write_bytes(b"\n".join(lines) + b"\n")
    with pytest.raises(SessionCorruptError, match=expected_match):
        store.load("bad")


def _write_raw_session(
    store: SessionStore,
    session_id: str,
    body_records: list[dict[str, object]],
    *,
    mode: SessionMode = "tools",
    workspace_root: str | None = "/tmp/ws",
    turn_count: int = 1,
) -> Path:
    store.sessions_dir.mkdir(parents=True, exist_ok=True)
    header = {
        "type": "session",
        "version": SCHEMA_VERSION,
        "session_id": session_id,
        "mode": mode,
        "created_at": "2026-12-14T07:00:00Z",
        "updated_at": "2026-12-14T07:00:00Z",
        "workspace_root": workspace_root if mode == "tools" else None,
        "model": "m",
        "turn_count": turn_count,
        "usage": None,
        "preview": "hi",
    }
    raw_lines = [json.dumps(header), *(json.dumps(rec) for rec in body_records)]
    path = store.sessions_dir / f"{session_id}.jsonl"
    path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    return path


def test_corrupt_body_invariants_and_json_constants_rejected(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")

    # Mid-history system message injection.
    _write_raw_session(
        store,
        "mid-sys",
        [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "message", "role": "assistant", "content": "ok"},
            {"type": "message", "role": "system", "content": "injected"},
        ],
    )
    with pytest.raises(SessionCorruptError):
        store.load("mid-sys")

    # Incomplete trailing user turn.
    _write_raw_session(
        store,
        "unclosed",
        [{"type": "message", "role": "user", "content": "hi"}],
    )
    with pytest.raises(SessionCorruptError, match="incomplete turn"):
        store.load("unclosed")

    # Tool step inside plain chat.
    _write_raw_session(
        store,
        "chat-step",
        [
            {"type": "message", "role": "user", "content": "hi"},
            {
                "type": "agent_step",
                "response": {
                    "text": "",
                    "tool_calls": [{"call_id": "c1", "name": "read", "arguments": {}}],
                    "provider_items": [],
                    "usage": None,
                },
                "outputs": [{"call_id": "c1", "output": "{}"}],
            },
            {"type": "message", "role": "assistant", "content": "ok"},
        ],
        mode="chat",
    )
    with pytest.raises(SessionCorruptError, match="not allowed in plain chat"):
        store.load("chat-step")

    # Mismatched tool output call_id.
    _write_raw_session(
        store,
        "bad-call",
        [
            {"type": "message", "role": "user", "content": "hi"},
            {
                "type": "agent_step",
                "response": {
                    "text": "",
                    "tool_calls": [{"call_id": "c1", "name": "read", "arguments": {}}],
                    "provider_items": [],
                    "usage": None,
                },
                "outputs": [{"call_id": "c2", "output": "{}"}],
            },
            {"type": "message", "role": "assistant", "content": "ok"},
        ],
    )
    with pytest.raises(SessionCorruptError, match="correlate"):
        store.load("bad-call")

    # NaN JSON constant inside arguments.
    nan_path = _write_raw_session(
        store,
        "nan-arg",
        [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "message", "role": "assistant", "content": "ok"},
        ],
    )
    nan_path.write_text(
        nan_path.read_text(encoding="utf-8").replace('"ok"', '"ok"').splitlines()[0]
        + '\n{"type":"message","role":"user","content":"hi"}\n'
        + '{"type":"agent_step","response":{"text":"","tool_calls":'
        + '[{"call_id":"c1","name":"read","arguments":{"x":NaN}}],'
        + '"provider_items":[],"usage":null},"outputs":[{"call_id":"c1","output":"{}"}]}\n'
        + '{"type":"message","role":"assistant","content":"ok"}\n',
        encoding="utf-8",
    )
    with pytest.raises(SessionCorruptError, match="Invalid JSON"):
        store.load("nan-arg")

    # Oversized file rejected cleanly.
    big_path = _write_raw_session(
        store,
        "oversized",
        [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "message", "role": "assistant", "content": "x" * 2048},
        ],
    )
    assert big_path.exists()
    with patch.object(sessions_mod, "MAX_SESSION_BYTES", 512):
        with pytest.raises(SessionCorruptError, match="size limit"):
            store.load("oversized")


def test_atomic_replace_cleans_temp_and_preserves_prior_checkpoint(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = SessionStore(tmp_path / "sessions")
    record = _make_tools_record(workspace)
    saved = store.save(record)

    before_bytes = saved.read_bytes()
    with patch("mini_agent_cli.sessions.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(SessionError, match="Could not write"):
            store.save(record)
    assert saved.read_bytes() == before_bytes
    assert not list(store.sessions_dir.glob("*.tmp"))


def test_non_regular_file_check_rejects_links_on_load_and_save(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = SessionStore(tmp_path / "sessions")
    record = _make_tools_record(workspace)
    store.save(record)

    with patch("mini_agent_cli.sessions.is_regular_file", return_value=False):
        with pytest.raises(SessionCorruptError, match="without links"):
            store.load(record.summary.session_id)
        with pytest.raises(SessionError, match="without links"):
            store.save(record)
        assert store.list_sessions() == ()


def test_hardlink_rejected_on_load_and_save(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = SessionStore(tmp_path / "sessions")
    record = _make_tools_record(workspace)
    saved = store.save(record)

    hard_alias = tmp_path / "alias.jsonl"
    try:
        os.link(saved, hard_alias)
    except OSError:
        pytest.skip("Hard links are unavailable")
    try:
        with pytest.raises(SessionCorruptError, match="without links"):
            store.load(record.summary.session_id)
        with pytest.raises(SessionError, match="without links"):
            store.save(record)
    finally:
        hard_alias.unlink()


def test_symlink_rejected_on_load_and_list(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = SessionStore(tmp_path / "sessions")
    store.save(_make_tools_record(workspace))

    target = tmp_path / "outside.txt"
    target.write_text("outside", encoding="utf-8")
    link_file = store.sessions_dir / "linked.jsonl"
    try:
        link_file.symlink_to(target)
    except OSError:
        pytest.skip("Symbolic links are unavailable")
    with pytest.raises(SessionCorruptError, match="without links"):
        store.load("linked")
    assert all(item.session_id != "linked" for item in store.list_sessions())


@pytest.mark.skipif(
    os.name == "nt", reason="POSIX mode bits are not enforced on Windows"
)
def test_posix_restrictive_permissions(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = SessionStore(tmp_path / "private" / "sessions")
    saved = store.save(_make_tools_record(workspace))
    assert stat.S_IMODE(store.sessions_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600


def test_session_tracker_lifecycle_and_no_save_branching(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = SessionStore(tmp_path / "sessions")
    tracker = SessionTracker(
        store,
        mode="tools",
        model="test-model",
        workspace_root=workspace,
        auto_save=True,
    )
    assert is_valid_session_id(new_session_id())
    assert tracker.save_if_auto((Message("system", "Sys"),)) is None

    history: tuple[HistoryItem, ...] = (
        Message("system", "Sys"),
        Message("user", "Original task"),
        Message("assistant", "Done"),
    )
    first_path = tracker.save_if_auto(history, usage=TokenUsage(10, 5))
    assert first_path is not None and first_path.exists()
    first_id = tracker.session_id

    # Preview survives compaction after original turn is summarized away.
    compacted_history: tuple[HistoryItem, ...] = (
        Message("system", "Sys"),
        Message("assistant", "Earlier conversation turns were compacted."),
        Message("user", "Follow up"),
        Message("assistant", "Reply"),
    )
    tracker.save_if_persisted_and_auto(compacted_history, usage=TokenUsage(15, 7))
    reloaded = store.load(first_id)
    assert reloaded.summary.preview == "Original task"

    # /clear detaches to a new ID without touching the old checkpoint.
    tracker.reset()
    assert tracker.session_id != first_id
    assert tracker.saved_path is None
    assert first_path.exists()

    # Resuming with --no-save uses a fresh ID so the original file stays untouched.
    branch = SessionTracker(
        store,
        mode="tools",
        model="test-model",
        workspace_root=workspace,
        auto_save=False,
        resumed=reloaded.summary,
    )
    assert branch.session_id != first_id
    assert branch.save_if_auto(compacted_history) is None
    manual_path = branch.save(compacted_history)
    assert manual_path != first_path
    assert first_path.exists()
