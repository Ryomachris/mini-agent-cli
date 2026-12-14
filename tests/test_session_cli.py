import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from rich.text import Text
from typer.testing import CliRunner

from mini_agent_cli.cli import app
from mini_agent_cli.llm import (
    AgentStep,
    LLMResponse,
    LLMTimeoutError,
    Message,
    TokenUsage,
    ToolCall,
)
from mini_agent_cli.sessions import (
    SCHEMA_VERSION,
    SessionRecord,
    SessionStore,
    SessionSummary,
)

runner = CliRunner()
SECRET_KEY = "sk-test-super-secret-do-not-persist"
SECRET_URL = "https://private-gateway.example.invalid/v1"


@pytest.fixture(autouse=True)
def provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", SECRET_KEY)
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_BASE_URL", SECRET_URL)
    monkeypatch.setattr(
        "mini_agent_cli.tools.run_bounded", Mock(side_effect=AssertionError)
    )
    with patch("mini_agent_cli.cli.OpenAIProvider") as constructor:
        yield constructor


@pytest.fixture
def terminal() -> Iterator[Mock]:
    with patch("mini_agent_cli.approval.terminal_input", autospec=True) as terminal:
        terminal.is_interactive_terminal.return_value = True
        yield terminal.read_terminal_line


def test_help_and_sessions_command_work_offline_without_credentials(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    with patch("mini_agent_cli.cli.Config.from_env") as load:
        chat_help = runner.invoke(app, ["chat", "--help"])
        sessions_help = runner.invoke(app, ["sessions", "--help"])
        empty_list = runner.invoke(app, ["sessions"])
    assert chat_help.exit_code == 0
    chat_plain = Text.from_ansi(chat_help.output).plain
    for flag in ("--resume", "--resume-last", "--save", "--no-save"):
        assert flag in chat_plain
    assert sessions_help.exit_code == 0
    assert empty_list.exit_code == 0
    assert "No saved sessions found." in empty_list.stdout
    load.assert_not_called()
    provider.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["chat", "--resume", ""],
        ["chat", "--resume", "   "],
        ["chat", "--resume", "../escape"],
        ["chat", "--resume", "con"],
        ["chat", "--resume", "abc", "--resume-last"],
        ["chat", "--resume", "abc", "--system", "Guide"],
        ["chat", "--resume-last", "--system", "Guide"],
        ["chat", "--tools", "--resume", "abc", "--system", "Guide"],
        ["sessions", "--mode", "invalid"],
        ["sessions", "--mode", "chat", "--workspace", "."],
        ["sessions", "--workspace", "missing-dir"],
        ["sessions", "--limit", "0"],
    ],
)
def test_invalid_session_cli_options_exit_2_without_config(
    args: list[str], provider: Mock
) -> None:
    with patch("mini_agent_cli.cli.Config.from_env") as load:
        result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert result.stderr and not result.stdout
    load.assert_not_called()
    provider.assert_not_called()


def test_agent_chat_persists_outside_workspace_resumes_and_never_leaks_secrets(
    provider: Mock, terminal: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "README.md").write_text("hello project\n", encoding="utf-8")
    read_call = ToolCall("r1", "read", {"path": "README.md"})
    replay_items: tuple[dict[str, object], ...] = (
        {"type": "reasoning", "id": "rs_1", "summary": []},
        {
            "type": "function_call",
            "call_id": "r1",
            "name": "read",
            "arguments": '{"path":"README.md"}',
        },
    )
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse(
            "",
            (read_call,),
            provider_items=replay_items,
            usage=TokenUsage(11, 3),
        ),
        LLMResponse("README says hello.", usage=TokenUsage(14, 6)),
    ]

    first = runner.invoke(
        app,
        ["chat", "--tools", "--no-stream"],
        input="Inspect README\n/status\n/sessions\n/exit\n",
    )
    assert first.exit_code == 0
    assert "README says hello." in first.stdout
    assert "Persistence: saved (auto-save on)" in first.stdout
    assert "Reported tokens: 25 input, 9 output, 34 total" in first.stdout
    assert "Saved sessions (1):" in first.stdout
    assert SECRET_KEY not in first.output
    assert SECRET_URL not in first.output

    # Workspace directory must remain clean (no session files written inside repo).
    assert sorted(p.name for p in tmp_path.iterdir()) == ["README.md"]

    store = SessionStore()
    saved_sessions = store.list_sessions(mode="tools", workspace_root=tmp_path)
    assert len(saved_sessions) == 1
    session_id = saved_sessions[0].session_id
    raw_file = store.path_for(session_id).read_text(encoding="utf-8")
    assert SECRET_KEY not in raw_file
    assert SECRET_URL not in raw_file

    # Offline `mini-agent sessions` lists the saved session without API credentials.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    listed = runner.invoke(app, ["sessions", "--workspace", "."])
    assert listed.exit_code == 0
    assert session_id in listed.stdout
    assert '"Inspect README"' in listed.stdout

    # Restore credentials with a different model and resume via --resume-last.
    monkeypatch.setenv("OPENAI_API_KEY", SECRET_KEY)
    monkeypatch.setenv("OPENAI_MODEL", "next-model")
    write_call = ToolCall("w1", "write", {"path": "out.txt", "content": "approved"})
    dup_call = ToolCall("r1", "read", {"path": "README.md"})
    terminal.return_value = "yes"
    generate.reset_mock()
    generate.side_effect = [
        # Reusing old call_id "r1" after resume must still be rejected.
        LLMResponse("", (dup_call,)),
        # New write call must still require fresh interactive approval.
        LLMResponse("", (write_call,)),
        LLMResponse("Wrote out.txt.", usage=TokenUsage(9, 4)),
    ]

    resumed = runner.invoke(
        app,
        ["chat", "--tools", "--resume-last", "--no-stream"],
        input="try dup\nwrite file\n/exit\n",
    )
    assert resumed.exit_code == 0
    assert "Note: Session was last saved with model" in resumed.stderr
    assert "Duplicate tool call ID." in resumed.stderr
    assert "Wrote out.txt." in resumed.stdout
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "approved"
    assert terminal.call_count == 1

    # Verify restored history included original AgentStep + provider_items.
    sent_history = generate.call_args_list[0].args[0]
    assert sent_history[1] == Message("user", "Inspect README")
    assert isinstance(sent_history[2], AgentStep)
    assert sent_history[2].response.provider_items == replay_items
    assert sent_history[3] == Message("assistant", "README says hello.")
    assert sent_history[4] == Message("user", "try dup")

    # Updated checkpoint has 2 turns and cumulative usage (25+9, 9+4).
    updated = store.load(session_id)
    assert updated.summary.turn_count == 2
    assert updated.summary.usage == TokenUsage(34, 13)
    assert updated.summary.model == "next-model"


def test_plain_chat_persistence_resume_and_mode_isolation(provider: Mock) -> None:
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("First reply", usage=TokenUsage(5, 2)),
    ]
    first = runner.invoke(
        app,
        ["chat", "--system", "Be concise", "--no-stream"],
        input="Hello plain\n/compact\n/status\n/exit\n",
    )
    assert first.exit_code == 0
    assert "Compaction is only available in chat --tools." in first.stderr
    assert "Mode: chat" in first.stdout
    assert "Persistence: saved (auto-save on)" in first.stdout

    store = SessionStore()
    chat_sessions = store.list_sessions(mode="chat")
    assert len(chat_sessions) == 1
    chat_id = chat_sessions[0].session_id

    # Resuming a plain chat session with --tools must be refused.
    wrong_mode = runner.invoke(app, ["chat", "--tools", "--resume", chat_id])
    assert wrong_mode.exit_code == 1
    assert "Omit --tools" in wrong_mode.stderr

    # Resuming in plain chat continues with the saved system message and history.
    generate.reset_mock()
    generate.side_effect = [LLMResponse("Second reply", usage=TokenUsage(7, 3))]
    resumed = runner.invoke(
        app,
        ["chat", "--resume", chat_id, "--no-stream"],
        input="Follow up\n/exit\n",
    )
    assert resumed.exit_code == 0
    assert "Resumed session" in resumed.stderr
    assert "Second reply" in resumed.stdout
    assert generate.call_args.args[0] == (
        Message("system", "Be concise"),
        Message("user", "Hello plain"),
        Message("assistant", "First reply"),
        Message("user", "Follow up"),
    )


def test_tools_session_cannot_resume_in_plain_chat_or_other_workspace(
    provider: Mock, tmp_path: Path
) -> None:
    ws_a = tmp_path / "repo-a"
    ws_b = tmp_path / "repo-b"
    ws_a.mkdir()
    ws_b.mkdir()
    provider.return_value.generate.return_value = LLMResponse("Done A")
    first = runner.invoke(
        app,
        ["chat", "--tools", "--workspace", str(ws_a), "--no-stream"],
        input="Work in A\n/exit\n",
    )
    assert first.exit_code == 0
    session_id = SessionStore().list_sessions(mode="tools")[0].session_id

    # Plain chat must NEVER load a tool session.
    plain_try = runner.invoke(app, ["chat", "--resume", session_id])
    assert plain_try.exit_code == 1
    assert "Re-run with --tools" in plain_try.stderr

    # Different workspace must be refused with guidance.
    wrong_ws = runner.invoke(
        app, ["chat", "--tools", "--workspace", str(ws_b), "--resume", session_id]
    )
    assert wrong_ws.exit_code == 1
    assert "different workspace" in wrong_ws.stderr
    assert str(ws_a.resolve()) in wrong_ws.stderr


def test_no_save_manual_save_clear_and_failed_turns(provider: Mock) -> None:
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("First"),
        LLMTimeoutError("timeout"),
        LLMResponse("After clear"),
    ]
    # 1) --no-save skips auto-save; /save with 0 turns errors cleanly; /save after turn persists.
    res = runner.invoke(
        app,
        ["chat", "--tools", "--no-save", "--no-stream"],
        input="/save\nhello\n/save\nfail turn\n/clear\nfresh\n/exit\n",
    )
    assert res.exit_code == 0
    assert "No completed turns to save yet." in res.stderr
    assert "Saved session" in res.stdout
    assert "Turn not saved to conversation history." in res.stderr

    store = SessionStore()
    saved = store.list_sessions(mode="tools")
    # Only the manually saved session exists; after /clear with --no-save, nothing else saved.
    assert len(saved) == 1
    original_id = saved[0].session_id
    original_bytes = store.path_for(original_id).read_bytes()
    assert store.load(original_id).summary.turn_count == 1

    # 2) Resuming with --no-save must not overwrite the original checkpoint.
    generate.reset_mock()
    generate.side_effect = [LLMResponse("Branched reply")]
    branched = runner.invoke(
        app,
        ["chat", "--tools", "--resume", original_id, "--no-save", "--no-stream"],
        input="Branch question\n/exit\n",
    )
    assert branched.exit_code == 0
    assert "Branched reply" in branched.stdout
    assert store.path_for(original_id).read_bytes() == original_bytes
    assert len(store.list_sessions(mode="tools")) == 1


def test_clear_preserves_old_checkpoint_and_starts_new_session(provider: Mock) -> None:
    provider.return_value.generate.side_effect = [
        LLMResponse("First session reply"),
        LLMResponse("Second session reply"),
    ]
    res = runner.invoke(
        app,
        ["chat", "--tools", "--no-stream"],
        input="first topic\n/clear\nsecond topic\n/exit\n",
    )
    assert res.exit_code == 0
    saved = SessionStore().list_sessions(mode="tools")
    assert len(saved) == 2
    previews = {item.preview for item in saved}
    assert previews == {"first topic", "second topic"}


def test_manual_compact_command_updates_context_and_saved_checkpoint(
    provider: Mock, tmp_path: Path
) -> None:
    (tmp_path / "big.txt").write_text("line of text\n" * 150, encoding="utf-8")
    read_call = ToolCall("r1", "read", {"path": "big.txt"})
    provider.return_value.generate.side_effect = [
        LLMResponse("", (read_call,)),
        LLMResponse("Read big file."),
        LLMResponse("Second reply."),
    ]
    res = runner.invoke(
        app,
        ["chat", "--tools", "--no-stream"],
        input="/compact\nread big\n/compact\nsecond\n/compact\n/compact\n/exit\n",
    )
    assert res.exit_code == 0
    assert res.stdout.count("Nothing older to compact.") == 3
    assert res.stdout.count("Compacted history:") == 1

    store = SessionStore()
    session_id = store.list_sessions(mode="tools")[0].session_id
    reloaded = store.load(session_id)
    assert reloaded.summary.turn_count == 1
    assert reloaded.summary.preview == "read big"
    assert reloaded.seen_call_ids == frozenset({"r1"})
    # Compacted summary message sits right after system message.
    assert isinstance(reloaded.history[1], Message)
    assert reloaded.history[1].role == "assistant"
    assert "Earlier conversation turns were compacted" in reloaded.history[1].content


def test_sessions_listing_escapes_untrusted_metadata(
    provider: Mock, tmp_path: Path
) -> None:
    store = SessionStore()
    evil_ws = tmp_path / "ws"
    evil_ws.mkdir()
    store.save(
        SessionRecord(
            summary=SessionSummary(
                session_id="20261214-070000-deadbeef",
                mode="tools",
                created_at="2026-12-14T07:00:00Z",
                updated_at="2026-12-14T07:00:00Z",
                workspace_root=str(evil_ws.resolve()),
                model="[red]bad\x1b[2J\u202e",
                turn_count=1,
                usage=None,
                preview="[bold]hi\x1b[2J\u202e",
            ),
            history=(
                Message("user", "hi"),
                Message("assistant", "ok"),
            ),
        )
    )
    res = runner.invoke(app, ["sessions"])
    assert res.exit_code == 0
    assert "\x1b[2J" not in res.stdout
    assert "\u202e" not in res.stdout
    assert r"\u001b[2J\u202e" in res.stdout

    # Corrupt explicit resume fails with exit 1 and safe error.
    (store.sessions_dir / "corrupt-one.jsonl").write_text(
        json.dumps({"type": "session", "version": SCHEMA_VERSION}) + "\n",
        encoding="utf-8",
    )
    bad = runner.invoke(app, ["chat", "--tools", "--resume", "corrupt-one"])
    assert bad.exit_code == 1
    assert "Error:" in bad.stderr
    assert "Traceback" not in bad.output


def test_session_approvals_never_persisted_and_resume_starts_empty(
    provider: Mock, terminal: Mock, tmp_path: Path, isolate_session_storage: Path
) -> None:
    first_write = ToolCall("w1", "write", {"path": "first.txt", "content": "one"})
    second_write = ToolCall("w2", "write", {"path": "second.txt", "content": "two"})
    terminal.return_value = "a"
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (first_write,)),
        LLMResponse("First done"),
    ]

    first = runner.invoke(
        app,
        ["chat", "--tools", "--no-stream"],
        input="write first\n/status\n/exit\n",
    )
    assert first.exit_code == 0
    assert "Tool mode: edit" in first.stdout
    assert "Session approvals: 1 active (in-memory only)" in first.stdout

    store = SessionStore()
    saved_sessions = store.list_sessions(mode="tools", workspace_root=tmp_path)
    assert len(saved_sessions) == 1
    session_raw = store.path_for(saved_sessions[0].session_id).read_text(
        encoding="utf-8"
    )
    for forbidden in (
        "SessionApproval",
        "allow_session",
        "approved_by_session",
        "execution_mode",
        "session_approval_count",
    ):
        assert forbidden not in session_raw
    history_raw = (isolate_session_storage / "input_history.jsonl").read_text(
        encoding="utf-8"
    )
    assert "SessionApproval" not in history_raw
    assert "allow_session" not in history_raw

    # Resuming must start with zero active session approvals and prompt freshly.
    terminal.reset_mock()
    terminal.return_value = "n"
    generate.reset_mock()
    generate.side_effect = [
        LLMResponse("", (second_write,)),
        LLMResponse("Denied after resume"),
    ]
    resumed = runner.invoke(
        app,
        ["chat", "--tools", "--resume-last", "--no-stream"],
        input="/status\n/permissions\ntry second\n/exit\n",
    )
    assert resumed.exit_code == 0
    assert "Tool mode: edit" in resumed.stdout
    assert "Session approvals: 0 active (in-memory only)" in resumed.stdout
    assert "Session approvals (in-memory only): none." in resumed.stdout
    assert "1. write  denied" in resumed.stderr
    assert not (tmp_path / "second.txt").exists()
    assert terminal.call_count == 1
