from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from mini_agent_cli.agent import (
    AgentEvent,
    AgentSession,
    AgentStopReason,
    RequestFinishedEvent,
    RequestStartedEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
)
from mini_agent_cli.checkpoints import WorkspaceCheckpointStore
from mini_agent_cli.llm import (
    AgentStep,
    HistoryItem,
    LLMError,
    LLMResponse,
    LLMTimeoutError,
    Message,
    TextDeltaHandler,
    TokenUsage,
    ToolCall,
)
from mini_agent_cli.tool_executor import ExecutionStatus, ToolExecutor
from mini_agent_cli.tool_registry import ToolRegistry
from mini_agent_cli.tool_types import ToolDefinition
from mini_agent_cli.tools import WorkspaceTools


class SessionScript:
    def __init__(self, *responses: LLMResponse | BaseException) -> None:
        self.responses = iter(responses)
        self.messages: list[tuple[HistoryItem, ...]] = []
        self.steps: list[tuple[AgentStep, ...]] = []
        self.tools: list[tuple[ToolDefinition, ...]] = []

    def generate(
        self,
        messages: Sequence[HistoryItem],
        *,
        tools: Sequence[ToolDefinition],
        steps: Sequence[AgentStep],
    ) -> LLMResponse:
        self.messages.append(tuple(messages))
        self.tools.append(tuple(tools))
        self.steps.append(tuple(steps))
        item = next(self.responses)
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ToolRegistry:
    monkeypatch.setattr(
        "mini_agent_cli.tools.run_bounded", Mock(side_effect=AssertionError)
    )
    return ToolRegistry(WorkspaceTools(tmp_path))


@pytest.mark.parametrize("blank", ["", " \t\n"])
def test_reject_blank_system_and_prompt(blank: str) -> None:
    executor = Mock(spec=ToolExecutor)
    with pytest.raises(ValueError, match="System message"):
        AgentSession(SessionScript(), tools=[], executor=executor, system_message=blank)
    session = AgentSession(SessionScript(), tools=[], executor=executor)
    with pytest.raises(ValueError, match="Message"):
        session.send(blank)
    assert session.history == ()
    assert session.last_outcomes == ()


@pytest.mark.parametrize("limit", [0, -1, True, False])
def test_reject_invalid_max_requests(limit: int) -> None:
    with pytest.raises(ValueError, match="max_requests"):
        AgentSession(
            SessionScript(),
            tools=[],
            executor=Mock(spec=ToolExecutor),
            max_requests=limit,
        )


def test_multi_turn_history_per_turn_quota_and_defensive_copies(
    registry: ToolRegistry, tmp_path: Path
) -> None:
    (tmp_path / "README.md").write_text("Hello world", encoding="utf-8")
    read_call = ToolCall("r1", "read", {"path": "README.md"})
    write_call = ToolCall("w1", "write", {"path": "notes.txt", "content": "ok"})
    provider = SessionScript(
        LLMResponse("Reading...", (read_call,)),
        LLMResponse("First answer"),
        LLMResponse("", (write_call,)),
        LLMResponse("Second answer"),
    )
    offered = [t for t in registry.list_tools() if t["name"] in {"read", "write"}]
    executor = ToolExecutor(registry, approval_handler=lambda _: True)
    # max_requests=2 applies independently to each turn (each turn uses 2 requests).
    session = AgentSession(
        provider,
        tools=offered,
        executor=executor,
        max_requests=2,
        system_message="System rules",
    )
    offered.clear()

    first = session.send("Read it")
    assert first.stop_reason is AgentStopReason.COMPLETED
    assert first.request_count == 2
    assert [o.status for o in first.outcomes] == [ExecutionStatus.EXECUTED]
    assert session.last_outcomes == first.outcomes

    # Mutating a snapshot from session.history must not mutate internal state.
    snapshot = session.history
    assert len(snapshot) == 4
    assert isinstance(snapshot[2], AgentStep)
    snapshot[2].response.tool_calls[0].arguments["path"] = "tampered.txt"

    second = session.send("Write note")
    assert second.stop_reason is AgentStopReason.COMPLETED
    assert second.request_count == 2
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "ok"

    # Turn 2 received system + Turn 1 user + Turn 1 untampered AgentStep + Turn 1 answer + Turn 2 user.
    turn2_history = provider.messages[2]
    assert turn2_history[0] == Message("system", "System rules")
    assert turn2_history[1] == Message("user", "Read it")
    assert isinstance(turn2_history[2], AgentStep)
    assert turn2_history[2].response.tool_calls[0].arguments == {"path": "README.md"}
    assert turn2_history[3] == Message("assistant", "First answer")
    assert turn2_history[4] == Message("user", "Write note")


def test_duplicate_call_id_across_committed_turns_and_clear(
    registry: ToolRegistry, tmp_path: Path
) -> None:
    (tmp_path / "README.md").write_text("hi", encoding="utf-8")
    call_r1 = ToolCall("dup", "read", {"path": "README.md"})
    provider = SessionScript(
        LLMResponse("", (call_r1,)),
        LLMResponse("Turn 1 done"),
        LLMResponse("", (call_r1,)),
        LLMResponse("", (call_r1,)),
        LLMResponse("After clear done"),
    )
    executor = Mock(wraps=ToolExecutor(registry))
    session = AgentSession(
        provider,
        tools=registry.list_tools()[:1],
        executor=executor,
        system_message="Sys",
    )

    assert session.send("Turn 1").stop_reason is AgentStopReason.COMPLETED
    assert executor.execute.call_count == 1
    committed = session.history

    duplicate = session.send("Turn 2 reuses dup")
    assert duplicate.stop_reason is AgentStopReason.INVALID_RESPONSE
    assert duplicate.error == "Duplicate tool call ID."
    assert executor.execute.call_count == 1
    assert session.history == committed

    session.clear()
    assert session.history == (Message("system", "Sys"),)
    assert session.last_outcomes == ()

    after_clear = session.send("Turn 3 after clear")
    assert after_clear.stop_reason is AgentStopReason.COMPLETED
    assert after_clear.answer == "After clear done"
    assert executor.execute.call_count == 2


@pytest.mark.parametrize(
    ("followup", "expected_reason"),
    [
        (
            LLMResponse("", (ToolCall("w2", "write", {"path": "b", "content": "2"}),)),
            AgentStopReason.MAX_REQUESTS,
        ),
        (LLMTimeoutError("timeout"), AgentStopReason.PROVIDER_ERROR),
        (LLMResponse("   "), AgentStopReason.INVALID_RESPONSE),
    ],
)
def test_incomplete_turn_rolls_back_history_but_preserves_outcomes_and_files(
    registry: ToolRegistry,
    tmp_path: Path,
    followup: LLMResponse | LLMError,
    expected_reason: AgentStopReason,
) -> None:
    write_first = ToolCall("w1", "write", {"path": "a.txt", "content": "persisted"})
    provider = SessionScript(
        LLMResponse("Initial ok"),
        LLMResponse("", (write_first,)),
        followup,
        LLMResponse("Recovered"),
    )
    limit = 2 if expected_reason is AgentStopReason.MAX_REQUESTS else 3
    executor = ToolExecutor(registry, approval_handler=lambda _: True)
    session = AgentSession(
        provider,
        tools=[t for t in registry.list_tools() if t["name"] == "write"],
        executor=executor,
        max_requests=limit,
    )

    assert session.send("Hello").stop_reason is AgentStopReason.COMPLETED
    before = session.history

    incomplete = session.send("Mutate then fail")
    assert incomplete.stop_reason is expected_reason
    assert len(incomplete.outcomes) == 1
    assert incomplete.outcomes[0].status is ExecutionStatus.EXECUTED
    assert session.last_outcomes == incomplete.outcomes
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "persisted"
    assert session.history == before

    recovered = session.send("Continue cleanly")
    assert recovered.stop_reason is AgentStopReason.COMPLETED
    assert recovered.answer == "Recovered"
    assert provider.messages[-1] == (*before, Message("user", "Continue cleanly"))


def test_interrupt_copying_history_clears_previous_outcomes(
    registry: ToolRegistry, tmp_path: Path
) -> None:
    (tmp_path / "note").write_text("hello", encoding="utf-8")
    read = ToolCall("r1", "read", {"path": "note"})
    provider = SessionScript(LLMResponse("", (read,)), LLMResponse("Done"))
    session = AgentSession(
        provider, tools=registry.list_tools(), executor=ToolExecutor(registry)
    )
    session.send("Read note")
    assert session.last_outcomes
    before = session.history

    with (
        patch("mini_agent_cli.agent.deepcopy", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        session.send("Next")

    assert session.last_outcomes == ()
    assert session.history == before


def test_keyboard_interrupt_mid_turn_rolls_back_and_records_partial_outcomes(
    registry: ToolRegistry, tmp_path: Path
) -> None:
    write_first = ToolCall("w1", "write", {"path": "partial.txt", "content": "saved"})
    provider = SessionScript(
        LLMResponse("Ready"),
        LLMResponse("", (write_first,)),
        KeyboardInterrupt(),
        LLMResponse("Still alive"),
    )
    executor = ToolExecutor(registry, approval_handler=lambda _: True)
    session = AgentSession(
        provider,
        tools=[t for t in registry.list_tools() if t["name"] == "write"],
        executor=executor,
    )

    assert session.send("Start").stop_reason is AgentStopReason.COMPLETED
    before = session.history

    with pytest.raises(KeyboardInterrupt):
        session.send("Interrupt after write")

    assert (tmp_path / "partial.txt").read_text(encoding="utf-8") == "saved"
    assert len(session.last_outcomes) == 1
    assert session.last_outcomes[0].name == "write"
    assert session.last_outcomes[0].status is ExecutionStatus.EXECUTED
    assert session.history == before

    resumed = session.send("Next turn")
    assert resumed.stop_reason is AgentStopReason.COMPLETED
    assert resumed.answer == "Still alive"
    assert provider.messages[-1] == (*before, Message("user", "Next turn"))


def test_compaction_only_commits_on_success() -> None:
    provider = SessionScript(
        LLMResponse("long" * 600),
        LLMError("failure"),
        LLMResponse("ok", usage=TokenUsage(6, 1)),
    )
    session = AgentSession(
        provider,
        tools=[],
        executor=Mock(spec=ToolExecutor),
        system_message="rules",
        max_context_bytes=650,
    )
    session.send("initial")
    original = session.history
    failure = session.send("retry")
    assert (
        failure.context_compacted
        and failure.stop_reason is AgentStopReason.PROVIDER_ERROR
    )
    assert session.history == original
    success = session.send("retry")
    assert success.context_compacted and success.usage == TokenUsage(6, 1)
    assert provider.messages[-1] == provider.messages[-2]
    assert session.history == (*provider.messages[-1], Message("assistant", "ok"))
    assert session.history[0] == Message("system", "rules")
    assert session.history[-2] == Message("user", "retry")
    session.clear()
    assert session.history == (Message("system", "rules"),)


def test_compacted_turn_ids_still_cannot_be_reused(registry: ToolRegistry) -> None:
    read = ToolCall("old", "read", {"path": "notes.txt"})
    provider = SessionScript(
        LLMResponse("", (read,)),
        LLMResponse("x" * 5000),
        LLMResponse("second"),
        LLMResponse("", (read,)),
    )
    executor = Mock(wraps=ToolExecutor(registry))
    session = AgentSession(
        provider,
        tools=registry.list_tools()[:1],
        executor=executor,
        max_context_bytes=2500,
    )
    assert session.send("first").stop_reason is AgentStopReason.COMPLETED
    assert session.send("second").context_compacted
    assert not any(isinstance(item, AgentStep) for item in session.history)
    assert session.send("third").stop_reason is AgentStopReason.INVALID_RESPONSE
    executor.execute.assert_called_once()


def test_session_emits_per_turn_events_with_reset_counters(
    registry: ToolRegistry, tmp_path: Path
) -> None:
    (tmp_path / "README.md").write_text("hi", encoding="utf-8")
    events: list[AgentEvent] = []
    provider = SessionScript(
        LLMResponse("", (ToolCall("r1", "read", {"path": "README.md"}),)),
        LLMResponse("First"),
        LLMResponse("", (ToolCall("r2", "read", {"path": "README.md"}),)),
        LLMResponse("Second"),
    )
    session = AgentSession(
        provider,
        tools=registry.list_tools()[:1],
        executor=ToolExecutor(registry),
        max_requests=3,
        max_tool_calls=5,
        on_event=events.append,
    )

    assert session.send("turn 1").stop_reason is AgentStopReason.COMPLETED
    first_turn = list(events)
    events.clear()
    session.clear()
    assert session.send("turn 2").stop_reason is AgentStopReason.COMPLETED

    for turn_events, expected_call_id in ((first_turn, "r1"), (events, "r2")):
        assert [type(event) for event in turn_events] == [
            RequestStartedEvent,
            RequestFinishedEvent,
            ToolStartedEvent,
            ToolFinishedEvent,
            RequestStartedEvent,
            RequestFinishedEvent,
        ]
        assert turn_events[0] == RequestStartedEvent(request_number=1, max_requests=3)
        assert turn_events[2] == ToolStartedEvent(
            call_index=1, max_tool_calls=5, call_id=expected_call_id, name="read"
        )
        assert turn_events[4] == RequestStartedEvent(request_number=2, max_requests=3)


def test_session_streams_across_tool_steps_and_rolls_back_on_error(
    registry: ToolRegistry, tmp_path: Path
) -> None:
    (tmp_path / "README.md").write_text("hi", encoding="utf-8")

    class StreamingSessionProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            messages: Sequence[HistoryItem],
            *,
            tools: Sequence[ToolDefinition],
            steps: Sequence[AgentStep],
            on_text_delta: TextDeltaHandler | None = None,
        ) -> LLMResponse:
            assert messages and tools
            self.calls += 1
            if self.calls == 1:
                if on_text_delta is not None:
                    on_text_delta("Check ")
                return LLMResponse(
                    "Check ", (ToolCall("r1", "read", {"path": "README.md"}),)
                )
            if self.calls == 2:
                assert len(steps) == 1
                if on_text_delta is not None:
                    on_text_delta("Summary")
                return LLMResponse("Summary")
            if on_text_delta is not None:
                on_text_delta("Partial")
            raise LLMTimeoutError("late timeout")

    deltas: list[str] = []
    session = AgentSession(
        StreamingSessionProvider(),
        tools=registry.list_tools()[:1],
        executor=ToolExecutor(registry),
        on_text_delta=deltas.append,
    )
    first = session.send("Read README")
    assert first.stop_reason is AgentStopReason.COMPLETED
    assert deltas == ["Check ", "Summary"]
    committed = session.history

    failed = session.send("Fail next")
    assert failed.stop_reason is AgentStopReason.PROVIDER_ERROR
    assert deltas == ["Check ", "Summary", "Partial"]
    assert session.history == committed


def test_session_restores_initial_state_tracks_usage_and_compacts(
    registry: ToolRegistry, tmp_path: Path
) -> None:
    (tmp_path / "README.md").write_text("hello " * 200, encoding="utf-8")
    read_call = ToolCall("r1", "read", {"path": "README.md"})
    first_provider = SessionScript(
        LLMResponse("", (read_call,), usage=TokenUsage(10, 4)),
        LLMResponse("First answer", usage=TokenUsage(20, 6)),
        LLMResponse("Second answer", usage=TokenUsage(15, 5)),
    )
    offered = [t for t in registry.list_tools() if t["name"] == "read"]
    original = AgentSession(
        first_provider,
        tools=offered,
        executor=ToolExecutor(registry),
        system_message="System rules",
    )
    assert original.send("First").stop_reason is AgentStopReason.COMPLETED
    assert original.send("Second").stop_reason is AgentStopReason.COMPLETED
    assert original.total_usage == TokenUsage(45, 15)
    assert original.turn_count() == 2
    assert original.seen_call_ids == frozenset({"r1"})

    compacted = original.compact()
    assert compacted is not None
    before_bytes, after_bytes = compacted
    assert after_bytes < before_bytes
    assert original.compact() is None
    # Seen call IDs survive manual compaction.
    assert original.seen_call_ids == frozenset({"r1"})

    # Restoring into a new AgentSession preserves history, system, usage and call IDs.
    resumed_provider = SessionScript(
        LLMResponse("", (ToolCall("r1", "read", {"path": "README.md"}),)),
        LLMResponse("Third answer", usage=TokenUsage(5, 3)),
    )
    resumed = AgentSession(
        resumed_provider,
        tools=offered,
        executor=ToolExecutor(registry),
        initial_history=original.history,
        initial_seen_call_ids=original.seen_call_ids,
        initial_usage=original.total_usage,
    )
    dup = resumed.send("Reuse old call id")
    assert dup.stop_reason is AgentStopReason.INVALID_RESPONSE
    assert dup.error == "Duplicate tool call ID."

    ok = resumed.send("Continue")
    assert ok.stop_reason is AgentStopReason.COMPLETED
    assert resumed.total_usage == TokenUsage(50, 18)

    resumed.clear()
    assert resumed.history == (Message("system", "System rules"),)
    assert resumed.total_usage is None
    assert resumed.seen_call_ids == frozenset()


def test_session_rejects_invalid_initial_history(registry: ToolRegistry) -> None:
    executor = ToolExecutor(registry)
    with pytest.raises(ValueError, match="Cannot specify both"):
        AgentSession(
            SessionScript(),
            tools=[],
            executor=executor,
            system_message="Sys",
            initial_history=(Message("user", "hi"),),
        )
    with pytest.raises(ValueError, match="start of history"):
        AgentSession(
            SessionScript(),
            tools=[],
            executor=executor,
            initial_history=(Message("user", "hi"), Message("system", "late")),
        )
    with pytest.raises(ValueError, match="blank"):
        AgentSession(
            SessionScript(),
            tools=[],
            executor=executor,
            initial_history=(Message("user", "   "),),
        )
    with pytest.raises(ValueError, match="initial_seen_call_ids"):
        AgentSession(
            SessionScript(),
            tools=[],
            executor=executor,
            initial_history=(Message("user", "hi"),),
            initial_seen_call_ids=(" ",),
        )


def test_session_tools_provider_updates_advertised_tools_and_context(
    registry: ToolRegistry, tmp_path: Path
) -> None:
    (tmp_path / "notes.txt").write_text("hello " * 250, encoding="utf-8")
    read_only = False
    provider = SessionScript(
        LLMResponse(
            "", (ToolCall("w1", "write", {"path": "out.txt", "content": "ok"}),)
        ),
        LLMResponse("First done"),
        LLMResponse(
            "", (ToolCall("w2", "write", {"path": "out2.txt", "content": "no"}),)
        ),
        LLMResponse("", (ToolCall("r1", "read", {"path": "notes.txt"}),)),
        LLMResponse("Second done"),
    )
    executor = ToolExecutor(registry, approval_handler=lambda _: True)
    session = AgentSession(
        provider,
        tools=registry.list_tools(),
        executor=executor,
        max_context_bytes=4500,
        tools_provider=lambda: registry.list_tools(read_only=read_only),
    )

    full_bytes = session.context_size_bytes()
    first = session.send("Write a file")
    assert first.stop_reason is AgentStopReason.COMPLETED
    assert [t["name"] for t in provider.tools[0]] == [
        "read",
        "write",
        "edit",
        "execute",
        "list_dir",
        "glob",
        "grep",
    ]

    read_only = True
    read_only_bytes = session.context_size_bytes()
    assert read_only_bytes < full_bytes

    rejected = session.send("Try write in read-only mode")
    assert rejected.stop_reason is AgentStopReason.INVALID_RESPONSE
    assert rejected.error == "The model requested an unadvertised tool."
    assert [t["name"] for t in provider.tools[2]] == [
        "read",
        "list_dir",
        "glob",
        "grep",
    ]
    assert not (tmp_path / "out2.txt").exists()

    ok = session.send("Read notes")
    assert ok.stop_reason is AgentStopReason.COMPLETED
    assert ok.answer == "Second done"

    compacted = session.compact(keep_recent_turns=1)
    assert compacted is not None
    before_bytes, after_bytes = compacted
    assert after_bytes < before_bytes
    assert session.compact(keep_recent_turns=1) is None


def test_session_compact_uses_tools_provider() -> None:
    tools_large: list[ToolDefinition] = [
        {
            "name": "tool_large",
            "description": "a" * 500,
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        }
    ]
    tools_small: list[ToolDefinition] = [
        {
            "name": "tool_small",
            "description": "b" * 10,
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        }
    ]
    current_tools = tools_small
    provider = SessionScript(
        LLMResponse("x" * 150),
        LLMResponse("y" * 150),
    )
    session = AgentSession(
        provider,
        tools=tools_large,
        executor=Mock(spec=ToolExecutor),
        max_context_bytes=800,
        tools_provider=lambda: current_tools,
    )
    assert session.send("turn 1").stop_reason is AgentStopReason.COMPLETED
    assert not session.send("turn 2").context_compacted
    assert session.turn_count() == 2

    # Switch to large tool definitions so summary message exceeds max_context_bytes.
    current_tools = tools_large
    compacted = session.compact(keep_recent_turns=1)
    assert compacted is not None
    assert compacted[1] < compacted[0]
    assert session.turn_count() == 1
    assert session.history[0] == Message("user", "turn 2")


def test_session_checkpoints_track_committed_incomplete_and_clear(
    registry: ToolRegistry, tmp_path: Path
) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("v0\n", encoding="utf-8")
    store = WorkspaceCheckpointStore(tmp_path)
    executor = ToolExecutor(
        registry, approval_handler=lambda _: True, checkpoints=store
    )
    provider = SessionScript(
        LLMResponse(
            "",
            (
                ToolCall(
                    "e1",
                    "edit",
                    {"path": "notes.txt", "old_text": "v0", "new_text": "v1"},
                ),
            ),
        ),
        LLMResponse("Committed turn"),
        LLMResponse(
            "",
            (
                ToolCall(
                    "w1",
                    "write",
                    {"path": "partial.txt", "content": "incomplete"},
                ),
            ),
        ),
        KeyboardInterrupt(),
    )
    session = AgentSession(
        provider,
        tools=registry.list_tools(),
        executor=executor,
        checkpoints=store,
    )
    assert session.checkpoints is store

    first = session.send("Edit notes")
    assert first.stop_reason is AgentStopReason.COMPLETED
    assert store.turn_count == 1
    assert store.checkpoints[0].committed is True

    with pytest.raises(KeyboardInterrupt):
        session.send("Write then interrupt")

    assert store.turn_count == 2
    assert store.checkpoints[1].committed is False
    assert (tmp_path / "partial.txt").read_text(encoding="utf-8") == "incomplete"

    undo_incomplete = store.undo_last_turn()
    assert undo_incomplete.ok
    assert undo_incomplete.committed is False
    assert undo_incomplete.deleted == ("partial.txt",)
    assert not (tmp_path / "partial.txt").exists()

    session.clear()
    assert store.turn_count == 0
    assert not store.has_changes
    assert notes.read_text(encoding="utf-8") == "v1\n"
