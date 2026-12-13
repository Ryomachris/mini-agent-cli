from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from mini_agent_cli.agent import AgentSession, AgentStopReason
from mini_agent_cli.llm import (
    AgentStep,
    HistoryItem,
    LLMError,
    LLMResponse,
    LLMTimeoutError,
    Message,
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
    monkeypatch.setattr("subprocess.run", Mock(side_effect=AssertionError))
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
