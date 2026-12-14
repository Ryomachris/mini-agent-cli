import pytest

from mini_agent_cli.context import (
    ContextLimitError,
    compact_history,
    context_bytes,
    fit_context,
)
from mini_agent_cli.llm import AgentStep, LLMResponse, Message, ToolCall, ToolOutput
from mini_agent_cli.tool_types import ToolDefinition

_TOOLS: tuple[ToolDefinition, ...] = (
    {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
)


def _step(call_id: str, *, output: str, replay: str = "") -> AgentStep:
    return AgentStep(
        LLMResponse(
            "",
            (ToolCall(call_id, "read_file", {"path": "tool-argument"}),),
            ({"type": "reasoning", "opaque": replay},),
        ),
        (ToolOutput(call_id, output),),
    )


def test_context_bytes_includes_utf8_tools_steps_and_provider_replay() -> None:
    ascii_message = (Message("user", "A"),)
    chinese_message = (Message("user", "中"),)
    base = context_bytes(ascii_message, (), ())
    assert context_bytes(chinese_message, (), ()) == base + 2
    with_tools = context_bytes(ascii_message, (), _TOOLS)
    assert with_tools > base
    step = _step("id", output="{}", replay="A")
    larger_step = _step("id", output="{}", replay="中")
    with_step = context_bytes(ascii_message, (step,), _TOOLS)
    assert with_step > with_tools
    assert context_bytes(ascii_message, (larger_step,), _TOOLS) == with_step + 2
    assert (
        context_bytes(
            ascii_message, (_step("id", output='{"a":1}', replay="A"),), _TOOLS
        )
        > with_step
    )


def test_context_compacts_oldest_complete_turn_without_raw_tool_data() -> None:
    system = Message("system", "System instructions")
    oldest = (
        Message("user", "Earlier question"),
        _step("old", output="tool-output" * 100, replay="replay-secret"),
        Message("assistant", "Earlier answer"),
    )
    recent = (
        Message("user", "Recent question"),
        _step("recent", output='{"result":"recent"}'),
        Message("assistant", "Recent answer"),
    )
    current = Message("user", "Current question")
    steps = (_step("current", output='{"result":"current"}'),)
    messages = (system, *oldest, *recent, current)
    limit = context_bytes((system, *recent, current), steps, _TOOLS) + 200

    fitted = fit_context(messages, steps, _TOOLS, limit)

    assert fitted[0] is system
    assert fitted[2:] == (*recent, current)
    assert all(
        actual is expected
        for actual, expected in zip(fitted[2:], (*recent, current), strict=True)
    )
    summary = fitted[1]
    assert isinstance(summary, Message)
    assert summary.role == "assistant"
    assert "Earlier question" in summary.content
    assert "Earlier answer" in summary.content
    assert "omitted" in summary.content
    assert "tool-output" not in summary.content
    assert "replay-secret" not in summary.content
    assert "tool-argument" not in summary.content
    assert context_bytes(fitted, steps, _TOOLS) <= limit
    assert fit_context(fitted, steps, _TOOLS, limit) == fitted


def test_recompaction_keeps_a_single_bounded_summary() -> None:
    old_user = Message("user", "Oldest question")
    recent_user = Message("user", "Recent question")
    current = Message("user", "Current question")
    answer = Message("assistant", "Impossibly long answer " * 300)
    initial_limit = context_bytes((recent_user, answer, current), (), ()) + 400
    first = fit_context(
        (old_user, answer, recent_user, answer, current), (), (), initial_limit
    )
    next_user = Message("user", "Next question")
    second = fit_context((*first, answer, next_user), (), (), 700)

    assert len(second) == 2
    assert second[-1] is next_user
    summary = second[0]
    assert isinstance(summary, Message)
    assert summary.role == "assistant"
    assert summary.content.count("Earlier conversation turns") == 1
    assert "Current question" in summary.content
    assert len(summary.content) < 700


def test_context_drops_summary_before_rejecting_mandatory_input() -> None:
    system = Message("system", "Instructions")
    current = Message("user", "Current question")
    steps = (_step("current", output="Current output"),)
    mandatory = (system, current)
    old_turn = (Message("user", "Old question"), Message("assistant", "Old answer"))
    limit = context_bytes(mandatory, steps, _TOOLS)
    assert fit_context((system, *old_turn, current), steps, _TOOLS, limit) == mandatory
    with pytest.raises(ContextLimitError, match="active turn"):
        fit_context(mandatory, steps, _TOOLS, limit - 1)


def test_compact_history_summarizes_older_turns_and_is_idempotent() -> None:
    system = Message("system", "System instructions")
    turn1 = (
        Message("user", "First question"),
        _step("c1", output="huge-tool-output" * 50, replay="secret-replay"),
        Message("assistant", "First answer"),
    )
    turn2 = (
        Message("user", "Second question"),
        _step("c2", output='{"ok":true}'),
        Message("assistant", "Second answer"),
    )
    history = (system, *turn1, *turn2)

    compacted = compact_history(history, _TOOLS, 100_000, keep_recent_turns=1)

    assert compacted[0] is system
    assert compacted[2:] == turn2
    summary = compacted[1]
    assert isinstance(summary, Message)
    assert summary.role == "assistant"
    assert "First question" in summary.content
    assert "First answer" in summary.content
    assert "huge-tool-output" not in summary.content
    assert "secret-replay" not in summary.content
    assert context_bytes(compacted, (), _TOOLS) < context_bytes(history, (), _TOOLS)
    # Compacting again with only 1 recent turn left is a no-op.
    assert compact_history(compacted, _TOOLS, 100_000, keep_recent_turns=1) == compacted

    # Tight budget drops the summary rather than failing.
    tight_limit = context_bytes((system, *turn2), (), _TOOLS)
    assert compact_history(history, _TOOLS, tight_limit, keep_recent_turns=1) == (
        system,
        *turn2,
    )

    with pytest.raises(ValueError, match="keep_recent_turns"):
        compact_history(history, _TOOLS, 100_000, keep_recent_turns=-1)
    with pytest.raises(ValueError, match="keep_recent_turns"):
        compact_history(history, _TOOLS, 100_000, keep_recent_turns=True)
