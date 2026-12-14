"""Fit tool-session history into a deterministic UTF-8 JSON budget."""

import json
from collections.abc import Sequence
from dataclasses import asdict

from .llm import AgentStep, HistoryItem, Message
from .tool_types import ToolDefinition

_SUMMARY_NOTICE = (
    "Earlier conversation turns were compacted. Tool details were omitted."
)
_EXCERPT_CHARS = 120
_SUMMARY_EXCERPTS = 3


class ContextLimitError(Exception):
    """The active turn and tool definitions exceed the context budget."""


def _json_bytes(value: object) -> int:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return len(encoded.encode("utf-8", errors="backslashreplace"))


def context_bytes(
    messages: Sequence[HistoryItem],
    steps: Sequence[AgentStep],
    tools: Sequence[ToolDefinition],
) -> int:
    """Measure the provider-neutral input, including opaque replay data."""
    return _json_bytes(
        {
            "messages": [asdict(item) for item in messages],
            "steps": [asdict(step) for step in steps],
            "tools": tuple(tools),
        }
    )


def _turn_excerpts(turn: Sequence[HistoryItem]) -> str:
    return "\n".join(
        f"{item.role}: {' '.join(item.content[:_EXCERPT_CHARS].split())}"
        for item in turn
        if isinstance(item, Message)
    )


def _split_prefix(
    history: tuple[HistoryItem, ...], limit_index: int
) -> tuple[tuple[HistoryItem, ...], Message | None, int]:
    first = history[0] if history else None
    system_count = int(isinstance(first, Message) and first.role == "system")
    system = history[:system_count]
    first_turn = system_count
    previous_summary: Message | None = None
    if first_turn < limit_index:
        first_old_item = history[first_turn]
        if isinstance(first_old_item, Message) and first_old_item.role == "assistant":
            previous_summary = first_old_item
            first_turn += 1
    return system, previous_summary, first_turn


def _build_excerpts(
    history: tuple[HistoryItem, ...],
    starts: Sequence[int],
    end_indices: Sequence[int],
    kept_turn: int,
    previous_summary: Message | None,
) -> list[str]:
    excerpts = [
        _turn_excerpts(history[starts[index] : end_indices[index]])
        for index in range(max(0, kept_turn - _SUMMARY_EXCERPTS), kept_turn)
    ]
    if previous_summary is not None and len(excerpts) < _SUMMARY_EXCERPTS:
        earlier = previous_summary.content.removeprefix(_SUMMARY_NOTICE).strip()
        if earlier:
            excerpts.insert(0, earlier[-(2 * _EXCERPT_CHARS + 20) :])
    return excerpts


def fit_context(
    messages: Sequence[HistoryItem],
    steps: Sequence[AgentStep],
    tools: Sequence[ToolDefinition],
    max_context_bytes: int,
) -> tuple[HistoryItem, ...]:
    """Preserve the active turn and the longest fitting suffix of complete turns."""
    history = tuple(messages)
    if context_bytes(history, steps, tools) <= max_context_bytes:
        return history

    # Session history starts with an optional system message and ends at the
    # current user message. Only the middle portion can be compacted.
    current_index = len(history) - 1
    system, previous_summary, first_turn = _split_prefix(history, current_index)
    current_user = history[-1:]
    used = context_bytes((*system, *current_user), steps, tools)
    if used > max_context_bytes:
        raise ContextLimitError(
            "The active turn and tool definitions exceed the context budget."
        )

    starts = [
        index
        for index, item in enumerate(history[first_turn:current_index], first_turn)
        if isinstance(item, Message) and item.role == "user"
    ]
    kept_from = current_index
    kept_turn = len(starts)
    for start in reversed(starts):
        # The messages array already contains the current user, so every
        # additional item contributes one comma.
        turn_size = sum(
            _json_bytes(asdict(item)) + 1 for item in history[start:kept_from]
        )
        if used + turn_size > max_context_bytes:
            break
        used += turn_size
        kept_from = start
        kept_turn -= 1

    end_indices = [*starts[1:], current_index]
    excerpts = _build_excerpts(
        history, starts, end_indices, kept_turn, previous_summary
    )

    remaining = max_context_bytes - used
    # If the text will not fit, favor newer excerpts, then the omission notice.
    for first_excerpt in range(len(excerpts) + 1):
        content = "\n".join([_SUMMARY_NOTICE, *excerpts[first_excerpt:]])
        summary = Message("assistant", content)
        if _json_bytes(asdict(summary)) + 1 <= remaining:
            return (*system, summary, *history[kept_from:])
    return (*system, *history[kept_from:])


def compact_history(
    messages: Sequence[HistoryItem],
    tools: Sequence[ToolDefinition],
    max_context_bytes: int,
    *,
    keep_recent_turns: int = 1,
) -> tuple[HistoryItem, ...]:
    """Manually compact completed turns older than the most recent turns."""
    if (
        isinstance(keep_recent_turns, bool)
        or not isinstance(keep_recent_turns, int)
        or keep_recent_turns < 0
    ):
        raise ValueError("keep_recent_turns must be a non-negative integer.")
    history = tuple(messages)
    if not history:
        return history

    system, previous_summary, first_turn = _split_prefix(history, len(history))
    starts = [
        index
        for index, item in enumerate(history[first_turn:], first_turn)
        if isinstance(item, Message) and item.role == "user"
    ]
    if len(starts) <= keep_recent_turns:
        return history

    kept_turn = len(starts) - keep_recent_turns
    kept_from = starts[kept_turn] if keep_recent_turns > 0 else len(history)
    kept_tail = history[kept_from:]
    end_indices = [*starts[1:], len(history)]
    excerpts = _build_excerpts(
        history, starts, end_indices, kept_turn, previous_summary
    )

    for first_excerpt in range(len(excerpts) + 1):
        content = "\n".join([_SUMMARY_NOTICE, *excerpts[first_excerpt:]])
        summary = Message("assistant", content)
        candidate = (*system, summary, *kept_tail)
        if context_bytes(candidate, (), tools) <= max_context_bytes:
            return candidate
    return (*system, *kept_tail)
