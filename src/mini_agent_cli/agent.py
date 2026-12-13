"""Run bounded single-turn tasks and multi-turn sessions with permission-checked tools."""

import json
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import Enum

from .llm import (
    AgentProvider,
    AgentStep,
    HistoryItem,
    LLMError,
    LLMResponse,
    Message,
    SessionProvider,
    ToolCall,
    ToolOutput,
)
from .tool_executor import ToolExecutionOutcome, ToolExecutor
from .tool_types import ToolDefinition


class AgentStopReason(Enum):
    COMPLETED = "completed"
    MAX_REQUESTS = "max_requests"
    INVALID_RESPONSE = "invalid_response"
    PROVIDER_ERROR = "provider_error"


@dataclass(frozen=True)
class AgentResult:
    stop_reason: AgentStopReason
    request_count: int
    outcomes: tuple[ToolExecutionOutcome, ...]
    answer: str | None = None
    error: str | None = None


def _validate_max_requests(max_requests: int) -> int:
    if (
        isinstance(max_requests, bool)
        or not isinstance(max_requests, int)
        or max_requests < 1
    ):
        raise ValueError("max_requests must be a positive integer.")
    return max_requests


def _batch_error(
    calls: Sequence[ToolCall], advertised: set[str], seen: set[str]
) -> str | None:
    batch: set[str] = set()
    for call in calls:
        if not isinstance(call.call_id, str) or not call.call_id.strip():
            return "Tool call requires a nonblank call ID."
        if call.call_id in batch or call.call_id in seen:
            return "Duplicate tool call ID."
        if (
            not isinstance(call.name, str)
            or not call.name.strip()
            or call.name not in advertised
        ):
            return "The model requested an unadvertised tool."
        batch.add(call.call_id)
    return None


def _tool_output(outcome: ToolExecutionOutcome) -> ToolOutput:
    # Only tool data and public errors belong in model context.
    payload = {
        "name": outcome.name,
        "status": outcome.status.value,
        "result": asdict(outcome.result) if outcome.result is not None else None,
        "error": outcome.error,
    }
    return ToolOutput(outcome.call_id, json.dumps(payload))


def _run_bounded_turn(
    generate_step: Callable[[Sequence[AgentStep]], LLMResponse],
    *,
    advertised: set[str],
    executor: ToolExecutor,
    max_requests: int,
    seen: set[str],
    outcomes: list[ToolExecutionOutcome],
) -> tuple[AgentResult, tuple[AgentStep, ...]]:
    steps: list[AgentStep] = []
    count = 0

    while True:
        count += 1
        try:
            response = generate_step(tuple(steps))
        except LLMError:
            return (
                AgentResult(
                    AgentStopReason.PROVIDER_ERROR,
                    count,
                    tuple(outcomes),
                    error="The model request failed.",
                ),
                tuple(steps),
            )

        calls = response.tool_calls
        if not calls:
            if response.text.strip():
                return (
                    AgentResult(
                        AgentStopReason.COMPLETED,
                        count,
                        tuple(outcomes),
                        answer=response.text,
                    ),
                    tuple(steps),
                )
            return (
                AgentResult(
                    AgentStopReason.INVALID_RESPONSE,
                    count,
                    tuple(outcomes),
                    error="The model returned no usable text or tool calls.",
                ),
                tuple(steps),
            )

        if count == max_requests:
            return (
                AgentResult(AgentStopReason.MAX_REQUESTS, count, tuple(outcomes)),
                tuple(steps),
            )

        error = _batch_error(calls, advertised, seen)
        if error:
            return (
                AgentResult(
                    AgentStopReason.INVALID_RESPONSE,
                    count,
                    tuple(outcomes),
                    error=error,
                ),
                tuple(steps),
            )

        seen.update(call.call_id for call in calls)
        outputs = []
        for call in calls:
            outcome = executor.execute(call)
            outcomes.append(outcome)
            outputs.append(_tool_output(outcome))
        steps.append(AgentStep(response, tuple(outputs)))


class Agent:
    def __init__(
        self,
        provider: AgentProvider,
        *,
        tools: Sequence[ToolDefinition],
        executor: ToolExecutor,
        max_requests: int = 5,
    ) -> None:
        self._max_requests = _validate_max_requests(max_requests)
        self._provider = provider
        self._tools = deepcopy(tuple(tools))
        self._executor = executor

    def run(self, task: str) -> AgentResult:
        """Start with fresh history. Earlier side effects persist on every stop."""
        if not task.strip():
            raise ValueError("Task must not be blank.")

        messages = (Message("user", task),)
        advertised = {tool["name"] for tool in self._tools}
        outcomes: list[ToolExecutionOutcome] = []
        seen: set[str] = set()

        def generate_step(steps: Sequence[AgentStep]) -> LLMResponse:
            return self._provider.generate(
                messages, tools=deepcopy(self._tools), steps=steps
            )

        result, _ = _run_bounded_turn(
            generate_step,
            advertised=advertised,
            executor=self._executor,
            max_requests=self._max_requests,
            seen=seen,
            outcomes=outcomes,
        )
        return result


class AgentSession:
    """Manage multi-turn history across bounded, permission-checked agent turns."""

    def __init__(
        self,
        provider: SessionProvider,
        *,
        tools: Sequence[ToolDefinition],
        executor: ToolExecutor,
        max_requests: int = 5,
        system_message: str | None = None,
    ) -> None:
        if system_message is not None and not system_message.strip():
            raise ValueError("System message must not be blank.")
        self._max_requests = _validate_max_requests(max_requests)
        self._provider = provider
        self._tools = deepcopy(tuple(tools))
        self._executor = executor
        self._system_message = (
            Message("system", system_message) if system_message is not None else None
        )
        self._history: list[HistoryItem] = []
        self._seen_call_ids: set[str] = set()
        self._last_outcomes: tuple[ToolExecutionOutcome, ...] = ()
        self.clear()

    @property
    def history(self) -> tuple[HistoryItem, ...]:
        return deepcopy(tuple(self._history))

    @property
    def last_outcomes(self) -> tuple[ToolExecutionOutcome, ...]:
        return self._last_outcomes

    def clear(self) -> None:
        self._history.clear()
        if self._system_message is not None:
            self._history.append(self._system_message)
        self._seen_call_ids.clear()
        self._last_outcomes = ()

    def send(self, prompt: str) -> AgentResult:
        """Commit the turn only on completion. Earlier side effects always persist."""
        if not prompt.strip():
            raise ValueError("Message must not be blank.")

        self._last_outcomes = ()
        user = Message("user", prompt)
        turn_messages: tuple[HistoryItem, ...] = (*deepcopy(self._history), user)
        advertised = {tool["name"] for tool in self._tools}
        turn_seen = set(self._seen_call_ids)
        outcomes: list[ToolExecutionOutcome] = []

        def generate_step(steps: Sequence[AgentStep]) -> LLMResponse:
            return self._provider.generate(
                turn_messages, tools=deepcopy(self._tools), steps=steps
            )

        try:
            result, steps = _run_bounded_turn(
                generate_step,
                advertised=advertised,
                executor=self._executor,
                max_requests=self._max_requests,
                seen=turn_seen,
                outcomes=outcomes,
            )
        finally:
            self._last_outcomes = tuple(outcomes)

        if (
            result.stop_reason is AgentStopReason.COMPLETED
            and result.answer is not None
        ):
            self._history.extend(
                (user, *deepcopy(steps), Message("assistant", result.answer))
            )
            self._seen_call_ids = turn_seen
        return result
