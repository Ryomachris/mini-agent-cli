"""Run one bounded task with sequential, permission-checked tools."""

import json
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import Enum

from .llm import AgentProvider, AgentStep, LLMError, Message, ToolCall, ToolOutput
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


class Agent:
    def __init__(
        self,
        provider: AgentProvider,
        *,
        tools: Sequence[ToolDefinition],
        executor: ToolExecutor,
        max_requests: int = 5,
    ) -> None:
        if (
            isinstance(max_requests, bool)
            or not isinstance(max_requests, int)
            or max_requests < 1
        ):
            raise ValueError("max_requests must be a positive integer.")
        self._provider = provider
        self._tools = deepcopy(tuple(tools))
        self._executor = executor
        self._max_requests = max_requests

    def run(self, task: str) -> AgentResult:
        """Start with fresh history. Earlier side effects persist on every stop."""
        if not task.strip():
            raise ValueError("Task must not be blank.")

        messages = (Message("user", task),)
        advertised = {tool["name"] for tool in self._tools}
        steps: list[AgentStep] = []
        outcomes: list[ToolExecutionOutcome] = []
        seen: set[str] = set()
        count = 0

        while True:
            count += 1
            try:
                response = self._provider.generate(
                    messages, tools=deepcopy(self._tools), steps=tuple(steps)
                )
            except LLMError:
                return AgentResult(
                    AgentStopReason.PROVIDER_ERROR,
                    count,
                    tuple(outcomes),
                    error="The model request failed.",
                )

            calls = response.tool_calls
            if not calls:
                if response.text.strip():
                    return AgentResult(
                        AgentStopReason.COMPLETED,
                        count,
                        tuple(outcomes),
                        answer=response.text,
                    )
                return AgentResult(
                    AgentStopReason.INVALID_RESPONSE,
                    count,
                    tuple(outcomes),
                    error="The model returned no usable text or tool calls.",
                )

            if count == self._max_requests:
                return AgentResult(AgentStopReason.MAX_REQUESTS, count, tuple(outcomes))

            error = _batch_error(calls, advertised, seen)
            if error:
                return AgentResult(
                    AgentStopReason.INVALID_RESPONSE,
                    count,
                    tuple(outcomes),
                    error=error,
                )

            seen.update(call.call_id for call in calls)
            outputs = []
            for call in calls:
                outcome = self._executor.execute(call)
                outcomes.append(outcome)
                outputs.append(_tool_output(outcome))
            steps.append(AgentStep(response, tuple(outputs)))
