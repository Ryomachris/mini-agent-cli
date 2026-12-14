"""Run bounded single-turn tasks and multi-turn sessions with permission-checked tools."""

import json
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from enum import Enum

from .checkpoints import WorkspaceCheckpointStore
from .context import ContextLimitError, compact_history, context_bytes, fit_context
from .llm import (
    AgentProvider,
    AgentStep,
    HistoryItem,
    LLMError,
    LLMResponse,
    Message,
    SessionProvider,
    TextDeltaHandler,
    TokenUsage,
    ToolCall,
    ToolOutput,
    supports_streaming_agent,
    supports_streaming_session,
)
from .tool_executor import ToolExecutionOutcome, ToolExecutor
from .tool_types import ToolDefinition

DEFAULT_MAX_TOOL_CALLS = 20
DEFAULT_MAX_CONTEXT_BYTES = 256 * 1024


class AgentStopReason(Enum):
    COMPLETED = "completed"
    MAX_REQUESTS = "max_requests"
    MAX_TOOL_CALLS = "max_tool_calls"
    CONTEXT_LIMIT = "context_limit"
    INVALID_RESPONSE = "invalid_response"
    PROVIDER_ERROR = "provider_error"


@dataclass(frozen=True)
class AgentResult:
    stop_reason: AgentStopReason
    request_count: int
    outcomes: tuple[ToolExecutionOutcome, ...]
    answer: str | None = None
    error: str | None = None
    usage: TokenUsage | None = None
    context_compacted: bool = False


@dataclass(frozen=True)
class RequestStartedEvent:
    request_number: int
    max_requests: int


@dataclass(frozen=True)
class RequestFinishedEvent:
    request_number: int
    max_requests: int
    tool_call_count: int
    duration_seconds: float
    usage: TokenUsage | None = None
    failed: bool = False


@dataclass(frozen=True)
class ToolStartedEvent:
    call_index: int
    max_tool_calls: int
    call_id: str
    name: str


@dataclass(frozen=True)
class ToolFinishedEvent:
    call_index: int
    max_tool_calls: int
    outcome: ToolExecutionOutcome
    duration_seconds: float


type AgentEvent = (
    RequestStartedEvent | RequestFinishedEvent | ToolStartedEvent | ToolFinishedEvent
)
type EventHandler = Callable[[AgentEvent], None]


def _emit(on_event: EventHandler | None, event: AgentEvent) -> None:
    if on_event is None:
        return
    try:
        on_event(event)
    except Exception:
        # Progress observers must never abort tool execution or corrupt turn state.
        pass


def _safe_text_delta(on_text_delta: TextDeltaHandler) -> TextDeltaHandler:
    def emit(delta: str) -> None:
        try:
            on_text_delta(delta)
        except Exception:
            # Stream observers must never abort generation or corrupt turn state.
            pass

    return emit


def _positive(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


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
    return ToolOutput(outcome.call_id, json.dumps(payload, ensure_ascii=False))


def _run_bounded_turn(
    prepare_request: Callable[[Sequence[AgentStep]], Callable[[], LLMResponse]],
    *,
    advertised: set[str],
    executor: ToolExecutor,
    max_requests: int,
    max_tool_calls: int,
    seen: set[str],
    outcomes: list[ToolExecutionOutcome],
    on_event: EventHandler | None = None,
) -> tuple[AgentResult, tuple[AgentStep, ...]]:
    steps: list[AgentStep] = []
    count = 0
    usage: TokenUsage | None = None

    def finish(
        reason: AgentStopReason, *, answer: str | None = None, error: str | None = None
    ) -> tuple[AgentResult, tuple[AgentStep, ...]]:
        result = AgentResult(reason, count, tuple(outcomes), answer, error, usage)
        return result, tuple(steps)

    while True:
        try:
            send_request = prepare_request(tuple(steps))
        except ContextLimitError:
            return finish(
                AgentStopReason.CONTEXT_LIMIT,
                error="Context budget exceeded. Narrow the task or increase --max-context-bytes.",
            )
        request_number = count + 1
        _emit(on_event, RequestStartedEvent(request_number, max_requests))
        request_started_at = time.monotonic()
        try:
            response = send_request()
        except LLMError:
            request_duration = max(0.0, time.monotonic() - request_started_at)
            count += 1
            _emit(
                on_event,
                RequestFinishedEvent(
                    request_number,
                    max_requests,
                    tool_call_count=0,
                    duration_seconds=request_duration,
                    failed=True,
                ),
            )
            return finish(
                AgentStopReason.PROVIDER_ERROR, error="The model request failed."
            )
        request_duration = max(0.0, time.monotonic() - request_started_at)
        count += 1
        if response.usage is not None:
            usage = response.usage if usage is None else usage + response.usage
        _emit(
            on_event,
            RequestFinishedEvent(
                request_number,
                max_requests,
                tool_call_count=len(response.tool_calls),
                duration_seconds=request_duration,
                usage=response.usage,
            ),
        )

        calls = response.tool_calls
        if not calls:
            if response.text.strip():
                return finish(AgentStopReason.COMPLETED, answer=response.text)
            return finish(
                AgentStopReason.INVALID_RESPONSE,
                error="The model returned no usable text or tool calls.",
            )
        if count == max_requests:
            return finish(AgentStopReason.MAX_REQUESTS)
        if len(outcomes) + len(calls) > max_tool_calls:
            return finish(
                AgentStopReason.MAX_TOOL_CALLS,
                error="Tool call budget exceeded. The last batch was skipped.",
            )
        error = _batch_error(calls, advertised, seen)
        if error:
            return finish(AgentStopReason.INVALID_RESPONSE, error=error)

        seen.update(call.call_id for call in calls)
        outputs = []
        for call in calls:
            call_index = len(outcomes) + 1
            _emit(
                on_event,
                ToolStartedEvent(call_index, max_tool_calls, call.call_id, call.name),
            )
            tool_started_at = time.monotonic()
            outcome = executor.execute(call)
            tool_duration = max(0.0, time.monotonic() - tool_started_at)
            outcomes.append(outcome)
            outputs.append(_tool_output(outcome))
            _emit(
                on_event,
                ToolFinishedEvent(call_index, max_tool_calls, outcome, tool_duration),
            )
        steps.append(AgentStep(response, tuple(outputs)))


class Agent:
    def __init__(
        self,
        provider: AgentProvider,
        *,
        tools: Sequence[ToolDefinition],
        executor: ToolExecutor,
        max_requests: int = 5,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        max_context_bytes: int = DEFAULT_MAX_CONTEXT_BYTES,
        system_message: str | None = None,
        on_event: EventHandler | None = None,
        on_text_delta: TextDeltaHandler | None = None,
        tools_provider: Callable[[], Sequence[ToolDefinition]] | None = None,
    ) -> None:
        if system_message is not None and not system_message.strip():
            raise ValueError("System message must not be blank.")
        self._max_requests = _positive("max_requests", max_requests)
        self._max_tool_calls = _positive("max_tool_calls", max_tool_calls)
        self._max_context_bytes = _positive("max_context_bytes", max_context_bytes)
        self._provider = provider
        self._tools = deepcopy(tuple(tools))
        self._executor = executor
        self._system_message = (
            Message("system", system_message) if system_message is not None else None
        )
        self._on_event = on_event
        self._on_text_delta = on_text_delta
        self._tools_provider = tools_provider

    def run(self, task: str) -> AgentResult:
        """Start with fresh history. Earlier side effects persist on every stop."""
        if not task.strip():
            raise ValueError("Task must not be blank.")

        user = Message("user", task)
        messages = (
            (user,) if self._system_message is None else (self._system_message, user)
        )
        advertised = {tool["name"] for tool in self._tools}
        outcomes: list[ToolExecutionOutcome] = []
        seen: set[str] = set()

        def prepare_request(steps: Sequence[AgentStep]) -> Callable[[], LLMResponse]:
            fit_context(messages, steps, self._tools, self._max_context_bytes)
            if self._on_text_delta is not None:
                provider = self._provider
                if supports_streaming_agent(provider):
                    delta_handler = _safe_text_delta(self._on_text_delta)
                    return lambda: provider.generate(
                        messages,
                        tools=deepcopy(self._tools),
                        steps=steps,
                        on_text_delta=delta_handler,
                    )
            return lambda: self._provider.generate(
                messages, tools=deepcopy(self._tools), steps=steps
            )

        result, _ = _run_bounded_turn(
            prepare_request,
            advertised=advertised,
            executor=self._executor,
            max_requests=self._max_requests,
            max_tool_calls=self._max_tool_calls,
            seen=seen,
            outcomes=outcomes,
            on_event=self._on_event,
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
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        max_context_bytes: int = DEFAULT_MAX_CONTEXT_BYTES,
        system_message: str | None = None,
        initial_history: Sequence[HistoryItem] | None = None,
        initial_seen_call_ids: Sequence[str] | frozenset[str] = (),
        initial_usage: TokenUsage | None = None,
        on_event: EventHandler | None = None,
        on_text_delta: TextDeltaHandler | None = None,
        tools_provider: Callable[[], Sequence[ToolDefinition]] | None = None,
        checkpoints: WorkspaceCheckpointStore | None = None,
    ) -> None:
        if system_message is not None and initial_history is not None:
            raise ValueError("Cannot specify both system_message and initial_history.")
        if system_message is not None and not system_message.strip():
            raise ValueError("System message must not be blank.")
        self._max_requests = _positive("max_requests", max_requests)
        self._max_tool_calls = _positive("max_tool_calls", max_tool_calls)
        self._max_context_bytes = _positive("max_context_bytes", max_context_bytes)
        self._provider = provider
        self._tools = deepcopy(tuple(tools))
        self._executor = executor
        self._system_message = (
            Message("system", system_message) if system_message is not None else None
        )
        self._on_event = on_event
        self._on_text_delta = on_text_delta
        self._tools_provider = tools_provider
        self._checkpoints = checkpoints
        self._history: list[HistoryItem] = []
        self._seen_call_ids: set[str] = set()
        self._last_outcomes: tuple[ToolExecutionOutcome, ...] = ()
        self._total_usage: TokenUsage | None = None
        if initial_history is not None:
            self._load_initial_state(
                initial_history, initial_seen_call_ids, initial_usage
            )
        else:
            self.clear()
            self._total_usage = initial_usage

    def _load_initial_state(
        self,
        initial_history: Sequence[HistoryItem],
        initial_seen_call_ids: Sequence[str] | frozenset[str],
        initial_usage: TokenUsage | None,
    ) -> None:
        copied = deepcopy(list(initial_history))
        seen: set[str] = set()
        for call_id in initial_seen_call_ids:
            if not isinstance(call_id, str) or not call_id.strip():
                raise ValueError("initial_seen_call_ids must contain nonblank strings.")
            seen.add(call_id)
        for index, item in enumerate(copied):
            if isinstance(item, Message):
                if not item.content.strip():
                    raise ValueError("Initial history messages must not be blank.")
                if item.role == "system":
                    if index != 0:
                        raise ValueError(
                            "System message is only allowed at the start of history."
                        )
                    self._system_message = item
            else:
                for call in item.response.tool_calls:
                    if not isinstance(call.call_id, str) or not call.call_id.strip():
                        raise ValueError(
                            "Initial history tool calls require nonblank call IDs."
                        )
                    seen.add(call.call_id)
        self._history = copied
        self._seen_call_ids = seen
        self._total_usage = initial_usage

    @property
    def history(self) -> tuple[HistoryItem, ...]:
        return deepcopy(tuple(self._history))

    @property
    def last_outcomes(self) -> tuple[ToolExecutionOutcome, ...]:
        return self._last_outcomes

    @property
    def seen_call_ids(self) -> frozenset[str]:
        return frozenset(self._seen_call_ids)

    @property
    def total_usage(self) -> TokenUsage | None:
        return self._total_usage

    @property
    def max_requests(self) -> int:
        return self._max_requests

    @property
    def max_tool_calls(self) -> int:
        return self._max_tool_calls

    @property
    def max_context_bytes(self) -> int:
        return self._max_context_bytes

    @property
    def checkpoints(self) -> WorkspaceCheckpointStore | None:
        return self._checkpoints

    def turn_count(self) -> int:
        return sum(
            1
            for item in self._history
            if isinstance(item, Message) and item.role == "user"
        )

    def _active_tools(self) -> tuple[ToolDefinition, ...]:
        if self._tools_provider is None:
            return self._tools
        return deepcopy(tuple(self._tools_provider()))

    def context_size_bytes(self) -> int:
        return context_bytes(self._history, (), self._active_tools())

    def compact(self, *, keep_recent_turns: int = 1) -> tuple[int, int] | None:
        """Compact older completed turns locally without making a model request."""
        active_tools = self._active_tools()
        before = context_bytes(self._history, (), active_tools)
        compacted = compact_history(
            self._history,
            active_tools,
            self._max_context_bytes,
            keep_recent_turns=keep_recent_turns,
        )
        if compacted == tuple(self._history):
            return None
        self._history = list(compacted)
        return before, context_bytes(self._history, (), active_tools)

    def clear(self) -> None:
        self._history.clear()
        if self._system_message is not None:
            self._history.append(self._system_message)
        self._seen_call_ids.clear()
        self._last_outcomes = ()
        self._total_usage = None
        if self._checkpoints is not None:
            self._checkpoints.clear()

    def send(self, prompt: str) -> AgentResult:
        """Commit the turn only on completion. Earlier side effects always persist."""
        if not prompt.strip():
            raise ValueError("Message must not be blank.")

        self._last_outcomes = ()
        user = Message("user", prompt)
        original_messages = (*self._history, user)
        turn_messages: tuple[HistoryItem, ...] = original_messages
        active_tools = self._active_tools()
        advertised = {tool["name"] for tool in active_tools}
        turn_seen = set(self._seen_call_ids)
        outcomes: list[ToolExecutionOutcome] = []

        def prepare_request(steps: Sequence[AgentStep]) -> Callable[[], LLMResponse]:
            nonlocal turn_messages
            turn_messages = fit_context(
                original_messages, steps, active_tools, self._max_context_bytes
            )
            fitted = deepcopy(turn_messages)
            if self._on_text_delta is not None:
                provider = self._provider
                if supports_streaming_session(provider):
                    delta_handler = _safe_text_delta(self._on_text_delta)
                    return lambda: provider.generate(
                        fitted,
                        tools=deepcopy(active_tools),
                        steps=steps,
                        on_text_delta=delta_handler,
                    )
            return lambda: self._provider.generate(
                fitted, tools=deepcopy(active_tools), steps=steps
            )

        if self._checkpoints is not None:
            self._checkpoints.begin_turn()
        committed = False
        try:
            result, steps = _run_bounded_turn(
                prepare_request,
                advertised=advertised,
                executor=self._executor,
                max_requests=self._max_requests,
                max_tool_calls=self._max_tool_calls,
                seen=turn_seen,
                outcomes=outcomes,
                on_event=self._on_event,
            )
            committed = (
                result.stop_reason is AgentStopReason.COMPLETED
                and result.answer is not None
            )
        finally:
            self._last_outcomes = tuple(outcomes)
            if self._checkpoints is not None:
                try:
                    self._checkpoints.finish_turn(committed=committed)
                except Exception:
                    pass

        if (
            result.stop_reason is AgentStopReason.COMPLETED
            and result.answer is not None
        ):
            self._history = [
                *turn_messages,
                *deepcopy(steps),
                Message("assistant", result.answer),
            ]
            self._seen_call_ids = turn_seen
            if result.usage is not None:
                self._total_usage = (
                    result.usage
                    if self._total_usage is None
                    else self._total_usage + result.usage
                )
        return replace(result, context_compacted=turn_messages != original_messages)
