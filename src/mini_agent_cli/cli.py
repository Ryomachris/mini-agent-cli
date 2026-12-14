"""Command-line entry point."""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from . import rendering
from .agent import (
    DEFAULT_MAX_CONTEXT_BYTES,
    DEFAULT_MAX_TOOL_CALLS,
    Agent,
    AgentResult,
    AgentSession,
    AgentStopReason,
)
from .approval import approve_action, make_session_approval_handler
from .checkpoints import WorkspaceCheckpointStore
from .config import Config, ConfigError
from .conversation import Conversation
from .instructions import build_coding_prompt
from .llm import Message
from .openai_provider import OpenAIProvider
from .permissions import DefaultPermissionPolicy, ExecutionMode, SessionApprovalStore
from .repl import run_agent_repl, run_repl
from .repl_input import InputHistory
from .sessions import (
    DEFAULT_LIST_LIMIT,
    SessionError,
    SessionMode,
    SessionRecord,
    SessionStore,
    SessionTracker,
    is_valid_session_id,
)
from .tool_executor import ToolExecutor
from .tool_registry import ToolRegistry
from .tool_types import ToolDefinition
from .tools import WorkspaceTools

app = typer.Typer(add_completion=False)


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Show the current status of mini-agent."""
    if ctx.invoked_subcommand is None:
        Console().print(
            "[bold]mini-agent[/bold] is ready.\n"
            "Use 'mini-agent chat' for text conversations, "
            "'mini-agent chat --tools' for interactive agent sessions or "
            "'mini-agent run TASK' for a single agent task."
        )


def _report_run_error(message: str) -> None:
    try:
        rendering.show_error(message)
    except (OSError, ValueError):
        # A closed or unencodable stderr cannot report its own failure.
        pass


def _report_run_warning(message: str) -> None:
    try:
        rendering.show_warning(message)
    except (OSError, ValueError):
        # A closed or unencodable stderr cannot report its own failure.
        pass


def _workspace_prompt(root: Path, explicit: str | None = None) -> str:
    prompt, warning = build_coding_prompt(root, explicit)
    if warning is not None:
        _report_run_error(warning)
    return prompt


@app.command()
def chat(
    system: Annotated[str | None, typer.Option(help="Optional system message.")] = None,
    tools: Annotated[
        bool,
        typer.Option(
            "--tools",
            help="Enable workspace tools with interactive per-call approval.",
        ),
    ] = False,
    workspace: Annotated[
        str | None,
        typer.Option(help="Workspace directory (default '.', requires --tools)."),
    ] = None,
    max_requests: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Maximum model requests per turn (default 5, requires --tools).",
        ),
    ] = None,
    max_tool_calls: Annotated[
        int | None,
        typer.Option(min=1, help="Tool calls per turn (default 20, requires --tools)."),
    ] = None,
    max_context_bytes: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Local JSON context budget in bytes (default 262144, requires --tools).",
        ),
    ] = None,
    stream: Annotated[
        bool,
        typer.Option(
            "--stream/--no-stream",
            help="Stream assistant text as it arrives.",
        ),
    ] = True,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            help="Resume a saved session by ID.",
        ),
    ] = None,
    resume_last: Annotated[
        bool,
        typer.Option(
            "--resume-last",
            help="Resume the most recent saved session.",
        ),
    ] = False,
    save: Annotated[
        bool,
        typer.Option(
            "--save/--no-save",
            help="Automatically save completed turns to local session storage.",
        ),
    ] = True,
    read_only: Annotated[
        bool,
        typer.Option(
            "--read-only",
            help="Start chat --tools in read-only mode (requires --tools).",
        ),
    ] = False,
) -> None:
    """Start an interactive conversation."""
    if system is not None and not system.strip():
        raise typer.BadParameter("Must not be blank.", param_hint="--system")
    resume_id: str | None = None
    if resume is not None:
        resume_id = resume.strip()
        if not resume_id:
            raise typer.BadParameter("Must not be blank.", param_hint="--resume")
        if not is_valid_session_id(resume_id):
            raise typer.BadParameter(
                "Invalid session ID format.", param_hint="--resume"
            )
        if resume_last:
            raise typer.BadParameter(
                "Cannot be combined with --resume-last.", param_hint="--resume"
            )
    if (resume_id is not None or resume_last) and system is not None:
        raise typer.BadParameter(
            "Cannot be combined with --resume or --resume-last.",
            param_hint="--system",
        )
    if not tools:
        if workspace is not None:
            raise typer.BadParameter("Requires --tools.", param_hint="--workspace")
        if max_requests is not None:
            raise typer.BadParameter("Requires --tools.", param_hint="--max-requests")
        if max_tool_calls is not None:
            raise typer.BadParameter("Requires --tools.", param_hint="--max-tool-calls")
        if max_context_bytes is not None:
            raise typer.BadParameter(
                "Requires --tools.", param_hint="--max-context-bytes"
            )
        if read_only:
            raise typer.BadParameter("Requires --tools.", param_hint="--read-only")

    workspace_tools: WorkspaceTools | None = None
    if tools:
        try:
            workspace_tools = WorkspaceTools("." if workspace is None else workspace)
        except (ValueError, OSError):
            raise typer.BadParameter(
                "Must be an existing directory.", param_hint="--workspace"
            ) from None

    try:
        config = Config.from_env()
    except ConfigError as exc:
        _report_run_error(str(exc))
        raise typer.Exit(code=1) from None

    mode: SessionMode = "tools" if workspace_tools is not None else "chat"
    resumed_record: SessionRecord | None = None
    try:
        store = SessionStore()
        if resume_id is not None or resume_last:
            resumed_record = store.load_for_resume(
                mode=mode,
                session_id=resume_id,
                workspace_root=(
                    workspace_tools.workspace_root
                    if workspace_tools is not None
                    else None
                ),
            )
    except SessionError as exc:
        _report_run_error(str(exc))
        raise typer.Exit(code=1) from None

    try:
        provider = OpenAIProvider(config)
    except Exception:
        # SDK initialization errors may contain private configuration.
        _report_run_error("Could not initialize the model provider.")
        raise typer.Exit(code=1) from None

    tracker = SessionTracker(
        store,
        mode=mode,
        model=config.model,
        workspace_root=(
            workspace_tools.workspace_root if workspace_tools is not None else None
        ),
        auto_save=save,
        resumed=resumed_record.summary if resumed_record is not None else None,
    )
    input_history = InputHistory.load(persist=save)
    if input_history.load_warning is not None:
        _report_run_warning(input_history.load_warning)

    if workspace_tools is None:
        if resumed_record is not None:
            initial_messages = tuple(
                item for item in resumed_record.history if isinstance(item, Message)
            )
            conversation = Conversation(
                provider,
                initial_messages=initial_messages,
                initial_usage=resumed_record.summary.usage,
            )
            try:
                if (
                    resumed_record.summary.model is not None
                    and resumed_record.summary.model != config.model
                ):
                    rendering.show_model_change_notice(
                        resumed_record.summary.model, config.model
                    )
                rendering.show_session_resumed(resumed_record.summary, auto_save=save)
            except (OSError, ValueError):
                _report_run_error("Could not display session information.")
                raise typer.Exit(code=1) from None
        else:
            conversation = Conversation(provider, system_message=system)
        run_repl(
            conversation,
            stream=stream,
            tracker=tracker,
            history=input_history,
        )
        return

    policy = DefaultPermissionPolicy(
        mode=ExecutionMode.READ_ONLY if read_only else ExecutionMode.EDIT,
        session_approvals=SessionApprovalStore(),
    )
    checkpoints = WorkspaceCheckpointStore(workspace_tools.workspace_root)
    registry = ToolRegistry(workspace_tools)
    executor = ToolExecutor(
        registry,
        policy=policy,
        approval_handler=make_session_approval_handler(policy),
        propagate_approval_interrupt=True,
        checkpoints=checkpoints,
    )
    stream_renderer = rendering.AgentStreamRenderer() if stream else None

    def active_tools() -> list[ToolDefinition]:
        return registry.list_tools(read_only=policy.mode is ExecutionMode.READ_ONLY)

    on_event = (
        stream_renderer.on_event
        if stream_renderer is not None
        else rendering.show_agent_event
    )
    on_text_delta = (
        stream_renderer.on_text_delta if stream_renderer is not None else None
    )
    resolved_max_requests = 5 if max_requests is None else max_requests
    resolved_max_tool_calls = (
        max_tool_calls if max_tool_calls is not None else DEFAULT_MAX_TOOL_CALLS
    )
    resolved_max_context_bytes = (
        max_context_bytes
        if max_context_bytes is not None
        else DEFAULT_MAX_CONTEXT_BYTES
    )
    if resumed_record is not None:
        session = AgentSession(
            provider,
            tools=registry.list_tools(read_only=read_only),
            executor=executor,
            max_requests=resolved_max_requests,
            max_tool_calls=resolved_max_tool_calls,
            max_context_bytes=resolved_max_context_bytes,
            initial_history=resumed_record.history,
            initial_seen_call_ids=resumed_record.seen_call_ids,
            initial_usage=resumed_record.summary.usage,
            on_event=on_event,
            on_text_delta=on_text_delta,
            tools_provider=active_tools,
            checkpoints=checkpoints,
        )
    else:
        session = AgentSession(
            provider,
            tools=registry.list_tools(read_only=read_only),
            executor=executor,
            max_requests=resolved_max_requests,
            max_tool_calls=resolved_max_tool_calls,
            max_context_bytes=resolved_max_context_bytes,
            system_message=_workspace_prompt(workspace_tools.workspace_root, system),
            on_event=on_event,
            on_text_delta=on_text_delta,
            tools_provider=active_tools,
            checkpoints=checkpoints,
        )
    try:
        if (
            resumed_record is not None
            and resumed_record.summary.model is not None
            and resumed_record.summary.model != config.model
        ):
            rendering.show_model_change_notice(
                resumed_record.summary.model, config.model
            )
        rendering.show_agent_chat_start(
            workspace_tools.workspace_root,
            session_id=tracker.session_id,
            resumed_turns=(
                resumed_record.summary.turn_count
                if resumed_record is not None
                else None
            ),
            auto_save=save,
            read_only=read_only,
        )
    except (OSError, ValueError):
        _report_run_error("Could not display session information.")
        raise typer.Exit(code=1) from None

    run_agent_repl(
        session,
        stream_renderer=stream_renderer,
        tracker=tracker,
        history=input_history,
        policy=policy,
        checkpoints=checkpoints,
    )


@app.command()
def sessions(
    workspace: Annotated[
        str | None,
        typer.Option(help="Filter tool sessions by workspace directory."),
    ] = None,
    mode: Annotated[
        str,
        typer.Option(help="Filter by mode: all, tools, or chat."),
    ] = "all",
    limit: Annotated[
        int,
        typer.Option(min=1, max=200, help="Maximum number of sessions to list."),
    ] = DEFAULT_LIST_LIMIT,
) -> None:
    """List locally saved chat sessions without requiring API credentials."""
    selected = mode.strip().lower()
    if selected not in {"all", "tools", "chat"}:
        raise typer.BadParameter(
            "Must be one of: all, tools, chat.", param_hint="--mode"
        )
    workspace_root: Path | None = None
    if workspace is not None:
        if selected == "chat":
            raise typer.BadParameter(
                "Cannot be combined with --mode chat.", param_hint="--workspace"
            )
        try:
            workspace_root = WorkspaceTools(workspace).workspace_root
        except (ValueError, OSError):
            raise typer.BadParameter(
                "Must be an existing directory.", param_hint="--workspace"
            ) from None
        selected = "tools"

    mode_filter: SessionMode | None = (
        None if selected == "all" else ("tools" if selected == "tools" else "chat")
    )
    try:
        items = SessionStore().list_sessions(
            mode=mode_filter,
            workspace_root=workspace_root,
            limit=limit,
        )
    except SessionError as exc:
        _report_run_error(str(exc))
        raise typer.Exit(code=1) from None

    try:
        rendering.show_sessions_list(
            items,
            show_workspace=(workspace_root is None and mode_filter != "chat"),
        )
    except (OSError, ValueError):
        _report_run_error("Could not display saved sessions.")
        raise typer.Exit(code=1) from None


def _display_run_result(result: AgentResult) -> None:
    failure = ""
    if result.answer is not None:
        try:
            rendering.show_run_answer(result.answer)
        except (OSError, ValueError):
            failure = "Could not write the final answer."
    try:
        rendering.show_run_summary(result)
    except (OSError, ValueError):
        failure = "Could not write the execution summary."
    if failure:
        _report_run_error(f"{failure} Earlier filesystem changes may persist.")
    if failure or result.stop_reason is not AgentStopReason.COMPLETED:
        raise typer.Exit(code=1)


@app.command()
def run(
    task: Annotated[str, typer.Argument(help="Task to perform.")],
    workspace: Annotated[str, typer.Option(help="Workspace directory.")] = ".",
    max_requests: Annotated[
        int, typer.Option(min=1, help="Maximum number of model requests.")
    ] = 5,
    max_tool_calls: Annotated[
        int, typer.Option(min=1, help="Maximum tool calls per task.")
    ] = DEFAULT_MAX_TOOL_CALLS,
    max_context_bytes: Annotated[
        int, typer.Option(min=1, help="Local JSON context budget in bytes.")
    ] = DEFAULT_MAX_CONTEXT_BYTES,
    read_only: Annotated[
        bool,
        typer.Option(
            "--read-only",
            help="Run in read-only mode (writes, edits and commands are disabled).",
        ),
    ] = False,
) -> None:
    """Run a single agent task with per-call approval."""
    if not task.strip():
        raise typer.BadParameter("Must not be blank.", param_hint="TASK")
    try:
        tools = WorkspaceTools(workspace)
    except (ValueError, OSError):
        raise typer.BadParameter(
            "Must be an existing directory.", param_hint="--workspace"
        ) from None

    try:
        config = Config.from_env()
    except ConfigError as exc:
        _report_run_error(str(exc))
        raise typer.Exit(code=1) from None

    try:
        provider = OpenAIProvider(config)
    except Exception:
        # SDK initialization errors may contain private configuration.
        _report_run_error("Could not initialize the model provider.")
        raise typer.Exit(code=1) from None

    policy = DefaultPermissionPolicy(
        mode=ExecutionMode.READ_ONLY if read_only else ExecutionMode.EDIT
    )
    registry = ToolRegistry(tools)
    executor = ToolExecutor(registry, policy=policy, approval_handler=approve_action)
    agent = Agent(
        provider,
        tools=registry.list_tools(read_only=read_only),
        executor=executor,
        max_requests=max_requests,
        max_tool_calls=max_tool_calls,
        max_context_bytes=max_context_bytes,
        system_message=_workspace_prompt(tools.workspace_root),
        on_event=rendering.show_agent_event,
    )
    try:
        rendering.show_run_start(tools.workspace_root, read_only=read_only)
    except (OSError, ValueError):
        _report_run_error("Could not display task information.")
        raise typer.Exit(code=1) from None

    try:
        result = agent.run(task)
    except KeyboardInterrupt:
        _report_run_error("Task interrupted. Earlier filesystem changes may persist.")
        raise typer.Exit(code=130) from None
    except EOFError:
        _report_run_error("Input ended. Earlier filesystem changes may persist.")
        raise typer.Exit(code=1) from None
    except Exception:
        # Unexpected provider or I/O errors can contain private request data.
        _report_run_error("Task failed. Earlier filesystem changes may persist.")
        raise typer.Exit(code=1) from None

    _display_run_result(result)
