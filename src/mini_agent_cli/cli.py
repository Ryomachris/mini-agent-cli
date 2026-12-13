"""Command-line entry point."""

from typing import Annotated

import typer
from rich.console import Console

from . import rendering
from .agent import Agent, AgentResult, AgentSession, AgentStopReason
from .approval import approve_action
from .config import Config, ConfigError
from .conversation import Conversation
from .openai_provider import OpenAIProvider
from .repl import run_agent_repl, run_repl
from .tool_executor import ToolExecutor
from .tool_registry import ToolRegistry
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
) -> None:
    """Start an interactive conversation."""
    if system is not None and not system.strip():
        raise typer.BadParameter("Must not be blank.", param_hint="--system")
    if not tools:
        if workspace is not None:
            raise typer.BadParameter("Requires --tools.", param_hint="--workspace")
        if max_requests is not None:
            raise typer.BadParameter("Requires --tools.", param_hint="--max-requests")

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

    try:
        provider = OpenAIProvider(config)
    except Exception:
        # SDK initialization errors may contain private configuration.
        _report_run_error("Could not initialize the model provider.")
        raise typer.Exit(code=1) from None

    if workspace_tools is None:
        run_repl(Conversation(provider, system_message=system))
        return

    registry = ToolRegistry(workspace_tools)
    executor = ToolExecutor(
        registry, approval_handler=approve_action, propagate_approval_interrupt=True
    )
    session = AgentSession(
        provider,
        tools=registry.list_tools(),
        executor=executor,
        max_requests=5 if max_requests is None else max_requests,
        system_message=system,
    )
    try:
        rendering.show_agent_chat_start(workspace_tools.workspace_root)
    except (OSError, ValueError):
        _report_run_error("Could not display session information.")
        raise typer.Exit(code=1) from None

    run_agent_repl(session)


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

    registry = ToolRegistry(tools)
    executor = ToolExecutor(registry, approval_handler=approve_action)
    agent = Agent(
        provider,
        tools=registry.list_tools(),
        executor=executor,
        max_requests=max_requests,
    )
    try:
        rendering.show_run_start(tools.workspace_root)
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
