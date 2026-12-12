"""Command-line entry point."""

from typing import Annotated

import typer
from rich.console import Console

from .config import Config, ConfigError
from .conversation import Conversation
from .openai_provider import OpenAIProvider
from .rendering import show_error
from .repl import run_repl

app = typer.Typer(add_completion=False)


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Show the current status of mini-agent."""
    if ctx.invoked_subcommand is None:
        Console().print(
            "[bold]mini-agent[/bold] is ready. Agent features are coming soon."
        )


@app.command()
def chat(
    system: Annotated[str | None, typer.Option(help="Optional system message.")] = None,
) -> None:
    """Start an interactive conversation."""
    if system is not None and not system.strip():
        raise typer.BadParameter("Must not be blank.", param_hint="--system")
    try:
        config = Config.from_env()
    except ConfigError as exc:
        show_error(str(exc))
        raise typer.Exit(code=1) from None

    run_repl(Conversation(OpenAIProvider(config), system_message=system))
