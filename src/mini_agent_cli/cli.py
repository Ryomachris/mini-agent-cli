"""Command-line entry point."""

import typer
from rich.console import Console

app = typer.Typer(add_completion=False)


@app.command()
def main() -> None:
    """Show the current status of mini-agent."""
    Console().print("[bold]mini-agent[/bold] is ready. Agent features are coming soon.")
