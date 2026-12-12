"""Terminal presentation for interactive chat."""

from rich.console import Console
from rich.text import Text

console = Console()
errors = Console(stderr=True)


def sanitize_terminal_text(text: str) -> str:
    """Keep line breaks and tabs, escape other C0, DEL and C1 controls."""
    return "".join(
        f"\\x{ord(char):02x}"
        if (char < " " and char not in "\n\t") or "\x7f" <= char <= "\x9f"
        else char
        for char in text.replace("\r\n", "\n")
    )


def show_reply(text: str) -> None:
    console.print("[bold]Assistant>[/bold]")
    console.print(Text(sanitize_terminal_text(text)), soft_wrap=True)


def show_error(message: str) -> None:
    errors.print(Text("Error: " + sanitize_terminal_text(message), style="red"))


def show_help() -> None:
    console.print(
        "Available commands:\n"
        "  /help    Show available commands\n"
        "  /clear   Clear conversation history\n"
        "  /exit    Exit chat"
    )


def show_welcome() -> None:
    console.print("[bold]mini-agent chat[/bold]\nType /help for available commands.")


def show_cleared() -> None:
    console.print("Conversation history cleared.")


def show_goodbye() -> None:
    console.print("Goodbye!")
