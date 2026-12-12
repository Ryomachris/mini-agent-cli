"""Interactive chat control flow."""

from . import rendering
from .conversation import Conversation
from .llm import LLMError


def run_repl(conversation: Conversation) -> None:
    rendering.show_welcome()
    try:
        while True:
            text = input("You> ")
            command = text.strip()
            if not command:
                continue
            if command == "/exit":
                break
            if command == "/help":
                rendering.show_help()
            elif command == "/clear":
                conversation.clear()
                rendering.show_cleared()
            elif command.startswith("/"):
                rendering.show_error(
                    "Unknown command. Type /help for available commands."
                )
            else:
                try:
                    response = conversation.send(text)
                except LLMError as exc:
                    rendering.show_error(str(exc))
                    continue
                rendering.show_reply(response.text)
    except (EOFError, KeyboardInterrupt):
        pass
    rendering.show_goodbye()
