"""Interactive chat and agent session control flow."""

from . import rendering
from .agent import AgentSession, AgentStopReason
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


def run_agent_repl(session: AgentSession) -> None:
    rendering.show_welcome()
    while True:
        try:
            text = input("You> ")
        except (EOFError, KeyboardInterrupt):
            break
        command = text.strip()
        if not command:
            continue
        if command == "/exit":
            break
        if command == "/help":
            rendering.show_help()
        elif command == "/clear":
            session.clear()
            rendering.show_cleared()
        elif command.startswith("/"):
            rendering.show_error("Unknown command. Type /help for available commands.")
        else:
            try:
                result = session.send(text)
            except KeyboardInterrupt:
                rendering.show_turn_aborted("Turn interrupted.", session.last_outcomes)
                continue
            except Exception:
                # Unexpected provider or I/O errors can contain private request data.
                rendering.show_turn_aborted("Turn failed.", session.last_outcomes)
                continue

            if (
                result.stop_reason is AgentStopReason.COMPLETED
                and result.answer is not None
            ):
                rendering.show_turn_outcomes(result.outcomes)
                rendering.show_agent_reply(result.answer)
            else:
                rendering.show_incomplete_turn(result)
    rendering.show_goodbye()
