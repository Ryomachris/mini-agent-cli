"""Interactive approval for one validated tool request."""

from . import rendering, terminal_input
from .permissions import PermissionRequest


def approve_action(request: PermissionRequest) -> bool:
    """Require a visible review and explicit consent for this call only."""
    try:
        if not terminal_input.is_interactive_terminal():
            rendering.show_error("Approval denied: interactive terminal required.")
            return False
        rendering.show_approval_request(request)
        terminal_input.discard_pending_input()
        rendering.show_approval_prompt()
        answer = terminal_input.read_terminal_line()
    except (KeyboardInterrupt, EOFError, OSError, ValueError):
        return False
    return answer.strip(" \t").lower() in {"y", "yes"}
