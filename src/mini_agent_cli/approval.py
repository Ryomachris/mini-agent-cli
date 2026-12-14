"""Interactive approval for one validated tool request."""

from collections.abc import Callable

from . import rendering, terminal_input
from .permissions import ApprovalDecision as ApprovalDecision
from .permissions import (
    DefaultPermissionPolicy,
    PermissionRequest,
)


def approve_action(request: PermissionRequest) -> bool:
    """Require a visible review and explicit consent for this call only."""
    return approve_action_for_session(request) is ApprovalDecision.ALLOW_ONCE


def approve_action_for_session(
    request: PermissionRequest, *, session_scope: str | None = None
) -> ApprovalDecision:
    """Require a visible review and explicit one-time or session-scoped consent."""
    try:
        if not terminal_input.is_interactive_terminal():
            rendering.show_error("Approval denied: interactive terminal required.")
            return ApprovalDecision.DENY
        rendering.show_approval_request(request)
        terminal_input.discard_pending_input()
        if session_scope is not None:
            rendering.show_approval_prompt(session_scope=session_scope)
        else:
            rendering.show_approval_prompt()
        answer = terminal_input.read_terminal_line()
    except (EOFError, OSError, ValueError):
        return ApprovalDecision.DENY
    normalized = answer.strip(" \t").lower()
    if normalized in {"y", "yes"}:
        return ApprovalDecision.ALLOW_ONCE
    if session_scope is not None and normalized in {"a", "always"}:
        return ApprovalDecision.ALLOW_SESSION
    return ApprovalDecision.DENY


def make_session_approval_handler(
    policy: DefaultPermissionPolicy,
) -> Callable[[PermissionRequest], ApprovalDecision]:
    """Create an approval handler that offers session scope when eligible."""

    def handle(request: PermissionRequest) -> ApprovalDecision:
        rule = policy.can_grant_session_approval(request)
        return approve_action_for_session(
            request,
            session_scope=rule.describe() if rule is not None else None,
        )

    return handle
