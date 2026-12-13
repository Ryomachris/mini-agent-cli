"""Authorize and dispatch one untrusted model request synchronously."""

from asyncio import CancelledError
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum

from .llm import ToolCall
from .permissions import (
    ApprovalHandler,
    DefaultPermissionPolicy,
    PermissionDecision,
    PermissionPolicy,
    PermissionRequest,
)
from .tool_registry import ToolRegistry, ToolResult, UnknownToolError


class ExecutionStatus(Enum):
    EXECUTED = "executed"
    DENIED = "denied"
    INVALID = "invalid"
    FAILED = "failed"


@dataclass(frozen=True)
class ToolExecutionOutcome:
    call_id: str
    name: str
    status: ExecutionStatus
    decision: PermissionDecision | None
    result: ToolResult | None = None
    error: str | None = None


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        *,
        policy: PermissionPolicy | None = None,
        approval_handler: ApprovalHandler | None = None,
        propagate_approval_interrupt: bool = False,
    ) -> None:
        self._registry = registry
        self._policy = DefaultPermissionPolicy() if policy is None else policy
        self._approval_handler = approval_handler
        self._propagate_approval_interrupt = propagate_approval_interrupt

    def _approved(self, request: PermissionRequest) -> bool:
        if self._approval_handler is None:
            return False
        review = deepcopy(request)
        try:
            return self._approval_handler(review) is True and review == request
        except KeyboardInterrupt:
            if self._propagate_approval_interrupt:
                raise
            return False
        except (Exception, CancelledError):
            return False

    def execute(self, call: ToolCall) -> ToolExecutionOutcome:
        """Keep the execution snapshot private, including nested command arguments."""
        call_id, name = call.call_id, call.name

        def denied(
            message: str, decision: PermissionDecision | None = PermissionDecision.DENY
        ) -> ToolExecutionOutcome:
            return ToolExecutionOutcome(
                call_id, name, ExecutionStatus.DENIED, decision, error=message
            )

        try:
            if (
                not isinstance(call_id, str)
                or not call_id.strip()
                or not isinstance(name, str)
                or not name.strip()
            ):
                raise ValueError("Invalid call metadata.")
            snapshot = deepcopy(call)
            self._registry.validate(name, snapshot.arguments)
        except UnknownToolError:
            return denied("Unknown tool.")
        except (ValueError, RecursionError):
            return ToolExecutionOutcome(
                call_id,
                name,
                ExecutionStatus.INVALID,
                None,
                error="Invalid tool request.",
            )

        path = snapshot.arguments.get("path")
        try:
            target = (
                self._registry.resolve_path(path) if isinstance(path, str) else None
            )
        except (ValueError, OSError, RuntimeError):
            return denied("Unsafe workspace path.")

        request = PermissionRequest(snapshot, self._registry.workspace_root, target)
        try:
            policy_request = deepcopy(request)
            decision = self._policy.decide(policy_request)
            if policy_request != request:
                return denied("Policy changed the request.", None)
        except (Exception, KeyboardInterrupt, CancelledError):
            return denied("Policy evaluation failed.", None)

        if decision is PermissionDecision.ASK:
            if not self._approved(request):
                return denied("Approval not granted.", decision)
        elif decision is PermissionDecision.DENY:
            return denied("Denied by policy.")
        elif decision is not PermissionDecision.ALLOW:
            return denied("Unrecognized permission decision.", None)

        if isinstance(path, str):
            try:
                if self._registry.resolve_path(path) != target:
                    return denied("Workspace target changed.", decision)
            except (ValueError, OSError, RuntimeError):
                return denied("Unsafe workspace path.", decision)

        try:
            result = self._registry.invoke(name, snapshot.arguments)
        except Exception:
            # The tool may already have produced side effects. Never retry.
            return ToolExecutionOutcome(
                call_id,
                name,
                ExecutionStatus.FAILED,
                decision,
                error="Tool dispatch failed.",
            )
        status = ExecutionStatus.EXECUTED if result.ok else ExecutionStatus.FAILED
        return ToolExecutionOutcome(call_id, name, status, decision, result=result)
