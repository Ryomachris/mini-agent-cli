"""Authorize and dispatch one untrusted model request synchronously."""

from asyncio import CancelledError
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum

from .checkpoints import PendingMutation, WorkspaceCheckpointStore
from .llm import ToolCall
from .permissions import (
    ApprovalDecision,
    ApprovalHandler,
    DefaultPermissionPolicy,
    PermissionDecision,
    PermissionEvaluation,
    PermissionPolicy,
    PermissionRequest,
)
from .tool_registry import ToolRegistry, ToolResult, UnknownToolError
from .tools import ExecuteResult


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
    approved_by_session: bool = False


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        *,
        policy: PermissionPolicy | None = None,
        approval_handler: ApprovalHandler | None = None,
        propagate_approval_interrupt: bool = False,
        checkpoints: WorkspaceCheckpointStore | None = None,
    ) -> None:
        self._registry = registry
        self._policy = DefaultPermissionPolicy() if policy is None else policy
        self._approval_handler = approval_handler
        self._propagate_approval_interrupt = propagate_approval_interrupt
        self._checkpoints = checkpoints

    def _request_approval(self, request: PermissionRequest) -> ApprovalDecision:
        if self._approval_handler is None:
            return ApprovalDecision.DENY
        review = deepcopy(request)
        try:
            raw = self._approval_handler(review)
        except KeyboardInterrupt:
            if self._propagate_approval_interrupt:
                raise
            return ApprovalDecision.DENY
        except (Exception, CancelledError):
            return ApprovalDecision.DENY
        if review != request:
            return ApprovalDecision.DENY
        if raw is True:
            return ApprovalDecision.ALLOW_ONCE
        if isinstance(raw, ApprovalDecision):
            return raw
        return ApprovalDecision.DENY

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
            if isinstance(self._policy, DefaultPermissionPolicy):
                evaluation = self._policy.evaluate(policy_request)
            else:
                evaluation = PermissionEvaluation(self._policy.decide(policy_request))
            if policy_request != request:
                return denied("Policy changed the request.", None)
        except (Exception, KeyboardInterrupt, CancelledError):
            return denied("Policy evaluation failed.", None)

        decision = evaluation.decision
        approval = ApprovalDecision.DENY
        if decision is PermissionDecision.ASK:
            approval = self._request_approval(request)
            if approval is ApprovalDecision.DENY:
                return denied("Approval not granted.", decision)
        elif decision is PermissionDecision.DENY:
            return denied(evaluation.reason or "Denied by policy.")
        elif decision is not PermissionDecision.ALLOW:
            return denied("Unrecognized permission decision.", None)

        if isinstance(path, str):
            try:
                if self._registry.resolve_path(path) != target:
                    return denied("Workspace target changed.", decision)
            except (ValueError, OSError, RuntimeError):
                return denied("Unsafe workspace path.", decision)

        if approval is ApprovalDecision.ALLOW_SESSION and isinstance(
            self._policy, DefaultPermissionPolicy
        ):
            self._policy.record_session_approval(request)

        pending_mutation: PendingMutation | None = None
        if (
            self._checkpoints is not None
            and name in ("write", "edit")
            and isinstance(path, str)
            and target is not None
        ):
            try:
                pending_mutation = self._checkpoints.capture_before_mutation(
                    path, target
                )
            except Exception:
                pending_mutation = None

        approved_by_session = evaluation.matched_rule is not None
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
                approved_by_session=approved_by_session,
            )
        if self._checkpoints is not None:
            try:
                if (
                    name in ("write", "edit")
                    and result.ok
                    and pending_mutation is not None
                ):
                    self._checkpoints.record_after_mutation(pending_mutation)
                elif (
                    name == "execute"
                    and isinstance(result, ExecuteResult)
                    and (result.ok or result.timed_out)
                ):
                    self._checkpoints.record_command(result.argv)
            except Exception:
                pass
        status = ExecutionStatus.EXECUTED if result.ok else ExecutionStatus.FAILED
        return ToolExecutionOutcome(
            call_id,
            name,
            status,
            decision,
            result=result,
            approved_by_session=approved_by_session,
        )
