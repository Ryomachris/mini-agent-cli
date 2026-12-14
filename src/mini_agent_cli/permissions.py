"""Permission decisions and per-call approval for validated requests."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePath, PureWindowsPath
from typing import Literal, Never, Protocol

from .llm import ToolCall

READ_ONLY_TOOLS: frozenset[str] = frozenset({"read", "list_dir", "glob", "grep"})
MUTATING_TOOLS: frozenset[str] = frozenset({"write", "edit", "execute"})


class PermissionDecision(Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class ExecutionMode(Enum):
    EDIT = "edit"
    READ_ONLY = "read-only"


class ApprovalDecision(Enum):
    DENY = "deny"
    ALLOW_ONCE = "allow_once"
    ALLOW_SESSION = "allow_session"


@dataclass(frozen=True)
class PermissionRequest:
    call: ToolCall
    workspace_root: Path
    resolved_path: Path | None = None


type ApprovalHandler = Callable[[PermissionRequest], bool | ApprovalDecision]


class PermissionPolicy(Protocol):
    def decide(self, request: PermissionRequest) -> PermissionDecision: ...


def is_sensitive(path: PurePath) -> bool:
    name = path.name.casefold()
    if isinstance(path, PureWindowsPath):
        # Check the underlying filename for Windows streams and trailing aliases.
        name = name.partition(":")[0].rstrip(" .")
    return (
        name in {".env", "id_rsa", "id_ed25519"}
        or name.startswith(".env.")
        or name.endswith(".key")
    )


def is_sensitive_path(
    requested_path: str, resolved_path: Path | None, workspace_root: Path
) -> bool:
    if resolved_path is None or not resolved_path.is_relative_to(workspace_root):
        return True
    requested = Path(requested_path)
    relative = resolved_path.relative_to(workspace_root)
    return (
        is_sensitive(requested)
        or is_sensitive(resolved_path)
        or any(is_sensitive(Path(part)) for part in requested.parts + relative.parts)
    )


@dataclass(frozen=True)
class SessionApprovalRule:
    tool: Literal["write", "edit", "execute"]
    argv: tuple[str, ...] | None = None

    def describe(self) -> str:
        if self.tool == "write":
            return "write (non-sensitive workspace files)"
        if self.tool == "edit":
            return "edit (non-sensitive workspace files)"
        if self.tool == "execute" and self.argv is not None:
            return f"execute {json.dumps(list(self.argv), ensure_ascii=False)}"
        raise ValueError("Invalid session approval rule.")


class SessionApprovalStore:
    """In-memory store of session-scoped approval rules."""

    def __init__(self) -> None:
        self._rules: list[SessionApprovalRule] = []

    def __getstate__(self) -> Never:
        raise TypeError(
            "SessionApprovalStore is in-memory only and cannot be serialized."
        )

    def __reduce__(self) -> Never:
        raise TypeError(
            "SessionApprovalStore is in-memory only and cannot be serialized."
        )

    def rule_for_request(
        self, request: PermissionRequest
    ) -> SessionApprovalRule | None:
        name = request.call.name
        if name in ("write", "edit"):
            path = request.call.arguments.get("path")
            if (
                not isinstance(path, str)
                or request.resolved_path is None
                or is_sensitive_path(
                    path, request.resolved_path, request.workspace_root
                )
            ):
                return None
            return SessionApprovalRule(tool="write" if name == "write" else "edit")
        if name == "execute":
            argv = request.call.arguments.get("argv")
            if (
                not isinstance(argv, list)
                or not argv
                or not all(isinstance(arg, str) for arg in argv)
                or not argv[0].strip()
            ):
                return None
            return SessionApprovalRule(tool="execute", argv=tuple(argv))
        return None

    def is_eligible(self, request: PermissionRequest) -> bool:
        return self.rule_for_request(request) is not None

    def grant_for_request(
        self, request: PermissionRequest
    ) -> SessionApprovalRule | None:
        rule = self.rule_for_request(request)
        if rule is None:
            return None
        if rule not in self._rules:
            self._rules.append(rule)
        return rule

    def match(self, request: PermissionRequest) -> SessionApprovalRule | None:
        rule = self.rule_for_request(request)
        if rule is not None and rule in self._rules:
            return rule
        return None

    def list_rules(self) -> tuple[SessionApprovalRule, ...]:
        return tuple(self._rules)

    def clear(self) -> int:
        count = len(self._rules)
        self._rules.clear()
        return count

    def __len__(self) -> int:
        return len(self._rules)


@dataclass(frozen=True)
class PermissionEvaluation:
    decision: PermissionDecision
    reason: str | None = None
    matched_rule: SessionApprovalRule | None = None


class DefaultPermissionPolicy:
    """Allow ordinary reads and require approval for changes and commands."""

    def __init__(
        self,
        *,
        mode: ExecutionMode = ExecutionMode.EDIT,
        session_approvals: SessionApprovalStore | None = None,
    ) -> None:
        self._mode = mode
        self._session_approvals = session_approvals

    @property
    def mode(self) -> ExecutionMode:
        return self._mode

    @property
    def session_approvals(self) -> SessionApprovalStore | None:
        return self._session_approvals

    def set_mode(self, mode: ExecutionMode) -> int:
        self._mode = mode
        if mode is ExecutionMode.READ_ONLY and self._session_approvals is not None:
            return self._session_approvals.clear()
        return 0

    def clear_session_approvals(self) -> int:
        if self._session_approvals is None:
            return 0
        return self._session_approvals.clear()

    def can_grant_session_approval(
        self, request: PermissionRequest
    ) -> SessionApprovalRule | None:
        if self._mode is not ExecutionMode.EDIT or self._session_approvals is None:
            return None
        return self._session_approvals.rule_for_request(request)

    def record_session_approval(
        self, request: PermissionRequest
    ) -> SessionApprovalRule | None:
        if self._mode is not ExecutionMode.EDIT or self._session_approvals is None:
            return None
        return self._session_approvals.grant_for_request(request)

    def evaluate(self, request: PermissionRequest) -> PermissionEvaluation:
        if request.call.name in ("glob", "grep"):
            # Patterns are validated before policy evaluation and searched from root.
            return PermissionEvaluation(PermissionDecision.ALLOW)
        if request.call.name in ("read", "list_dir"):
            path = request.call.arguments.get("path")
            target = request.resolved_path
            if not isinstance(path, str) or target is None:
                return PermissionEvaluation(PermissionDecision.DENY)
            if not target.is_relative_to(request.workspace_root):
                return PermissionEvaluation(PermissionDecision.DENY)
            if request.call.name == "list_dir":
                requested = Path(path)
                relative = target.relative_to(request.workspace_root)
                if requested.anchor or any(
                    is_sensitive(Path(part))
                    for part in requested.parts + relative.parts
                ):
                    return PermissionEvaluation(PermissionDecision.DENY)
                return PermissionEvaluation(PermissionDecision.ALLOW)
            if not is_sensitive(Path(path)) and not is_sensitive(target):
                return PermissionEvaluation(PermissionDecision.ALLOW)
            return PermissionEvaluation(PermissionDecision.DENY)
        if request.call.name in ("write", "edit", "execute"):
            if self._mode is ExecutionMode.READ_ONLY:
                return PermissionEvaluation(
                    PermissionDecision.DENY,
                    reason="Denied by policy: read-only mode is active.",
                )
            if request.call.name in ("write", "edit"):
                path = request.call.arguments.get("path")
                if not isinstance(path, str) or is_sensitive_path(
                    path, request.resolved_path, request.workspace_root
                ):
                    return PermissionEvaluation(PermissionDecision.ASK)
            if (
                self._session_approvals is not None
                and (matched := self._session_approvals.match(request)) is not None
            ):
                return PermissionEvaluation(
                    PermissionDecision.ALLOW,
                    reason=f"Approved by session rule: {matched.describe()}",
                    matched_rule=matched,
                )
            return PermissionEvaluation(PermissionDecision.ASK)
        return PermissionEvaluation(PermissionDecision.DENY)

    def decide(self, request: PermissionRequest) -> PermissionDecision:
        return self.evaluate(request).decision
