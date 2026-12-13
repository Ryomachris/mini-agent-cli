"""Permission decisions and per-call approval for validated requests."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePath, PureWindowsPath
from typing import Protocol

from .llm import ToolCall


class PermissionDecision(Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class PermissionRequest:
    call: ToolCall
    workspace_root: Path
    resolved_path: Path | None = None


type ApprovalHandler = Callable[[PermissionRequest], bool]


class PermissionPolicy(Protocol):
    def decide(self, request: PermissionRequest) -> PermissionDecision: ...


def _sensitive(path: PurePath) -> bool:
    name = path.name.casefold()
    if isinstance(path, PureWindowsPath):
        # Check the underlying filename for Windows streams and trailing aliases.
        name = name.partition(":")[0].rstrip(" .")
    return (
        name in {".env", "id_rsa", "id_ed25519"}
        or name.startswith(".env.")
        or name.endswith(".key")
    )


class DefaultPermissionPolicy:
    """Allow ordinary reads and require approval for changes and commands."""

    def decide(self, request: PermissionRequest) -> PermissionDecision:
        if request.call.name == "read":
            path = request.call.arguments.get("path")
            target = request.resolved_path
            if (
                isinstance(path, str)
                and target is not None
                and target.is_relative_to(request.workspace_root)
                and not _sensitive(Path(path))
                and not _sensitive(target)
            ):
                return PermissionDecision.ALLOW
        elif request.call.name in ("write", "edit", "execute"):
            return PermissionDecision.ASK
        return PermissionDecision.DENY
