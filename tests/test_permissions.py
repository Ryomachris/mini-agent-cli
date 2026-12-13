from pathlib import Path, PureWindowsPath

import pytest

from mini_agent_cli.llm import ToolCall
from mini_agent_cli.permissions import (
    DefaultPermissionPolicy,
    PermissionDecision,
    PermissionRequest,
    _sensitive,
)


@pytest.mark.parametrize("name", [".env::$DATA", "ID_RSA.", "server.key "])
def test_windows_filename_aliases(name: str) -> None:
    assert _sensitive(PureWindowsPath(name))


@pytest.mark.parametrize(
    "name",
    [".env", ".ENV.local", ".env.production", "ID_RSA", "id_ed25519", "server.KEY"],
)
@pytest.mark.parametrize("alias", [True, False])
def test_sensitive_name_on_either_side(tmp_path: Path, name: str, alias: bool) -> None:
    requested, target = ("public", name) if alias else (name, "public")
    call = ToolCall("id", "read", {"path": f"sub/{requested}"})
    request = PermissionRequest(call, tmp_path, tmp_path / target)
    assert DefaultPermissionPolicy().decide(request) is PermissionDecision.DENY


@pytest.mark.parametrize("name", ["read", "unknown"])
def test_unknown_or_unresolved_read(tmp_path: Path, name: str) -> None:
    request = PermissionRequest(ToolCall("id", name, {"path": "file"}), tmp_path)
    assert DefaultPermissionPolicy().decide(request) is PermissionDecision.DENY
