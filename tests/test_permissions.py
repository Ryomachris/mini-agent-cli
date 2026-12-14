import copy
import pickle
from pathlib import Path, PureWindowsPath

import pytest

from mini_agent_cli.llm import ToolCall
from mini_agent_cli.permissions import (
    MUTATING_TOOLS,
    READ_ONLY_TOOLS,
    ApprovalDecision,
    DefaultPermissionPolicy,
    ExecutionMode,
    PermissionDecision,
    PermissionEvaluation,
    PermissionRequest,
    SessionApprovalRule,
    SessionApprovalStore,
    is_sensitive,
    is_sensitive_path,
)


@pytest.mark.parametrize("name", [".env::$DATA", "ID_RSA.", "server.key "])
def test_windows_filename_aliases(name: str) -> None:
    assert is_sensitive(PureWindowsPath(name))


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


def test_list_dir_rejects_sensitive_ancestor(tmp_path: Path) -> None:
    call = ToolCall("id", "list_dir", {"path": ".env.local/sub"})
    request = PermissionRequest(call, tmp_path, tmp_path / ".env.local/sub")
    assert DefaultPermissionPolicy().decide(request) is PermissionDecision.DENY


@pytest.mark.parametrize("name", ["read", "list_dir", "unknown"])
def test_unknown_or_unresolved_read(tmp_path: Path, name: str) -> None:
    request = PermissionRequest(ToolCall("id", name, {"path": "file"}), tmp_path)
    assert DefaultPermissionPolicy().decide(request) is PermissionDecision.DENY


def test_tool_sets_and_enums() -> None:
    assert READ_ONLY_TOOLS == frozenset({"read", "list_dir", "glob", "grep"})
    assert MUTATING_TOOLS == frozenset({"write", "edit", "execute"})
    assert READ_ONLY_TOOLS.isdisjoint(MUTATING_TOOLS)
    assert ExecutionMode.EDIT.value == "edit"
    assert ExecutionMode.READ_ONLY.value == "read-only"
    assert ApprovalDecision.DENY.value == "deny"
    assert ApprovalDecision.ALLOW_ONCE.value == "allow_once"
    assert ApprovalDecision.ALLOW_SESSION.value == "allow_session"


def test_is_sensitive_path_checks_workspace_and_components(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    assert is_sensitive_path("notes.txt", None, root)
    assert is_sensitive_path("outside.txt", root.parent / "outside.txt", root)
    assert is_sensitive_path(".env", root / ".env", root)
    assert is_sensitive_path("sub/.env.local", root / "sub/.env.local", root)
    assert is_sensitive_path(".env/file.txt", root / ".env/file.txt", root)
    assert is_sensitive_path("alias.txt", root / "secrets/id_rsa", root)
    assert is_sensitive_path("alias.txt", root / ".env.prod/data.txt", root)
    assert not is_sensitive_path("notes.txt", root / "notes.txt", root)
    assert not is_sensitive_path(str(root / "src/app.py"), root / "src/app.py", root)


def test_session_approval_rule_describe() -> None:
    assert (
        SessionApprovalRule("write").describe()
        == "write (non-sensitive workspace files)"
    )
    assert (
        SessionApprovalRule("edit").describe() == "edit (non-sensitive workspace files)"
    )
    assert (
        SessionApprovalRule("execute", ("pytest", "-q")).describe()
        == 'execute ["pytest", "-q"]'
    )
    with pytest.raises(ValueError):
        SessionApprovalRule("execute").describe()


def test_session_approval_store_is_not_serializable() -> None:
    store = SessionApprovalStore()
    with pytest.raises(TypeError, match="in-memory only"):
        pickle.dumps(store)
    with pytest.raises(TypeError, match="in-memory only"):
        copy.copy(store)
    with pytest.raises(TypeError, match="in-memory only"):
        store.__getstate__()
    with pytest.raises(TypeError, match="in-memory only"):
        store.__reduce__()


def test_session_approval_store_grants_matches_and_clears(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    store = SessionApprovalStore()

    write_ok = PermissionRequest(
        ToolCall("w1", "write", {"path": "notes.txt", "content": "hi"}),
        root,
        root / "notes.txt",
    )
    write_other = PermissionRequest(
        ToolCall("w2", "write", {"path": "src/app.py", "content": "x"}),
        root,
        root / "src/app.py",
    )
    write_sensitive = PermissionRequest(
        ToolCall("w3", "write", {"path": ".env", "content": "SECRET=1"}),
        root,
        root / ".env",
    )
    write_sensitive_ancestor = PermissionRequest(
        ToolCall("w4", "write", {"path": ".env.local/sub.txt", "content": "x"}),
        root,
        root / ".env.local/sub.txt",
    )
    write_unresolved = PermissionRequest(
        ToolCall("w5", "write", {"path": "notes.txt", "content": "x"}),
        root,
        None,
    )
    exec_ok = PermissionRequest(
        ToolCall("x1", "execute", {"argv": ["pytest", "-q"], "timeout": 5}),
        root,
    )
    exec_same_argv_diff_timeout = PermissionRequest(
        ToolCall("x2", "execute", {"argv": ["pytest", "-q"], "timeout": 30}),
        root,
    )
    exec_diff_argv = PermissionRequest(
        ToolCall("x3", "execute", {"argv": ["pytest", "-v"]}),
        root,
    )
    exec_blank = PermissionRequest(
        ToolCall("x4", "execute", {"argv": ["  "]}),
        root,
    )
    read_req = PermissionRequest(
        ToolCall("r1", "read", {"path": "notes.txt"}),
        root,
        root / "notes.txt",
    )

    assert store.is_eligible(write_ok)
    assert not store.is_eligible(write_sensitive)
    assert not store.is_eligible(write_sensitive_ancestor)
    assert not store.is_eligible(write_unresolved)
    assert store.is_eligible(exec_ok)
    assert not store.is_eligible(exec_blank)
    assert not store.is_eligible(read_req)

    assert store.grant_for_request(write_sensitive) is None
    assert store.grant_for_request(read_req) is None
    assert len(store) == 0

    rule_w = store.grant_for_request(write_ok)
    assert rule_w == SessionApprovalRule("write")
    assert store.grant_for_request(write_other) == rule_w
    rule_x = store.grant_for_request(exec_ok)
    assert rule_x == SessionApprovalRule("execute", ("pytest", "-q"))

    assert store.list_rules() == (rule_w, rule_x)
    assert len(store) == 2

    assert store.match(write_other) == rule_w
    assert store.match(write_sensitive) is None
    assert store.match(write_sensitive_ancestor) is None
    assert store.match(exec_same_argv_diff_timeout) == rule_x
    assert store.match(exec_diff_argv) is None

    assert store.clear() == 2
    assert len(store) == 0
    assert store.list_rules() == ()
    assert store.match(write_other) is None


def test_default_policy_modes_and_session_evaluation(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    store = SessionApprovalStore()
    policy = DefaultPermissionPolicy(mode=ExecutionMode.EDIT, session_approvals=store)

    write_ok = PermissionRequest(
        ToolCall("w1", "write", {"path": "notes.txt", "content": "hi"}),
        root,
        root / "notes.txt",
    )
    write_sensitive = PermissionRequest(
        ToolCall("w2", "write", {"path": ".env", "content": "x"}),
        root,
        root / ".env",
    )
    exec_ok = PermissionRequest(
        ToolCall("x1", "execute", {"argv": ["pytest"]}),
        root,
    )
    read_ok = PermissionRequest(
        ToolCall("r1", "read", {"path": "notes.txt"}),
        root,
        root / "notes.txt",
    )
    glob_ok = PermissionRequest(
        ToolCall("g1", "glob", {"pattern": "*.py"}),
        root,
    )

    assert policy.mode is ExecutionMode.EDIT
    assert policy.session_approvals is store
    assert policy.evaluate(write_ok) == PermissionEvaluation(PermissionDecision.ASK)
    assert policy.can_grant_session_approval(write_ok) == SessionApprovalRule("write")
    assert policy.can_grant_session_approval(write_sensitive) is None

    assert policy.record_session_approval(write_ok) == SessionApprovalRule("write")
    eval_write = policy.evaluate(write_ok)
    assert eval_write.decision is PermissionDecision.ALLOW
    assert eval_write.matched_rule == SessionApprovalRule("write")
    assert eval_write.reason == (
        "Approved by session rule: write (non-sensitive workspace files)"
    )

    # Sensitive writes never match session rules.
    assert policy.evaluate(write_sensitive) == PermissionEvaluation(
        PermissionDecision.ASK
    )
    assert policy.record_session_approval(write_sensitive) is None

    # Switching to READ_ONLY clears session approvals and denies mutating tools.
    cleared = policy.set_mode(ExecutionMode.READ_ONLY)
    assert cleared == 1
    assert len(store) == 0
    assert policy.mode.value == ExecutionMode.READ_ONLY.value
    for mutating in (write_ok, write_sensitive, exec_ok):
        ev = policy.evaluate(mutating)
        assert ev.decision is PermissionDecision.DENY
        assert ev.reason == "Denied by policy: read-only mode is active."
        assert ev.matched_rule is None
    assert policy.can_grant_session_approval(write_ok) is None
    assert policy.record_session_approval(write_ok) is None
    assert policy.evaluate(read_ok) == PermissionEvaluation(PermissionDecision.ALLOW)
    assert policy.evaluate(glob_ok) == PermissionEvaluation(PermissionDecision.ALLOW)

    assert policy.set_mode(ExecutionMode.EDIT) == 0
    assert policy.clear_session_approvals() == 0

    plain_policy = DefaultPermissionPolicy()
    assert plain_policy.set_mode(ExecutionMode.READ_ONLY) == 0
    assert plain_policy.clear_session_approvals() == 0
    assert plain_policy.can_grant_session_approval(write_ok) is None
    assert plain_policy.record_session_approval(write_ok) is None
