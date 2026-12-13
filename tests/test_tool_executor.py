from asyncio import CancelledError
from pathlib import Path
from unittest.mock import Mock

import pytest

from mini_agent_cli.llm import ToolCall
from mini_agent_cli.permissions import PermissionDecision, PermissionRequest
from mini_agent_cli.tool_executor import ExecutionStatus, ToolExecutor
from mini_agent_cli.tool_registry import ToolRegistry
from mini_agent_cli.tools import (
    EditResult,
    ExecuteResult,
    ReadResult,
    WorkspaceTools,
    WriteResult,
)


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr("subprocess.run", Mock(side_effect=AssertionError))
    return Mock(
        wraps=ToolRegistry(WorkspaceTools(tmp_path)), workspace_root=tmp_path.resolve()
    )


def test_read_without_approval(tmp_path: Path, registry: Mock) -> None:
    (tmp_path / "ordinary").write_text("hello", encoding="utf-8")
    handler = Mock()
    call = ToolCall("read-id", "read", {"path": "ordinary"})
    outcome = ToolExecutor(registry, approval_handler=handler).execute(call)
    assert outcome.decision is PermissionDecision.ALLOW
    assert outcome.status is ExecutionStatus.EXECUTED
    assert outcome.result == ReadResult(True, "ordinary", "hello")
    assert (outcome.call_id, outcome.name) == ("read-id", "read")
    handler.assert_not_called()
    registry.invoke.assert_called_once_with("read", call.arguments)


def test_missing_file_is_tool_failure(registry: Mock) -> None:
    outcome = ToolExecutor(registry).execute(
        ToolCall("id", "read", {"path": "missing"})
    )
    assert outcome.status is ExecutionStatus.FAILED
    assert isinstance(outcome.result, ReadResult)
    assert not outcome.result.ok and outcome.result.error
    registry.invoke.assert_called_once()


ASK_CALLS = [
    ToolCall("w", "write", {"path": "notes", "content": "a"}),
    ToolCall("e", "edit", {"path": "notes", "old_text": "a", "new_text": "b"}),
    ToolCall("x", "execute", {"argv": ["prog", ""], "timeout": 1}),
]


@pytest.mark.parametrize("call", ASK_CALLS)
def test_fresh_approval_each_time(
    registry: Mock, call: ToolCall, tmp_path: Path
) -> None:
    target = tmp_path.resolve() / "notes" if call.name != "execute" else None
    result = {
        "write": WriteResult(True, "notes"),
        "edit": EditResult(True, "notes"),
        "execute": ExecuteResult(True, ("prog", ""), exit_code=2),
    }[call.name]
    registry.invoke.return_value = result
    handler = Mock(side_effect=[True, False])
    executor = ToolExecutor(registry, approval_handler=handler)
    first = executor.execute(call)
    assert first.status is ExecutionStatus.EXECUTED
    assert first.decision is PermissionDecision.ASK
    assert first.result is result
    assert (first.call_id, first.name) == (call.call_id, call.name)
    handler.assert_called_once_with(PermissionRequest(call, tmp_path.resolve(), target))
    second = executor.execute(call)
    assert second.status is ExecutionStatus.DENIED
    assert second.decision is PermissionDecision.ASK
    assert second.result is None
    assert handler.call_count == 2
    registry.invoke.assert_called_once_with(call.name, call.arguments)


@pytest.mark.parametrize("call", ASK_CALLS)
@pytest.mark.parametrize(
    "answer",
    [
        False,
        None,
        1,
        "yes",
        RuntimeError(),
        EOFError(),
        KeyboardInterrupt(),
        CancelledError(),
    ],
)
def test_no_explicit_approval(registry: Mock, call: ToolCall, answer: object) -> None:
    handler = (
        Mock(side_effect=answer)
        if isinstance(answer, BaseException)
        else Mock(return_value=answer)
    )
    for callback in (None, handler):
        outcome = ToolExecutor(registry, approval_handler=callback).execute(call)
        assert outcome.status is ExecutionStatus.DENIED
        assert outcome.result is None
    handler.assert_called_once()
    registry.invoke.assert_not_called()


@pytest.mark.parametrize(
    "call",
    [
        ToolCall(" ", "read", {"path": "file"}),
        ToolCall("id", "", {}),
        ToolCall("id", "read", {}),
        ToolCall("id", "read", {"path": 1}),
        ToolCall("id", "read", {"path": " "}),
        ToolCall("id", "write", {"path": "a\x00", "content": "b"}),
        ToolCall("id", "write", {"path": "a", "content": "b", "overwrite": 1}),
        ToolCall("id", "edit", {"path": "a", "old_text": "", "new_text": "b"}),
        ToolCall("id", "execute", {"argv": ["prog"], "shell": True}),
        *[
            ToolCall("id", "execute", {"argv": argv})
            for argv in ([], [" "], ["prog", 1], ["prog", "\x00"])
        ],
        *[
            ToolCall("id", "execute", {"argv": ["prog"], "timeout": t})
            for t in (False, -1, float("inf"), float("nan"))
        ],
    ],
)
def test_invalid_before_policy(registry: Mock, call: ToolCall) -> None:
    policy, handler = Mock(), Mock()
    outcome = ToolExecutor(registry, policy=policy, approval_handler=handler).execute(
        call
    )
    assert outcome.status is ExecutionStatus.INVALID
    assert outcome.result is None and outcome.decision is None
    policy.decide.assert_not_called()
    handler.assert_not_called()
    registry.invoke.assert_not_called()


@pytest.mark.parametrize("name", ["read", "write", "edit"])
def test_workspace_checks_cannot_be_overridden(
    name: str, registry: Mock, tmp_path: Path
) -> None:
    policy, handler = Mock(), Mock(return_value=True)
    policy.decide.return_value = PermissionDecision.ALLOW
    executor = ToolExecutor(registry, policy=policy, approval_handler=handler)
    args = {
        "read": {},
        "write": {"content": ""},
        "edit": {"old_text": "a", "new_text": "b"},
    }[name]
    for path in ("../escape", str(tmp_path.parent / "outside")):
        outcome = executor.execute(ToolCall("id", name, {**args, "path": path}))
        assert outcome.status is ExecutionStatus.DENIED
    policy.decide.assert_not_called()
    handler.assert_not_called()
    registry.invoke.assert_not_called()


@pytest.mark.parametrize(
    "call",
    [
        ToolCall("id", "unknown", {}),
        ToolCall("id", "read", {"path": ".env"}),
        ToolCall("id", "read", {"path": "sub/file.KEY"}),
    ],
)
def test_denied_without_prompt(registry: Mock, call: ToolCall) -> None:
    handler = Mock(return_value=True)
    outcome = ToolExecutor(registry, approval_handler=handler).execute(call)
    assert outcome.status is ExecutionStatus.DENIED
    assert outcome.decision is PermissionDecision.DENY
    handler.assert_not_called()
    registry.invoke.assert_not_called()


def test_mutating_source_cannot_replace_command(registry: Mock) -> None:
    argv = ["prog", "original"]
    call = ToolCall("id", "execute", {"argv": argv, "timeout": 5})
    result = ExecuteResult(False, tuple(argv), timed_out=True)
    registry.invoke.return_value = result

    def approve(request: PermissionRequest) -> bool:
        argv[1] = "changed"
        call.arguments["timeout"] = 10
        return True

    outcome = ToolExecutor(registry, approval_handler=approve).execute(call)
    registry.invoke.assert_called_once_with(
        "execute", {"argv": ["prog", "original"], "timeout": 5}
    )
    assert outcome.result is result
    assert outcome.status is ExecutionStatus.FAILED


def test_mutated_review_is_rejected(registry: Mock) -> None:
    def approve(request: PermissionRequest) -> bool:
        argv = request.call.arguments["argv"]
        assert isinstance(argv, list)
        argv.append("changed")
        return True

    call = ToolCall("id", "execute", {"argv": ["prog"]})
    outcome = ToolExecutor(registry, approval_handler=approve).execute(call)
    assert outcome.status is ExecutionStatus.DENIED
    assert call.arguments == {"argv": ["prog"]}
    registry.invoke.assert_not_called()


def test_policy_failure_or_mutation(registry: Mock) -> None:
    def mutate(request: PermissionRequest) -> PermissionDecision:
        request.call.arguments["path"] = "other"
        return PermissionDecision.ALLOW

    policy = Mock()
    executor = ToolExecutor(registry, policy=policy)
    call = ToolCall("id", "read", {"path": "file"})
    for effect in (RuntimeError(), mutate, None):
        policy.decide.side_effect = effect
        policy.decide.return_value = "allow"
        assert executor.execute(call).status is ExecutionStatus.DENIED
    assert call.arguments == {"path": "file"}
    registry.invoke.assert_not_called()


def test_no_retry(registry: Mock) -> None:
    registry.invoke.side_effect = RuntimeError("private detail")
    outcome = ToolExecutor(registry).execute(ToolCall("id", "read", {"path": "file"}))
    assert outcome.status is ExecutionStatus.FAILED
    assert outcome.error and "private detail" not in outcome.error
    registry.invoke.assert_called_once()


def test_target_changes_after_approval(registry: Mock, tmp_path: Path) -> None:
    registry.resolve_path.side_effect = [tmp_path / "first", tmp_path / "second"]
    handler = Mock(return_value=True)
    outcome = ToolExecutor(registry, approval_handler=handler).execute(ASK_CALLS[0])
    handler.assert_called_once()
    assert outcome.status is ExecutionStatus.DENIED
    registry.invoke.assert_not_called()


def test_file_snapshot_and_edit(registry: Mock, tmp_path: Path) -> None:
    call = ToolCall("id", "write", {"path": "notes", "content": "a"})

    def approve(request: PermissionRequest) -> bool:
        call.arguments.update(path="other", content="changed", overwrite=True)
        return True

    executor = ToolExecutor(registry, approval_handler=approve)
    assert executor.execute(call).status is ExecutionStatus.EXECUTED
    assert not (tmp_path / "other").exists()
    assert (tmp_path / "notes").read_text(encoding="utf-8") == "a"
    assert executor.execute(ASK_CALLS[1]).status is ExecutionStatus.EXECUTED
    assert (tmp_path / "notes").read_text(encoding="utf-8") == "b"
    assert registry.invoke.call_count == 2


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("Symlink creation unavailable")


@pytest.mark.parametrize("target", [".env", "../outside"])
def test_alias_denied(registry: Mock, tmp_path: Path, target: str) -> None:
    _link(tmp_path / "alias", tmp_path / target)
    handler = Mock()
    call = ToolCall("id", "read", {"path": "alias"})
    outcome = ToolExecutor(registry, approval_handler=handler).execute(call)
    assert outcome.status is ExecutionStatus.DENIED
    handler.assert_not_called()
    registry.invoke.assert_not_called()


def test_retarget_during_review(registry: Mock, tmp_path: Path) -> None:
    link = tmp_path / "alias"
    _link(link, tmp_path / "first")

    def approve(request: PermissionRequest) -> bool:
        link.unlink()
        _link(link, tmp_path / "second")
        return True

    call = ToolCall("id", "write", {"path": "alias", "content": "hello"})
    outcome = ToolExecutor(registry, approval_handler=approve).execute(call)
    assert outcome.status is ExecutionStatus.DENIED
    assert link.resolve() == tmp_path.resolve() / "second"
    registry.invoke.assert_not_called()
