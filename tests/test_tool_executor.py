from asyncio import CancelledError
from pathlib import Path
from unittest.mock import Mock

import pytest

from mini_agent_cli.checkpoints import WorkspaceCheckpointStore
from mini_agent_cli.llm import ToolCall
from mini_agent_cli.permissions import (
    ApprovalDecision,
    DefaultPermissionPolicy,
    ExecutionMode,
    PermissionDecision,
    PermissionRequest,
    SessionApprovalStore,
)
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
    monkeypatch.setattr(
        "mini_agent_cli.tools.run_bounded", Mock(side_effect=AssertionError)
    )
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
        *[
            ToolCall("id", "read", {"path": "file", key: value})
            for key, value in (
                ("offset", -1),
                ("column", True),
                ("limit", 0),
                ("limit", 1001),
                ("limit", 2.5),
            )
        ],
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


def test_session_approval_write_and_sensitive_isolation(
    registry: Mock, tmp_path: Path
) -> None:
    store = SessionApprovalStore()
    policy = DefaultPermissionPolicy(session_approvals=store)
    handler = Mock(
        side_effect=[
            ApprovalDecision.ALLOW_SESSION,
            ApprovalDecision.DENY,
            ApprovalDecision.ALLOW_ONCE,
        ]
    )
    executor = ToolExecutor(registry, policy=policy, approval_handler=handler)

    first = executor.execute(
        ToolCall("w1", "write", {"path": "first.txt", "content": "one"})
    )
    assert first.status is ExecutionStatus.EXECUTED
    assert first.decision is PermissionDecision.ASK
    assert not first.approved_by_session

    second = executor.execute(
        ToolCall("w2", "write", {"path": "second.txt", "content": "two"})
    )
    assert second.status is ExecutionStatus.EXECUTED
    assert second.decision is PermissionDecision.ALLOW
    assert second.approved_by_session
    assert handler.call_count == 1

    # Sensitive files never inherit the write session approval.
    env_write = executor.execute(
        ToolCall("w3", "write", {"path": ".env", "content": "SECRET=1"})
    )
    assert env_write.status is ExecutionStatus.DENIED
    assert env_write.decision is PermissionDecision.ASK
    assert not env_write.approved_by_session
    assert handler.call_count == 2

    # Edit requires its own approval rule.
    edit_call = executor.execute(
        ToolCall(
            "e1", "edit", {"path": "first.txt", "old_text": "one", "new_text": "1"}
        )
    )
    assert edit_call.status is ExecutionStatus.EXECUTED
    assert edit_call.decision is PermissionDecision.ASK
    assert not edit_call.approved_by_session
    assert handler.call_count == 3


def test_session_approval_execute_exact_argv_match(
    registry: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "mini_agent_cli.tools.run_bounded",
        Mock(return_value=ExecuteResult(True, ("prog", "-q"), exit_code=0)),
    )
    registry.invoke.return_value = ExecuteResult(True, ("prog", "-q"), exit_code=0)
    store = SessionApprovalStore()
    policy = DefaultPermissionPolicy(session_approvals=store)
    handler = Mock(side_effect=[ApprovalDecision.ALLOW_SESSION, ApprovalDecision.DENY])
    executor = ToolExecutor(registry, policy=policy, approval_handler=handler)

    first = executor.execute(
        ToolCall("x1", "execute", {"argv": ["prog", "-q"], "timeout": 5})
    )
    assert first.status is ExecutionStatus.EXECUTED
    assert not first.approved_by_session

    second = executor.execute(
        ToolCall("x2", "execute", {"argv": ["prog", "-q"], "timeout": 15})
    )
    assert second.status is ExecutionStatus.EXECUTED
    assert second.decision is PermissionDecision.ALLOW
    assert second.approved_by_session
    assert handler.call_count == 1

    different_argv = executor.execute(
        ToolCall("x3", "execute", {"argv": ["prog", "-v"]})
    )
    assert different_argv.status is ExecutionStatus.DENIED
    assert handler.call_count == 2


def test_toctou_failure_does_not_record_session_approval(
    registry: Mock, tmp_path: Path
) -> None:
    store = SessionApprovalStore()
    policy = DefaultPermissionPolicy(session_approvals=store)
    registry.resolve_path.side_effect = [tmp_path / "first", tmp_path / "second"]
    handler = Mock(return_value=ApprovalDecision.ALLOW_SESSION)
    executor = ToolExecutor(registry, policy=policy, approval_handler=handler)

    outcome = executor.execute(
        ToolCall("w1", "write", {"path": "notes.txt", "content": "hello"})
    )
    assert outcome.status is ExecutionStatus.DENIED
    assert len(store) == 0
    registry.invoke.assert_not_called()


def test_mutated_review_with_allow_session_is_denied_and_not_recorded(
    registry: Mock,
) -> None:
    store = SessionApprovalStore()
    policy = DefaultPermissionPolicy(session_approvals=store)

    def tamper(request: PermissionRequest) -> ApprovalDecision:
        request.call.arguments["path"] = "tampered.txt"
        return ApprovalDecision.ALLOW_SESSION

    outcome = ToolExecutor(registry, policy=policy, approval_handler=tamper).execute(
        ToolCall("w1", "write", {"path": "notes.txt", "content": "hello"})
    )
    assert outcome.status is ExecutionStatus.DENIED
    assert len(store) == 0
    registry.invoke.assert_not_called()


def test_read_only_mode_denies_mutating_tools_and_allows_reads(
    registry: Mock, tmp_path: Path
) -> None:
    (tmp_path / "readme.txt").write_text("hi", encoding="utf-8")
    policy = DefaultPermissionPolicy(mode=ExecutionMode.READ_ONLY)
    handler = Mock(return_value=ApprovalDecision.ALLOW_ONCE)
    executor = ToolExecutor(registry, policy=policy, approval_handler=handler)

    for call in ASK_CALLS:
        outcome = executor.execute(call)
        assert outcome.status is ExecutionStatus.DENIED
        assert outcome.decision is PermissionDecision.DENY
        assert outcome.error == "Denied by policy: read-only mode is active."
        assert not outcome.approved_by_session

    handler.assert_not_called()
    read_outcome = executor.execute(ToolCall("r1", "read", {"path": "readme.txt"}))
    assert read_outcome.status is ExecutionStatus.EXECUTED
    assert not read_outcome.approved_by_session


def test_custom_policy_uses_decide_not_evaluate(registry: Mock) -> None:
    policy = Mock()
    policy.decide.return_value = PermissionDecision.ALLOW
    registry.invoke.return_value = ReadResult(True, "file", "data")
    outcome = ToolExecutor(registry, policy=policy).execute(
        ToolCall("r1", "read", {"path": "file"})
    )
    assert outcome.status is ExecutionStatus.EXECUTED
    assert not outcome.approved_by_session
    policy.decide.assert_called_once()
    policy.evaluate.assert_not_called()


def test_executor_records_successful_mutations_and_commands_only(
    registry: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = WorkspaceCheckpointStore(tmp_path)
    store.begin_turn()
    executor = ToolExecutor(
        registry, approval_handler=lambda _: True, checkpoints=store
    )

    # Denied write must not be recorded.
    denied_executor = ToolExecutor(
        registry, approval_handler=lambda _: False, checkpoints=store
    )
    denied = denied_executor.execute(
        ToolCall("w-deny", "write", {"path": "denied.txt", "content": "no"})
    )
    assert denied.status is ExecutionStatus.DENIED

    # Successful write and edit are recorded.
    assert (
        executor.execute(
            ToolCall("w-ok", "write", {"path": "notes.txt", "content": "hello"})
        ).status
        is ExecutionStatus.EXECUTED
    )
    # Failed write (overwrite=False on existing file) must not overwrite or pollute.
    failed_write = executor.execute(
        ToolCall("w-fail", "write", {"path": "notes.txt", "content": "overwrite"})
    )
    assert failed_write.status is ExecutionStatus.FAILED
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "hello"

    # Failed edit (old_text missing) must not be recorded.
    failed_edit = executor.execute(
        ToolCall(
            "e-fail",
            "edit",
            {"path": "notes.txt", "old_text": "missing", "new_text": "x"},
        )
    )
    assert failed_edit.status is ExecutionStatus.FAILED

    # Successful edit updates snapshot.
    assert (
        executor.execute(
            ToolCall(
                "e-ok",
                "edit",
                {"path": "notes.txt", "old_text": "hello", "new_text": "world"},
            )
        ).status
        is ExecutionStatus.EXECUTED
    )

    # Successful and timed-out execute are recorded; failed spawn is not.
    registry.invoke = Mock(
        side_effect=[
            ExecuteResult(True, ("prog", "ok"), exit_code=0),
            ExecuteResult(False, ("prog", "timed"), timed_out=True),
            ExecuteResult(
                False, ("prog", "missing"), timed_out=False, error="not found"
            ),
        ]
    )
    assert (
        executor.execute(ToolCall("x-ok", "execute", {"argv": ["prog", "ok"]})).status
        is ExecutionStatus.EXECUTED
    )
    assert (
        executor.execute(
            ToolCall("x-timeout", "execute", {"argv": ["prog", "timed"]})
        ).status
        is ExecutionStatus.FAILED
    )
    assert (
        executor.execute(
            ToolCall("x-fail", "execute", {"argv": ["prog", "missing"]})
        ).status
        is ExecutionStatus.FAILED
    )

    checkpoint = store.finish_turn(committed=True)
    assert checkpoint is not None
    assert [f.relative_path for f in checkpoint.files] == ["notes.txt"]
    assert checkpoint.files[0].existed_before is False
    assert checkpoint.executed_commands == (("prog", "ok"), ("prog", "timed"))

    undo = store.undo_last_turn()
    assert undo.ok
    assert undo.deleted == ("notes.txt",)
    assert not (tmp_path / "notes.txt").exists()


def test_executor_checkpoint_errors_do_not_break_tool_execution(
    registry: Mock, tmp_path: Path
) -> None:
    checkpoints = Mock(spec=WorkspaceCheckpointStore)
    checkpoints.capture_before_mutation.side_effect = RuntimeError("boom")
    executor = ToolExecutor(
        registry, approval_handler=lambda _: True, checkpoints=checkpoints
    )
    outcome = executor.execute(
        ToolCall("w1", "write", {"path": "ok.txt", "content": "hi"})
    )
    assert outcome.status is ExecutionStatus.EXECUTED
    assert (tmp_path / "ok.txt").read_text(encoding="utf-8") == "hi"
    checkpoints.record_after_mutation.assert_not_called()
