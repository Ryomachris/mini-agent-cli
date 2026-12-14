import os
import pickle
from pathlib import Path

import pytest

from mini_agent_cli.checkpoints import (
    MAX_SNAPSHOT_FILE_BYTES,
    MAX_STORE_BYTES,
    UndoResult,
    WorkspaceCheckpointStore,
)


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("Symlink creation unavailable")


def _hardlink_or_skip(link: Path, target: Path) -> None:
    try:
        os.link(target, link)
    except OSError:
        pytest.skip("Hard link creation unavailable")


def test_store_validation_and_non_serializable(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="Workspace root"):
        WorkspaceCheckpointStore(missing)

    regular = tmp_path / "file.txt"
    regular.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="Workspace root"):
        WorkspaceCheckpointStore(regular)

    for bad in (0, -1, True, False):
        with pytest.raises(ValueError, match="max_file_bytes"):
            WorkspaceCheckpointStore(tmp_path, max_file_bytes=bad)
        with pytest.raises(ValueError, match="max_store_bytes"):
            WorkspaceCheckpointStore(tmp_path, max_store_bytes=bad)

    store = WorkspaceCheckpointStore(tmp_path)
    assert store.workspace_root == tmp_path.resolve()
    assert store.turn_count == 0
    assert not store.has_changes
    assert store.checkpoints == ()
    assert len(store) == 0
    assert MAX_SNAPSHOT_FILE_BYTES == 512 * 1024
    assert MAX_STORE_BYTES == 8 * 1024 * 1024

    with pytest.raises(TypeError, match="in-memory only"):
        pickle.dumps(store)
    with pytest.raises(TypeError, match="in-memory only"):
        store.__getstate__()
    with pytest.raises(TypeError, match="in-memory only"):
        store.__reduce__()


def test_create_overwrite_edit_and_undo_lifecycle(tmp_path: Path) -> None:
    existing = tmp_path / "existing.txt"
    existing.write_text("line1\nline2\n", encoding="utf-8")
    store = WorkspaceCheckpointStore(tmp_path)

    # Turn 1: create new file and edit existing file.
    store.begin_turn()
    created = tmp_path / "created.txt"
    p_create = store.capture_before_mutation("created.txt", created)
    created.write_text("hello\n", encoding="utf-8")
    store.record_after_mutation(p_create)

    p_edit = store.capture_before_mutation("existing.txt", existing)
    existing.write_text("line1\nchanged\n", encoding="utf-8")
    store.record_after_mutation(p_edit)

    cp1 = store.finish_turn(committed=True)
    assert cp1 is not None
    assert cp1.turn_index == 1
    assert cp1.committed is True
    assert [f.relative_path for f in cp1.files] == ["created.txt", "existing.txt"]
    assert store.turn_count == 1
    assert store.has_changes

    summary = store.build_changes_summary()
    assert summary.turn_count == 1
    assert [f.status for f in summary.files] == ["created", "modified"]
    assert "--- /dev/null" in summary.files[0].diff_text
    assert "+hello" in summary.files[0].diff_text
    assert "--- before" in summary.files[1].diff_text
    assert "-line2" in summary.files[1].diff_text
    assert "+changed" in summary.files[1].diff_text

    # Turn 2: overwrite existing file again.
    store.begin_turn()
    p_over = store.capture_before_mutation("existing.txt", existing)
    existing.write_text("line1\nfinal\n", encoding="utf-8")
    store.record_after_mutation(p_over)
    cp2 = store.finish_turn(committed=True)
    assert cp2 is not None and cp2.turn_index == 2

    # Cross-turn summary aggregates turns and diffs earliest before -> current.
    summary2 = store.build_changes_summary()
    assert summary2.turn_count == 2
    assert summary2.files[1].turns == (1, 2)
    assert "-line2" in summary2.files[1].diff_text
    assert "+final" in summary2.files[1].diff_text

    # Undo Turn 2 -> restores Turn 1 state ("changed").
    undo2 = store.undo_last_turn()
    assert undo2 == UndoResult(
        ok=True,
        turn_index=2,
        committed=True,
        restored=("existing.txt",),
        deleted=(),
        executed_commands=(),
    )
    assert existing.read_text(encoding="utf-8") == "line1\nchanged\n"
    assert created.exists()

    # Undo Turn 1 -> restores original existing.txt and deletes created.txt.
    undo1 = store.undo_last_turn()
    assert undo1 == UndoResult(
        ok=True,
        turn_index=1,
        committed=True,
        restored=("existing.txt",),
        deleted=("created.txt",),
        executed_commands=(),
    )
    assert existing.read_text(encoding="utf-8") == "line1\nline2\n"
    assert not created.exists()
    assert store.turn_count == 0
    assert not store.has_changes

    empty_undo = store.undo_last_turn()
    assert not empty_undo.ok
    assert empty_undo.error == "No file changes to undo."


def test_multi_edit_same_turn_keeps_original_and_avoids_double_count(
    tmp_path: Path,
) -> None:
    target = tmp_path / "a.txt"
    target.write_bytes(b"0123456789abcdef")  # 16 bytes
    other = tmp_path / "b.txt"
    other.write_bytes(b"0123456789")  # 10 bytes

    store = WorkspaceCheckpointStore(tmp_path, max_file_bytes=64, max_store_bytes=20)
    store.begin_turn()

    p1 = store.capture_before_mutation("a.txt", target)
    target.write_bytes(b"first-edit-bytes")
    store.record_after_mutation(p1)

    # Second edit to the same file in the same turn must not double-count memory.
    p2 = store.capture_before_mutation("a.txt", target)
    assert p2.untracked_reason is None
    target.write_bytes(b"second-edit-bytes")
    store.record_after_mutation(p2)

    # Editing a second file that pushes total > 20 bytes marks only that file untracked.
    p3 = store.capture_before_mutation("b.txt", other)
    assert p3.untracked_reason is not None
    other.write_bytes(b"changed-b")
    store.record_after_mutation(p3)

    cp = store.finish_turn(committed=True)
    assert cp is not None
    snap_a, snap_b = cp.files
    assert snap_a.before_bytes == b"0123456789abcdef"
    assert snap_a.untracked_reason is None
    assert snap_b.untracked_reason is not None

    summary = store.build_changes_summary()
    assert summary.files[0].status == "modified"
    assert summary.files[1].status == "untracked"
    assert summary.files[1].diff_text.startswith("Unavailable.")


def test_conflict_detection_blocks_rollback_without_partial_writes(
    tmp_path: Path,
) -> None:
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("orig-a", encoding="utf-8")
    b.write_text("orig-b", encoding="utf-8")

    store = WorkspaceCheckpointStore(tmp_path)
    store.begin_turn()
    pa = store.capture_before_mutation("a.txt", a)
    a.write_text("turn-a", encoding="utf-8")
    store.record_after_mutation(pa)

    pb = store.capture_before_mutation("b.txt", b)
    b.write_text("turn-b", encoding="utf-8")
    store.record_after_mutation(pb)
    store.finish_turn(committed=True)

    # External edit to b.txt after the turn.
    b.write_text("external-b", encoding="utf-8")

    result = store.undo_last_turn()
    assert not result.ok
    assert result.conflicts == ("b.txt",)
    assert result.error is not None
    # Neither file should be modified and checkpoint remains.
    assert a.read_text(encoding="utf-8") == "turn-a"
    assert b.read_text(encoding="utf-8") == "external-b"
    assert store.turn_count == 1


def test_external_deletion_conflict_and_summary_statuses(tmp_path: Path) -> None:
    existing = tmp_path / "old.txt"
    existing.write_text("before\n", encoding="utf-8")
    created = tmp_path / "new.txt"

    store = WorkspaceCheckpointStore(tmp_path)
    store.begin_turn()
    p1 = store.capture_before_mutation("old.txt", existing)
    existing.write_text("after\n", encoding="utf-8")
    store.record_after_mutation(p1)

    p2 = store.capture_before_mutation("new.txt", created)
    created.write_text("fresh\n", encoding="utf-8")
    store.record_after_mutation(p2)
    store.finish_turn(committed=True)

    # Externally delete both files.
    existing.unlink()
    created.unlink()

    summary = store.build_changes_summary()
    by_path = {f.relative_path: f for f in summary.files}
    assert by_path["new.txt"].status == "unchanged"
    assert by_path["new.txt"].diff_text == "No text changes."
    assert by_path["old.txt"].status == "deleted"
    assert "+++ /dev/null" in by_path["old.txt"].diff_text

    undo = store.undo_last_turn()
    assert not undo.ok
    assert undo.conflicts == ("new.txt", "old.txt")


def test_path_filter_normalization_and_validation(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    target = sub / "note.txt"
    target.write_text("one\n", encoding="utf-8")
    other = tmp_path / "other.txt"
    other.write_text("two\n", encoding="utf-8")

    store = WorkspaceCheckpointStore(tmp_path)
    store.begin_turn()
    p1 = store.capture_before_mutation("sub/note.txt", target)
    target.write_text("one-updated\n", encoding="utf-8")
    store.record_after_mutation(p1)
    p2 = store.capture_before_mutation("other.txt", other)
    other.write_text("two-updated\n", encoding="utf-8")
    store.record_after_mutation(p2)
    store.finish_turn(committed=True)

    filtered = store.build_changes_summary(r".\sub\note.txt")
    assert filtered.path_filter == "sub/note.txt"
    assert [f.relative_path for f in filtered.files] == ["sub/note.txt"]

    unmatched = store.build_changes_summary("missing.txt")
    assert unmatched.path_filter == "missing.txt"
    assert unmatched.files == ()

    for invalid in ("", "   ", "a\x00b", "C:note.txt", "../escape", "/abs", "."):
        with pytest.raises(
            ValueError, match="Enter a valid workspace-relative file path."
        ):
            store.build_changes_summary(invalid)


def test_sensitive_file_diff_omitted_but_undo_works(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("SECRET=old\n", encoding="utf-8")

    store = WorkspaceCheckpointStore(tmp_path)
    store.begin_turn()
    p = store.capture_before_mutation(".env", env)
    env.write_text("SECRET=new_leak_check\n", encoding="utf-8")
    store.record_after_mutation(p)
    store.finish_turn(committed=True)

    summary = store.build_changes_summary()
    assert len(summary.files) == 1
    assert summary.files[0].sensitive is True
    assert summary.files[0].status == "modified"
    assert summary.files[0].diff_text == "Diff omitted for sensitive file."
    assert "SECRET" not in summary.files[0].diff_text

    undo = store.undo_last_turn()
    assert undo.ok
    assert env.read_text(encoding="utf-8") == "SECRET=old\n"


def test_size_limits_and_diff_truncation_and_binary(tmp_path: Path) -> None:
    large = tmp_path / "large.txt"
    large.write_bytes(b"a" * 200)

    store = WorkspaceCheckpointStore(tmp_path, max_file_bytes=100)
    store.begin_turn()
    p = store.capture_before_mutation("large.txt", large)
    assert p.untracked_reason is not None
    large.write_bytes(b"b" * 200)
    store.record_after_mutation(p)
    store.finish_turn(committed=True)

    summary = store.build_changes_summary()
    assert summary.files[0].status == "untracked"
    assert summary.files[0].diff_text.startswith("Unavailable.")
    assert not store.undo_last_turn().ok

    # Binary & empty & truncation formatting
    bin_file = tmp_path / "bin.dat"
    bin_file.write_bytes(b"\xff\xfe\x00\x01")
    empty_file = tmp_path / "empty.txt"
    long_file = tmp_path / "long.txt"
    long_file.write_text("a\r\n" + "b\n" * 120, encoding="utf-8")

    store2 = WorkspaceCheckpointStore(tmp_path)
    store2.begin_turn()
    pb = store2.capture_before_mutation("bin.dat", bin_file)
    bin_file.write_bytes(b"\xff\xfe\x00\x02")
    store2.record_after_mutation(pb)

    pe = store2.capture_before_mutation("empty.txt", empty_file)
    empty_file.write_text("", encoding="utf-8")
    store2.record_after_mutation(pe)

    pl = store2.capture_before_mutation("long.txt", long_file)
    long_file.write_text("a\r\n" + "c\n" * 120 + "tail", encoding="utf-8")
    store2.record_after_mutation(pl)
    store2.finish_turn(committed=True)

    s2 = {f.relative_path: f for f in store2.build_changes_summary().files}
    assert s2["bin.dat"].status == "modified"
    assert s2["bin.dat"].diff_text == "Unavailable. Diff requires valid UTF-8 text."
    assert s2["empty.txt"].status == "created"
    assert s2["empty.txt"].diff_text == "Creates an empty file."
    assert r"\r" in s2["long.txt"].diff_text
    assert "... (diff preview truncated)" in s2["long.txt"].diff_text

    # Binary restore still succeeds cleanly.
    undo = store2.undo_last_turn()
    assert undo.ok
    assert bin_file.read_bytes() == b"\xff\xfe\x00\x01"
    assert not empty_file.exists()


def test_symlink_rejected(tmp_path: Path) -> None:
    real = tmp_path / "real.txt"
    real.write_text("hello", encoding="utf-8")
    sym = tmp_path / "sym.txt"
    _symlink_or_skip(sym, real)

    store = WorkspaceCheckpointStore(tmp_path)
    store.begin_turn()
    p_sym = store.capture_before_mutation("sym.txt", tmp_path / "sym.txt")
    assert p_sym.untracked_reason is not None
    store.record_after_mutation(p_sym)
    store.finish_turn(committed=True)
    assert not store.undo_last_turn().ok


def test_hardlink_rejected(tmp_path: Path) -> None:
    real = tmp_path / "real.txt"
    real.write_text("hello", encoding="utf-8")
    hard = tmp_path / "hard.txt"
    _hardlink_or_skip(hard, real)

    store = WorkspaceCheckpointStore(tmp_path)
    store.begin_turn()
    p_hard = store.capture_before_mutation("hard.txt", hard)
    assert p_hard.untracked_reason is not None
    assert "hard link" in p_hard.untracked_reason.lower()
    store.record_after_mutation(p_hard)
    store.finish_turn(committed=True)
    assert not store.undo_last_turn().ok


def test_commands_incomplete_turn_standalone_and_clear(tmp_path: Path) -> None:
    store = WorkspaceCheckpointStore(tmp_path)

    # Turn with command only and no file changes produces no checkpoint.
    store.begin_turn()
    store.record_command(["pytest", "-q"])
    assert store.finish_turn(committed=True) is None
    assert store.turn_count == 0

    # Incomplete turn with file edit + command preserves committed=False and commands.
    note = tmp_path / "note.txt"
    store.begin_turn()
    p = store.capture_before_mutation("note.txt", note)
    note.write_text("draft", encoding="utf-8")
    store.record_after_mutation(p)
    store.record_command(["ruff", "check"])
    cp = store.finish_turn(committed=False)
    assert cp is not None
    assert cp.committed is False
    assert cp.executed_commands == (("ruff", "check"),)

    summary = store.build_changes_summary()
    assert summary.executed_commands == (("ruff", "check"),)

    undo = store.undo_last_turn()
    assert undo.ok
    assert undo.committed is False
    assert undo.deleted == ("note.txt",)
    assert undo.executed_commands == (("ruff", "check"),)

    # Standalone record_after_mutation outside active turn.
    p_standalone = store.capture_before_mutation("note.txt", note)
    note.write_text("standalone", encoding="utf-8")
    store.record_after_mutation(p_standalone)
    assert store.turn_count == 1
    assert store.clear() == 1
    assert store.turn_count == 0
    assert not store.has_changes

    # After clear, next turn index resets to 1.
    store.begin_turn()
    p_next = store.capture_before_mutation("note.txt", note)
    note.write_text("after-clear", encoding="utf-8")
    store.record_after_mutation(p_next)
    cp_next = store.finish_turn(committed=True)
    assert cp_next is not None and cp_next.turn_index == 1
