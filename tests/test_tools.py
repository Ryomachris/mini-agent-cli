import os
import sys
from pathlib import Path

import pytest

from mini_agent_cli.tools import (
    EditResult,
    ExecuteResult,
    ReadResult,
    WorkspaceTools,
    WriteResult,
)


def _create_symlink(
    link_path: Path, target_path: Path, *, dir_target: bool = False
) -> None:
    try:
        os.symlink(target_path, link_path, target_is_directory=dir_target)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this OS")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root


@pytest.fixture
def tools(workspace: Path) -> WorkspaceTools:
    return WorkspaceTools(workspace)


def test_workspace_root_accepts_path_and_str(workspace: Path) -> None:
    from_path = WorkspaceTools(workspace)
    from_str = WorkspaceTools(str(workspace))

    assert from_path.workspace_root == workspace.resolve()
    assert from_str.workspace_root == workspace.resolve()


@pytest.mark.parametrize("bad_root", ["", "   ", "bad\x00path"])
def test_workspace_root_rejects_invalid_strings(bad_root: str) -> None:
    with pytest.raises(ValueError, match="Workspace root"):
        WorkspaceTools(bad_root)


def test_workspace_root_rejects_missing_and_file_paths(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    file_path = tmp_path / "file.txt"
    file_path.write_text("hi", encoding="utf-8")

    with pytest.raises(ValueError, match="Workspace root"):
        WorkspaceTools(missing)
    with pytest.raises(ValueError, match="Workspace root"):
        WorkspaceTools(file_path)


def test_write_read_edit_read_roundtrip(tools: WorkspaceTools, workspace: Path) -> None:
    write_res = tools.write("notes.txt", "hello\nworld\n")
    assert write_res == WriteResult(ok=True, path="notes.txt", bytes_written=12)

    first_read = tools.read("notes.txt")
    assert first_read == ReadResult(ok=True, path="notes.txt", content="hello\nworld\n")

    edit_res = tools.edit("notes.txt", "world", "agent")
    assert edit_res == EditResult(ok=True, path="notes.txt", replacements=1)

    second_read = tools.read("notes.txt")
    assert second_read == ReadResult(
        ok=True, path="notes.txt", content="hello\nagent\n"
    )
    assert (workspace / "notes.txt").read_bytes() == b"hello\nagent\n"


def test_read_utf8_empty_and_preserved_line_endings(
    tools: WorkspaceTools, workspace: Path
) -> None:
    (workspace / "empty.txt").write_bytes(b"")
    (workspace / "unicode.txt").write_text(
        "café — 你好\n", encoding="utf-8", newline=""
    )
    (workspace / "crlf.txt").write_bytes(b"line1\r\nline2\r\n")
    (workspace / "lf.txt").write_bytes(b"line1\nline2\n")

    assert tools.read("empty.txt") == ReadResult(ok=True, path="empty.txt", content="")
    assert tools.read("unicode.txt") == ReadResult(
        ok=True, path="unicode.txt", content="café — 你好\n"
    )
    assert tools.read("crlf.txt") == ReadResult(
        ok=True, path="crlf.txt", content="line1\r\nline2\r\n"
    )
    assert tools.read("lf.txt") == ReadResult(
        ok=True, path="lf.txt", content="line1\nline2\n"
    )


def test_read_errors_for_missing_directory_and_non_utf8(
    tools: WorkspaceTools, workspace: Path
) -> None:
    (workspace / "sub").mkdir()
    (workspace / "binary.bin").write_bytes(b"\xff\xfe\x00\x80")

    missing = tools.read("missing.txt")
    assert not missing.ok
    assert missing.content is None
    assert missing.error is not None

    root_dir = tools.read(".")
    assert not root_dir.ok
    assert root_dir.error is not None

    sub_dir = tools.read("sub")
    assert not sub_dir.ok
    assert sub_dir.error is not None

    binary = tools.read("binary.bin")
    assert not binary.ok
    assert binary.error is not None and "UTF-8" in binary.error


def test_write_creates_in_existing_subdir_and_preserves_line_endings(
    tools: WorkspaceTools, workspace: Path
) -> None:
    (workspace / "sub").mkdir()
    res = tools.write("sub/data.txt", "a\r\nb\n")

    assert res.ok
    assert (workspace / "sub" / "data.txt").read_bytes() == b"a\r\nb\n"


def test_write_overwrite_behavior_and_missing_parent(
    tools: WorkspaceTools, workspace: Path
) -> None:
    assert tools.write("item.txt", "original").ok

    rejected = tools.write("item.txt", "updated")
    assert not rejected.ok
    assert rejected.error is not None
    assert (workspace / "item.txt").read_text(encoding="utf-8") == "original"

    allowed = tools.write("item.txt", "updated", overwrite=True)
    assert allowed == WriteResult(ok=True, path="item.txt", bytes_written=7)
    assert (workspace / "item.txt").read_text(encoding="utf-8") == "updated"

    missing_parent = tools.write("missing_dir/file.txt", "data")
    assert not missing_parent.ok
    assert missing_parent.error is not None
    assert not (workspace / "missing_dir").exists()


def test_write_rejects_directory_target_even_with_overwrite(
    tools: WorkspaceTools, workspace: Path
) -> None:
    (workspace / "sub").mkdir()

    for target in (".", "sub"):
        res = tools.write(target, "data", overwrite=True)
        assert not res.ok
        assert res.error is not None


def test_encoding_failure_preserves_files(
    tools: WorkspaceTools, workspace: Path
) -> None:
    existing = workspace / "a.txt"
    existing.write_bytes(b"original\r\n")
    invalid = "\ud800"
    assert not tools.write("new.txt", invalid).ok
    assert not (workspace / "new.txt").exists()
    assert not tools.write("a.txt", invalid, overwrite=True).ok
    assert existing.read_bytes() == b"original\r\n"
    assert not tools.edit("a.txt", "original", invalid).ok
    assert existing.read_bytes() == b"original\r\n"


def test_metadata_permission_errors(
    tools: WorkspaceTools, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = workspace / "a.txt"
    target.write_bytes(b"original")

    def denied(self: Path) -> bool:
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", denied)
        assert not tools.read("a.txt").ok
        assert not tools.edit("a.txt", "original", "changed").ok
        patch.setattr(Path, "is_symlink", denied)
        assert not tools.write("new.txt", "data").ok
        patch.setattr(Path, "is_dir", denied)
        assert not tools.write("a.txt", "changed", overwrite=True).ok
    assert target.read_bytes() == b"original"
    assert not (workspace / "new.txt").exists()


def test_reject_parent_components(tools: WorkspaceTools, workspace: Path) -> None:
    target = workspace / "file"
    target.write_bytes(b"original")
    assert not tools.write("missing/../new.txt", "data").ok
    assert not (workspace / "new.txt").exists()
    assert not tools.read("file/../file").ok
    assert not tools.edit("file/../file", "original", "changed").ok
    assert target.read_bytes() == b"original"


def test_edit_deletion_and_line_ending_preservation(
    tools: WorkspaceTools, workspace: Path
) -> None:
    (workspace / "crlf.txt").write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")

    res = tools.edit("crlf.txt", "beta\r\n", "")
    assert res == EditResult(ok=True, path="crlf.txt", replacements=1)
    assert (workspace / "crlf.txt").read_bytes() == b"alpha\r\ngamma\r\n"


@pytest.mark.parametrize(
    ("initial_bytes", "old_text", "new_text"),
    [
        (b"hello world", "", "x"),
        (b"hello world", "missing", "x"),
        (b"dup dup", "dup", "x"),
        (b"aaa", "aa", "b"),
        (b"\xff\xfe", "a", "b"),
    ],
)
def test_edit_validation_failures_preserve_original_file(
    tools: WorkspaceTools,
    workspace: Path,
    initial_bytes: bytes,
    old_text: str,
    new_text: str,
) -> None:
    target = workspace / "target.txt"
    target.write_bytes(initial_bytes)

    res = tools.edit("target.txt", old_text, new_text)
    assert not res.ok
    assert res.replacements == 0
    assert res.error is not None
    assert target.read_bytes() == initial_bytes


def test_edit_rejects_missing_and_directory(
    tools: WorkspaceTools, workspace: Path
) -> None:
    (workspace / "sub").mkdir()

    missing = tools.edit("missing.txt", "a", "b")
    assert not missing.ok
    assert missing.error is not None

    directory = tools.edit("sub", "a", "b")
    assert not directory.ok
    assert directory.error is not None


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "bad\x00file.txt",
        "../outside.txt",
        "sub/../../outside.txt",
    ],
)
def test_path_traversal_and_invalid_paths_rejected(
    tools: WorkspaceTools, workspace: Path, tmp_path: Path, bad_path: str
) -> None:
    (workspace / "sub").mkdir(exist_ok=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    assert not tools.read(bad_path).ok
    assert not tools.write(bad_path, "x").ok
    assert not tools.edit(bad_path, "a", "b").ok
    assert outside.read_text(encoding="utf-8") == "secret"


def test_absolute_external_and_sibling_prefix_paths_rejected(
    tools: WorkspaceTools, tmp_path: Path
) -> None:
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("outside", encoding="utf-8")

    sibling_dir = tmp_path / "ws2"
    sibling_dir.mkdir()
    sibling_file = sibling_dir / "file.txt"
    sibling_file.write_text("sibling", encoding="utf-8")

    for path in (outside_file, sibling_file, "../ws2/file.txt"):
        assert not tools.read(path).ok
        assert not tools.write(path, "new", overwrite=True).ok
        assert not tools.edit(path, "o", "n").ok

    assert outside_file.read_text(encoding="utf-8") == "outside"
    assert sibling_file.read_text(encoding="utf-8") == "sibling"


def test_symlink_escapes_rejected_and_internal_symlink_allowed(
    tools: WorkspaceTools, workspace: Path, tmp_path: Path
) -> None:
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")

    inside_file = workspace / "real.txt"
    inside_file.write_text("inside", encoding="utf-8")

    escape_file_link = workspace / "escape_file.txt"
    _create_symlink(escape_file_link, outside_file)

    escape_dir_link = workspace / "escape_dir"
    _create_symlink(escape_dir_link, outside_dir, dir_target=True)

    dangling_escape = workspace / "dangling_escape.txt"
    _create_symlink(dangling_escape, outside_dir / "missing.txt")

    internal_link = workspace / "internal_link.txt"
    _create_symlink(internal_link, inside_file)

    for bad in ("escape_file.txt", "escape_dir/secret.txt", "dangling_escape.txt"):
        assert not tools.read(bad).ok
        assert not tools.write(bad, "x", overwrite=True).ok
        assert not tools.edit(bad, "secret", "x").ok

    assert outside_file.read_text(encoding="utf-8") == "secret"
    assert not (outside_dir / "missing.txt").exists()

    assert tools.read("internal_link.txt") == ReadResult(
        ok=True, path="internal_link.txt", content="inside"
    )
    assert tools.write("internal_link.txt", "x", overwrite=False).ok is False
    assert tools.edit("internal_link.txt", "inside", "updated").ok
    assert inside_file.read_text(encoding="utf-8") == "updated"


def test_execute_captures_stdout_stderr_and_cwd(
    tools: WorkspaceTools, workspace: Path
) -> None:
    res = tools.execute(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, sys; "
                "print('out:' + str(pathlib.Path.cwd())); "
                "print('err:warn', file=sys.stderr)"
            ),
        ]
    )

    assert res.ok
    assert res.exit_code == 0
    assert res.timed_out is False
    assert res.error is None
    assert f"out:{workspace.resolve()}" in res.stdout
    assert "err:warn" in res.stderr


def test_execute_nonzero_exit_code(tools: WorkspaceTools) -> None:
    res = tools.execute(
        [
            sys.executable,
            "-c",
            "import sys; print('before'); print('bad', file=sys.stderr); sys.exit(2)",
        ]
    )

    assert res == ExecuteResult(
        ok=True,
        argv=res.argv,
        stdout=res.stdout,
        stderr=res.stderr,
        exit_code=2,
        timed_out=False,
        error=None,
    )
    assert "before" in res.stdout
    assert "bad" in res.stderr


def test_execute_timeout(tools: WorkspaceTools) -> None:
    res = tools.execute(
        [sys.executable, "-c", "import time; time.sleep(2.0)"],
        timeout=0.05,
    )

    assert not res.ok
    assert res.timed_out is True
    assert res.exit_code is None
    assert res.error is not None and "timed out" in res.error


def test_execute_missing_executable(tools: WorkspaceTools) -> None:
    res = tools.execute(["nonexistent-mini-agent-command-xyz"])

    assert not res.ok
    assert res.timed_out is False
    assert res.exit_code is None
    assert res.error is not None and "not found" in res.error


def test_execute_shell_false_passes_metacharacters_literally(
    tools: WorkspaceTools, workspace: Path
) -> None:
    res = tools.execute(
        [
            sys.executable,
            "-c",
            "import json, sys; print(json.dumps(sys.argv[1:]))",
            "hello && echo pwned",
            "a;b",
            ">out.txt",
        ]
    )

    assert res.ok
    assert res.exit_code == 0
    assert '["hello && echo pwned", "a;b", ">out.txt"]' in res.stdout
    assert not (workspace / "out.txt").exists()


@pytest.mark.parametrize("bad_argv", [[], "echo hi", ["   "], ["cmd", "bad\x00arg"]])
def test_execute_rejects_invalid_argv(
    tools: WorkspaceTools, bad_argv: list[str] | str
) -> None:
    res = tools.execute(bad_argv)
    assert not res.ok
    assert res.error is not None


@pytest.mark.parametrize(
    "bad_timeout", [0, -1, True, float("nan"), float("inf"), float("-inf")]
)
def test_execute_rejects_invalid_timeout(
    tools: WorkspaceTools, bad_timeout: float
) -> None:
    res = tools.execute([sys.executable, "-c", "pass"], timeout=bad_timeout)
    assert not res.ok
    assert res.error is not None
