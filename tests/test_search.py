from pathlib import Path

import pytest

from mini_agent_cli.tools import WorkspaceTools


def test_list_dir_returns_sorted_immediate_workspace_paths(tmp_path: Path) -> None:
    (tmp_path / "src" / "nested").mkdir(parents=True)
    (tmp_path / "src" / "module.py").touch()
    (tmp_path / "README.md").touch()
    tools = WorkspaceTools(tmp_path)

    root = tools.list_dir(".")
    assert root.ok
    assert root.entries == ("README.md", "src/")
    assert not root.truncated
    assert root.error is None

    source = tools.list_dir("src")
    assert source.ok
    assert source.entries == ("src/module.py", "src/nested/")
    assert not source.truncated


def test_glob_matches_whole_segments_and_only_files(tmp_path: Path) -> None:
    (tmp_path / "pkg" / "deep").mkdir(parents=True)
    (tmp_path / "folder_a.py").mkdir()
    for name in ("test_a.py", "test_ab.py", "pkg/test_b.py", "pkg/deep/test_a.py"):
        (tmp_path / name).touch()
    tools = WorkspaceTools(tmp_path)

    recursive = tools.glob("**/test_[ab].py")
    assert recursive.ok
    assert recursive.entries == ("pkg/deep/test_a.py", "pkg/test_b.py", "test_a.py")
    assert not recursive.truncated

    assert tools.glob("test_?.py").entries == ("test_a.py",)
    assert tools.glob("pkg/*.py").entries == ("pkg/test_b.py",)
    assert tools.glob("folder_?.py").entries == ()
    no_match = tools.glob("missing/*.py")
    assert no_match.ok
    assert no_match.entries == ()


@pytest.mark.parametrize(
    "invalid", ["", "   ", "bad\x00name", "pkg/../file", "../outside", "/abs", "C:/abs"]
)
def test_discovery_rejects_invalid_paths(tmp_path: Path, invalid: str) -> None:
    tools = WorkspaceTools(tmp_path)

    for result in (tools.list_dir(invalid), tools.glob(invalid)):
        assert not result.ok
        assert result.error
        assert result.entries == ()
        assert not result.truncated


def test_list_dir_rejects_missing_directories_and_files(tmp_path: Path) -> None:
    (tmp_path / "file.txt").touch()
    tools = WorkspaceTools(tmp_path)

    assert not tools.list_dir("missing").ok
    assert not tools.list_dir("file.txt").ok


def test_discovery_filters_private_files_and_excluded_directories(
    tmp_path: Path,
) -> None:
    excluded = (".git", ".venv", "node_modules", "__pycache__", ".pytest_cache")
    for name in excluded:
        (tmp_path / name).mkdir()
        (tmp_path / name / "hidden.txt").touch()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / ".env").touch()
    (tmp_path / "src" / "visible.txt").touch()
    tools = WorkspaceTools(tmp_path)

    assert tools.list_dir(".").entries == ("src/",)
    assert tools.list_dir("src").entries == ("src/visible.txt",)
    assert tools.glob("**/*").entries == ("src/visible.txt",)


def test_discovery_skips_directory_and_file_symlinks(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "hidden.txt").touch()
    visible = workspace / "visible.txt"
    visible.touch()
    try:
        (workspace / "outside_link").symlink_to(outside, target_is_directory=True)
        (workspace / "inside_link.txt").symlink_to(visible)
    except OSError:
        pytest.skip("Symlink creation is unavailable on this OS")
    tools = WorkspaceTools(workspace)

    assert tools.list_dir(".").entries == ("visible.txt",)
    assert tools.glob("**/*.txt").entries == ("visible.txt",)
    assert not tools.list_dir("outside_link").ok
    escaped = tools.glob("outside_link/*.txt")
    assert escaped.entries == ()


def test_scan_limit_applies_even_if_no_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mini_agent_cli.search._SCAN_LIMIT", 1)
    (tmp_path / "a.txt").touch()
    (tmp_path / "b.txt").touch()
    tools = WorkspaceTools(tmp_path)
    assert tools.list_dir(".").truncated
    assert tools.glob("*.py").truncated
    assert tools.grep("missing").truncated


def test_discovery_returns_first_100_sorted_matches(tmp_path: Path) -> None:
    expected = tuple(f"entry-{number:03}.txt" for number in range(100))
    for name in reversed(expected):
        (tmp_path / name).touch()
    tools = WorkspaceTools(tmp_path)

    for result in (tools.list_dir("."), tools.glob("*.txt")):
        assert result.ok
        assert result.entries == expected
        assert not result.truncated

    (tmp_path / "entry-100.txt").touch()

    for result in (tools.list_dir("."), tools.glob("*.txt")):
        assert result.ok
        assert result.entries == expected
        assert result.truncated
