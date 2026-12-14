from pathlib import Path

import pytest

from mini_agent_cli import search
from mini_agent_cli.search import GrepMatch
from mini_agent_cli.tools import WorkspaceTools


def test_grep_reports_literal_matches_in_file_and_line_order(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "b.py").write_text(
        "skip\nliteral.a\nliteralXa\nLiteral.a\nliteral.a literal.a\n",
        encoding="utf-8",
    )
    (tmp_path / "a.py").write_text("before literal.a after\n", encoding="utf-8")
    (tmp_path / "c.txt").write_text("literal.a\n", encoding="utf-8")

    result = WorkspaceTools(tmp_path).grep("literal.a", "**/*.py")

    assert result.ok
    assert result.matches == (
        GrepMatch("a.py", 1, "before literal.a after"),
        GrepMatch("pkg/b.py", 2, "literal.a"),
        GrepMatch("pkg/b.py", 5, "literal.a literal.a"),
    )
    assert not result.truncated


def test_grep_skips_sensitive_binary_and_oversized_files(tmp_path: Path) -> None:
    (tmp_path / ".env").write_bytes(b"needle")
    (tmp_path / "binary.txt").write_bytes(b"needle\x00")
    (tmp_path / "invalid.txt").write_bytes(b"needle\xff")
    (tmp_path / "large.txt").write_bytes(b"needle" + b"x" * (256 * 1024))
    (tmp_path / "visible.txt").write_bytes(b"needle")

    result = WorkspaceTools(tmp_path).grep("needle")

    assert result.ok
    assert result.matches == (GrepMatch("visible.txt", 1, "needle"),)
    assert not result.truncated


def test_grep_reports_match_after_first_100_candidate_files(tmp_path: Path) -> None:
    for index in range(101):
        (tmp_path / f"a-{index:03}.txt").touch()
    (tmp_path / "z.txt").write_bytes(b"x" * 400 + b"needle")

    result = WorkspaceTools(tmp_path).grep("needle")

    assert result.ok
    assert result.matches == (GrepMatch("z.txt", 1, "x" * 294 + "needle"),)


def test_grep_allows_exact_byte_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search, "_TOTAL_BYTE_LIMIT", 6)
    (tmp_path / "a.txt").write_bytes(b"needle")
    result = WorkspaceTools(tmp_path).grep("needle")
    assert result.matches == (GrepMatch("a.txt", 1, "needle"),)
    assert not result.truncated


def test_grep_reports_match_limit(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"needle\n" * 101)

    result = WorkspaceTools(tmp_path).grep("needle")

    assert result.ok
    assert len(result.matches) == 100
    assert result.truncated


def test_grep_reports_when_byte_budget_prevents_reading_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search, "_TOTAL_BYTE_LIMIT", 10)
    (tmp_path / "a.txt").write_bytes(b"needle")
    (tmp_path / "b.txt").write_bytes(b"needle")

    result = WorkspaceTools(tmp_path).grep("needle")

    assert result.ok
    assert result.matches == (GrepMatch("a.txt", 1, "needle"),)
    assert result.truncated


@pytest.mark.parametrize("query", ["", "  ", "needle\n", "one\rtwo", "bad\x00name"])
def test_grep_rejects_invalid_query(tmp_path: Path, query: str) -> None:
    result = WorkspaceTools(tmp_path).grep(query)

    assert not result.ok
    assert result.error
