import stat
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from mini_agent_cli.file_reads import read_checked
from mini_agent_cli.instructions import DEFAULT_CODING_PROMPT, build_coding_prompt


def test_replaced_file_is_rejected_before_read(tmp_path: Path) -> None:
    path = tmp_path / "AGENTS.md"
    path.touch()
    initial = path.lstat()
    new = tmp_path / "other"
    new.write_bytes(b"unexpected")
    new.replace(path)
    with pytest.raises(OSError, match="changed"):
        read_checked(path, initial, 32)


@pytest.mark.parametrize(
    ("mode", "links", "attributes"),
    [(stat.S_IFLNK, 1, 0), (stat.S_IFREG, 2, 0), (stat.S_IFREG, 1, 0x400)],
)
def test_unsafe_guidance_is_never_opened(
    tmp_path: Path, mode: int, links: int, attributes: int
) -> None:
    info = Mock(st_mode=mode, st_nlink=links, st_file_attributes=attributes)
    with patch.object(Path, "lstat", return_value=info), patch("os.open") as opened:
        prompt, warning = build_coding_prompt(tmp_path)
    assert prompt == DEFAULT_CODING_PROMPT
    assert warning == "AGENTS.md must be a regular file without links."
    opened.assert_not_called()


def test_missing_guidance_is_silent(tmp_path: Path) -> None:
    assert build_coding_prompt(tmp_path) == (DEFAULT_CODING_PROMPT, None)


def test_maximum_size_utf8_guidance(tmp_path: Path) -> None:
    guidance = "é" * (16 * 1024)
    (tmp_path / "AGENTS.md").write_bytes(guidance.encode())

    prompt, warning = build_coding_prompt(tmp_path, "Use a different style.")

    assert warning is None
    assert prompt.startswith(DEFAULT_CODING_PROMPT)
    assert guidance in prompt
    assert prompt.endswith("Use a different style.")


def test_oversize_guidance_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_bytes(b"x" * (32 * 1024 + 1))
    assert build_coding_prompt(tmp_path) == (
        DEFAULT_CODING_PROMPT,
        "AGENTS.md exceeds the 32 KiB limit.",
    )


def test_directory_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").mkdir()
    assert build_coding_prompt(tmp_path) == (
        DEFAULT_CODING_PROMPT,
        "AGENTS.md must be a regular file without links.",
    )


def test_link_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "guidance.txt"
    target.write_text("private guidance", encoding="utf-8")
    try:
        (tmp_path / "AGENTS.md").symlink_to(target)
    except (NotImplementedError, OSError):
        pytest.skip("Symbolic links are unavailable")
    assert build_coding_prompt(tmp_path) == (
        DEFAULT_CODING_PROMPT,
        "AGENTS.md must be a regular file without links.",
    )


def test_hard_link_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "guidance.txt"
    target.write_text("private guidance", encoding="utf-8")
    try:
        (tmp_path / "AGENTS.md").hardlink_to(target)
    except (NotImplementedError, OSError):
        pytest.skip("Hard links are unavailable")
    assert build_coding_prompt(tmp_path) == (
        DEFAULT_CODING_PROMPT,
        "AGENTS.md must be a regular file without links.",
    )


def test_unreadable_guidance_has_safe_diagnostic(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").touch()
    with patch("os.open", side_effect=PermissionError("private details")):
        assert build_coding_prompt(tmp_path) == (
            DEFAULT_CODING_PROMPT,
            "Could not read workspace AGENTS.md.",
        )
