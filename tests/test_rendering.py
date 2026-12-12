import pytest

from mini_agent_cli.rendering import sanitize_terminal_text, show_reply


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("中文 😀\r\n    code\n\tend", "中文 😀\n    code\n\tend"),
        ("\x1b[2J\x1b[31m", r"\x1b[2J\x1b[31m"),
        ("\x1b]0;title\x07", r"\x1b]0;title\x07"),
        ("\r\b\x00\x7f\x9b", r"\x0d\x08\x00\x7f\x9b"),
    ],
)
def test_sanitize(text: str, expected: str) -> None:
    assert sanitize_terminal_text(text) == expected


def test_reply_is_literal_text(capsys: pytest.CaptureFixture[str]) -> None:
    show_reply("[bold]Hello[/bold][/bad]\n    code\x1b[2J")
    output = capsys.readouterr().out
    assert "[bold]Hello[/bold][/bad]\n    code\\x1b[2J" in output
    assert "\x1b[2J" not in output
