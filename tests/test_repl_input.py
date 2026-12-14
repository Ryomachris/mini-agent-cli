import json
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from mini_agent_cli import repl_input
from mini_agent_cli.repl_input import (
    CONTINUATION_PROMPT,
    HISTORY_FILENAME,
    PRIMARY_PROMPT,
    InputHistory,
    InputHistoryError,
    PromptReadResult,
    PromptStatus,
    ReadlineBridge,
    default_read_line,
    read_prompt,
)


def _scripted_reader(
    events: list[str | BaseException],
) -> tuple[list[str], repl_input.LineReader]:
    prompts: list[str] = []
    remaining: Iterator[str | BaseException] = iter(events)

    def _read(prompt: str) -> str:
        prompts.append(prompt)
        try:
            event = next(remaining)
        except StopIteration as exc:
            raise AssertionError("Unexpected extra prompt read") from exc
        if isinstance(event, BaseException):
            raise event
        return event

    return prompts, _read


def test_read_prompt_single_line_preserves_whitespace_and_strips_single_cr() -> None:
    prompts, reader = _scripted_reader(["  first line  \r"])
    result = read_prompt(reader)
    assert prompts == [PRIMARY_PROMPT]
    assert result == PromptReadResult(
        status=PromptStatus.SUBMITTED,
        text="  first line  ",
        allow_slash_command=True,
    )

    _, reader_double_cr = _scripted_reader(["keep-one\r\r"])
    result_double_cr = read_prompt(reader_double_cr)
    assert result_double_cr == PromptReadResult(
        status=PromptStatus.SUBMITTED,
        text="keep-one\r",
        allow_slash_command=True,
    )


def test_read_prompt_backslash_continuation_and_escape() -> None:
    prompts, reader = _scripted_reader(["  line one\\", "  line two\\", "line three"])
    result = read_prompt(reader)
    assert prompts == [PRIMARY_PROMPT, CONTINUATION_PROMPT, CONTINUATION_PROMPT]
    assert result == PromptReadResult(
        status=PromptStatus.SUBMITTED,
        text="  line one\n  line two\nline three",
        allow_slash_command=False,
    )

    prompts_escaped, reader_escaped = _scripted_reader([r"C:\Users\demo\\"])
    escaped = read_prompt(reader_escaped)
    assert prompts_escaped == [PRIMARY_PROMPT]
    assert escaped == PromptReadResult(
        status=PromptStatus.SUBMITTED,
        text="C:\\Users\\demo\\",
        allow_slash_command=True,
    )

    prompts_cont_escaped, reader_cont_escaped = _scripted_reader(
        ["path:\\", r"C:\Users\demo\\"]
    )
    cont_escaped = read_prompt(reader_cont_escaped)
    assert prompts_cont_escaped == [PRIMARY_PROMPT, CONTINUATION_PROMPT]
    assert cont_escaped == PromptReadResult(
        status=PromptStatus.SUBMITTED,
        text="path:\nC:\\Users\\demo\\",
        allow_slash_command=False,
    )


def test_read_prompt_triple_quote_block_preserves_content_verbatim() -> None:
    prompts, reader = _scripted_reader(
        [
            '  """  ',
            "/etc/hosts",
            "",
            "    def greet():",
            r"        return 'C:\dir\'",
            '    quote = """inline"""',
            '"""',
        ]
    )
    result = read_prompt(reader)
    assert prompts == [PRIMARY_PROMPT, *([CONTINUATION_PROMPT] * 6)]
    assert result == PromptReadResult(
        status=PromptStatus.SUBMITTED,
        text=(
            "/etc/hosts\n"
            "\n"
            "    def greet():\n"
            "        return 'C:\\dir\\'\n"
            '    quote = """inline"""'
        ),
        allow_slash_command=False,
    )


def test_read_prompt_empty_triple_quote_block() -> None:
    prompts, reader = _scripted_reader(['"""', '"""'])
    result = read_prompt(reader)
    assert prompts == [PRIMARY_PROMPT, CONTINUATION_PROMPT]
    assert result == PromptReadResult(
        status=PromptStatus.SUBMITTED,
        text="",
        allow_slash_command=False,
    )


@pytest.mark.parametrize("exc", [EOFError(), KeyboardInterrupt()])
def test_read_prompt_primary_eof_or_interrupt_returns_eof(exc: BaseException) -> None:
    prompts, reader = _scripted_reader([exc])
    result = read_prompt(reader)
    assert prompts == [PRIMARY_PROMPT]
    assert result == PromptReadResult(status=PromptStatus.EOF)


@pytest.mark.parametrize(
    ("events", "expected_status"),
    [
        (["first\\", KeyboardInterrupt()], PromptStatus.CANCELLED),
        (['"""', "draft", KeyboardInterrupt()], PromptStatus.CANCELLED),
        (["first\\", EOFError()], PromptStatus.EOF),
        (['"""', "draft", EOFError()], PromptStatus.EOF),
    ],
)
def test_read_prompt_multiline_interrupt_and_eof(
    events: list[str | BaseException], expected_status: PromptStatus
) -> None:
    _, reader = _scripted_reader(events)
    result = read_prompt(reader)
    assert result == PromptReadResult(status=expected_status)


def test_read_prompt_enforces_max_bytes_incrementally() -> None:
    # Single line: multibyte UTF-8 ("中" = 3 bytes)
    _, ok_reader = _scripted_reader(["中a"])
    assert read_prompt(ok_reader, max_bytes=4).status is PromptStatus.SUBMITTED

    _, over_single = _scripted_reader(["中中"])
    single_res = read_prompt(over_single, max_bytes=5)
    assert single_res.status is PromptStatus.TOO_LARGE
    assert single_res.error == "Input exceeds the 5-byte limit."

    # Continuation aborts immediately without consuming trailing lines.
    prompts_cont, cont_reader = _scripted_reader(["ab\\", "cde\\", "never-read"])
    cont_res = read_prompt(cont_reader, max_bytes=5)
    assert cont_res.status is PromptStatus.TOO_LARGE
    assert cont_res.error == "Input exceeds the 5-byte limit."
    assert prompts_cont == [PRIMARY_PROMPT, CONTINUATION_PROMPT]

    # Triple-quote block aborts immediately without consuming further lines.
    prompts_block, block_reader = _scripted_reader(['"""', "ab", "cde", '"""'])
    block_res = read_prompt(block_reader, max_bytes=5)
    assert block_res.status is PromptStatus.TOO_LARGE
    assert block_res.error == "Input exceeds the 5-byte limit."
    assert prompts_block == [PRIMARY_PROMPT, CONTINUATION_PROMPT, CONTINUATION_PROMPT]

    with pytest.raises(ValueError, match="max_bytes"):
        read_prompt(max_bytes=0)


def test_default_read_line_uses_dynamic_builtins_input() -> None:
    with patch("builtins.input", side_effect=["hello\\", "world"]) as mock_input:
        result = read_prompt()
    assert result == PromptReadResult(
        status=PromptStatus.SUBMITTED,
        text="hello\nworld",
        allow_slash_command=False,
    )
    assert mock_input.call_count == 2
    assert mock_input.call_args_list[0].args == (PRIMARY_PROMPT,)
    assert mock_input.call_args_list[1].args == (CONTINUATION_PROMPT,)

    with patch("builtins.input", return_value="direct") as single_input:
        assert default_read_line("P> ") == "direct"
    single_input.assert_called_once_with("P> ")


def test_input_history_persists_multiline_and_unicode_across_reloads(
    tmp_path: Path,
) -> None:
    history_path = tmp_path / "state" / HISTORY_FILENAME
    history = InputHistory.load(path=history_path, persist=True)
    assert history.persisted is True
    assert history.load_warning is None
    assert len(history) == 0

    multiline = "line 1\n  line 2\n/abs/path\nwith \u2028 sep & 中文"
    assert history.record("first prompt") is True
    assert history.record(multiline) is True
    assert history_path.exists()

    reloaded = InputHistory.load(path=history_path, persist=True)
    assert reloaded.load_warning is None
    assert reloaded.persisted is True
    assert reloaded.entries == ("first prompt", multiline)
    assert len(reloaded) == 2


def test_input_history_default_path_uses_data_dir_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "custom-state"
    monkeypatch.setenv("MINI_AGENT_DATA_DIR", str(data_dir))
    history = InputHistory.load()
    assert history.load_warning is None
    assert history.persisted is True
    assert history.record("saved entry") is True
    assert (data_dir / HISTORY_FILENAME).exists()


def test_input_history_no_save_never_creates_or_modifies_files(tmp_path: Path) -> None:
    missing_path = tmp_path / "never-created" / HISTORY_FILENAME
    mem_only = InputHistory.load(path=missing_path, persist=False)
    assert mem_only.persisted is False
    assert mem_only.load_warning is None
    assert mem_only.record("ephemeral") is True
    assert mem_only.entries == ("ephemeral",)
    assert not missing_path.parent.exists()
    assert not missing_path.exists()

    existing_path = tmp_path / "existing.jsonl"
    writer = InputHistory.load(path=existing_path, persist=True)
    assert writer.record("prior") is True
    before = existing_path.read_bytes()

    ro = InputHistory.load(path=existing_path, persist=False)
    assert ro.persisted is False
    assert isinstance(ro.entries, tuple)
    assert list(ro.entries) == ["prior"]
    assert ro.record("session-only") is True
    assert list(ro.entries) == ["prior", "session-only"]
    assert existing_path.read_bytes() == before


def test_input_history_filtering_dedup_trimming_and_recent(tmp_path: Path) -> None:
    history_path = tmp_path / HISTORY_FILENAME
    history = InputHistory.load(
        path=history_path, persist=True, max_entries=3, max_bytes=120
    )

    assert history.record("") is False
    assert history.record("   \t\n  ") is False
    assert history.record("/exit") is False
    assert history.record("  /exit  ") is False
    assert not history_path.exists()

    assert history.record("alpha") is True
    assert history.record("alpha") is False  # adjacent duplicate skipped
    assert history.record("beta") is True
    assert history.record("alpha") is True  # non-adjacent duplicate kept
    assert history.entries == ("alpha", "beta", "alpha")

    # Single entry exceeding max_bytes is skipped without losing existing history.
    assert history.record("x" * 200) is False
    assert history.entries == ("alpha", "beta", "alpha")

    # Exceeding max_entries trims oldest entries.
    assert history.record("gamma") is True
    assert history.entries == ("beta", "alpha", "gamma")

    assert history.recent(0) == []
    assert history.recent(-1) == []
    assert history.recent(2) == [(2, "alpha"), (3, "gamma")]
    assert history.recent(10) == [(1, "beta"), (2, "alpha"), (3, "gamma")]

    # Tight max_bytes trims oldest entries to keep serialized JSONL within budget.
    line_size = len(json.dumps({"text": "1234567890"}, separators=(",", ":"))) + 1
    tight_path = tmp_path / "tight.jsonl"
    tight = InputHistory.load(
        path=tight_path, persist=True, max_entries=10, max_bytes=line_size * 2
    )
    assert tight.record("1234567890") is True
    assert tight.record("abcdefghij") is True
    assert tight.record("klmnopqrst") is True
    assert tight.entries == ("abcdefghij", "klmnopqrst")
    assert len(tight_path.read_bytes()) <= line_size * 2

    # Reloading with smaller max_entries trims loaded entries cleanly.
    trimmed_reload = InputHistory.load(path=history_path, persist=False, max_entries=2)
    assert trimmed_reload.load_warning is None
    assert trimmed_reload.entries == ("alpha", "gamma")


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"\xff\xfe",
        b"{not-json\n",
        b'["array"]\n',
        b'{"text":"ok","extra":1}\n',
        b"{}\n",
        b'{"text":123}\n',
        b'{"text":NaN}\n',
        b'{"text":Infinity}\n',
    ],
)
def test_input_history_corrupt_files_degrade_safely(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    bad_path = tmp_path / HISTORY_FILENAME
    bad_path.write_bytes(raw_bytes)
    loaded = InputHistory.load(path=bad_path, persist=True)
    assert loaded.entries == ()
    assert loaded.persisted is False
    assert loaded.load_warning is not None
    # Degraded instance stays in-memory and never overwrites the corrupt file.
    assert loaded.record("safe-in-memory") is True
    assert bad_path.read_bytes() == raw_bytes


def test_input_history_oversize_and_invalid_state_dir_degrade_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big_path = tmp_path / HISTORY_FILENAME
    big_path.write_text('{"text":"' + ("a" * 200) + '"}\n', encoding="utf-8")
    loaded = InputHistory.load(path=big_path, persist=True, max_bytes=64)
    assert loaded.entries == ()
    assert loaded.persisted is False
    assert loaded.load_warning is not None

    monkeypatch.setenv("MINI_AGENT_DATA_DIR", "bad\x1bpath")
    bad_env = InputHistory.load()
    assert bad_env.entries == ()
    assert bad_env.persisted is False
    assert bad_env.load_warning is not None

    dir_as_file = tmp_path / "as-dir"
    dir_as_file.mkdir()
    loaded_dir = InputHistory.load(path=dir_as_file, persist=True)
    assert loaded_dir.entries == ()
    assert loaded_dir.persisted is False
    assert loaded_dir.load_warning is not None


def test_input_history_atomic_save_cleans_temp_on_replace_failure(
    tmp_path: Path,
) -> None:
    history_path = tmp_path / HISTORY_FILENAME
    history = InputHistory.load(path=history_path, persist=True)
    assert history.record("first") is True
    before = history_path.read_bytes()

    with (
        patch("mini_agent_cli.repl_input.os.replace", side_effect=OSError("disk full")),
        pytest.raises(InputHistoryError, match="Could not write"),
    ):
        history.record("second")

    assert history_path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    ("mode", "links", "attributes"),
    [
        (stat.S_IFLNK, 1, 0),
        (stat.S_IFREG, 2, 0),
        (stat.S_IFREG, 1, 0x400),
    ],
)
def test_input_history_rejects_unsafe_file_stat_without_opening(
    tmp_path: Path, mode: int, links: int, attributes: int
) -> None:
    history_path = tmp_path / HISTORY_FILENAME
    history = InputHistory.load(path=history_path, persist=True)
    assert history.record("initial") is True

    real_lstat = Path.lstat
    fake_file_stat = Mock(
        st_mode=mode, st_nlink=links, st_file_attributes=attributes, st_size=10
    )

    def _patched_lstat(path: Path) -> object:
        if path == history_path.resolve() or path == history_path:
            return fake_file_stat
        return real_lstat(path)

    with (
        patch.object(Path, "lstat", _patched_lstat),
        patch("os.open") as opened,
    ):
        degraded = InputHistory.load(path=history_path, persist=True)
        assert degraded.entries == ()
        assert degraded.persisted is False
        assert degraded.load_warning is not None
        assert "without links" in degraded.load_warning

        with pytest.raises(InputHistoryError, match="without links"):
            history.record("second")
    opened.assert_not_called()


def test_input_history_rejects_non_regular_files_on_load_and_save(
    tmp_path: Path,
) -> None:
    history_path = tmp_path / HISTORY_FILENAME
    history = InputHistory.load(path=history_path, persist=True)
    assert history.record("initial") is True

    with patch("mini_agent_cli.repl_input.is_regular_file", return_value=False):
        degraded = InputHistory.load(path=history_path, persist=True)
        assert degraded.entries == ()
        assert degraded.persisted is False
        assert degraded.load_warning is not None
        assert "without links" in degraded.load_warning

        with pytest.raises(InputHistoryError, match="without links"):
            history.record("second")


def test_input_history_rejects_hardlink_on_load_and_save(tmp_path: Path) -> None:
    history_path = tmp_path / HISTORY_FILENAME
    history = InputHistory.load(path=history_path, persist=True)
    assert history.record("first") is True

    alias = tmp_path / "alias.jsonl"
    try:
        os.link(history_path, alias)
    except OSError:
        pytest.skip("Hard links are unavailable")
    try:
        degraded = InputHistory.load(path=history_path, persist=True)
        assert degraded.entries == ()
        assert degraded.persisted is False
        assert degraded.load_warning is not None

        with pytest.raises(InputHistoryError, match="without links"):
            history.record("second")
    finally:
        alias.unlink()


def test_input_history_rejects_symlink_on_load_and_save(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text('{"text":"secret"}\n', encoding="utf-8")
    link_path = tmp_path / HISTORY_FILENAME

    # Load before link exists so save-time symlink check can also be exercised.
    writer = InputHistory.load(path=link_path, persist=True)
    try:
        link_path.symlink_to(outside)
    except OSError:
        pytest.skip("Symbolic links are unavailable")

    degraded = InputHistory.load(path=link_path, persist=True)
    assert degraded.entries == ()
    assert degraded.persisted is False
    assert degraded.load_warning is not None

    with pytest.raises(InputHistoryError, match="without links"):
        writer.record("overwrite-attempt")
    assert outside.read_text(encoding="utf-8") == '{"text":"secret"}\n'

    # Symlinked parent directory is also rejected on both load and save.
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir()
    link_dir = tmp_path / "link-dir"
    writer_in_link_dir = InputHistory.load(
        path=link_dir / HISTORY_FILENAME, persist=True
    )
    link_dir.symlink_to(real_dir, target_is_directory=True)
    degraded_dir = InputHistory.load(path=link_dir / HISTORY_FILENAME, persist=True)
    assert degraded_dir.entries == ()
    assert degraded_dir.persisted is False
    assert degraded_dir.load_warning is not None

    with pytest.raises(InputHistoryError, match="without links"):
        writer_in_link_dir.record("escape-attempt")
    assert not (real_dir / HISTORY_FILENAME).exists()


@pytest.mark.skipif(
    os.name == "nt", reason="POSIX mode bits are not enforced on Windows"
)
def test_input_history_posix_restrictive_permissions(tmp_path: Path) -> None:
    state_dir = tmp_path / "private-state"
    history_path = state_dir / HISTORY_FILENAME
    history = InputHistory.load(path=history_path, persist=True)
    assert history.record("private prompt") is True
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(history_path.stat().st_mode) == 0o600


def test_readline_bridge_inactive_on_non_tty_never_imports_readline() -> None:
    importer = Mock(side_effect=AssertionError("readline must not be imported"))
    with ReadlineBridge(
        is_tty=lambda: False,
        import_readline=importer,
    ) as bridge:
        assert bridge.active is False
        bridge.record("hello")
    importer.assert_not_called()


def test_readline_bridge_syncs_single_line_history_and_never_touches_disk(
    tmp_path: Path,
) -> None:
    history = InputHistory.load(path=tmp_path / HISTORY_FILENAME, persist=False)
    history.record("first single")
    history.record("multi\nline")
    history.record("with\rcr")
    history.record("has\x00nul")
    history.record("second single")

    fake_readline = SimpleNamespace(
        set_auto_history=Mock(),
        clear_history=Mock(),
        add_history=Mock(),
        read_history_file=Mock(),
        write_history_file=Mock(),
    )
    importer = Mock(return_value=fake_readline)

    with ReadlineBridge(
        history,
        is_tty=lambda: True,
        import_readline=importer,
    ) as bridge:
        assert bridge.active is True
        bridge.record("live single")
        bridge.record("live\nmulti")
        bridge.record("live\rcr")
        bridge.record("live\x00nul")
        bridge.record("   ")

    assert bridge.active is False
    importer.assert_called_once_with()
    fake_readline.set_auto_history.assert_called_once_with(False)
    fake_readline.clear_history.assert_called_once_with()
    assert [call.args for call in fake_readline.add_history.call_args_list] == [
        ("first single",),
        ("second single",),
        ("live single",),
    ]
    fake_readline.read_history_file.assert_not_called()
    fake_readline.write_history_file.assert_not_called()


def test_readline_bridge_skips_unencodable_and_failing_add_history_entries(
    tmp_path: Path,
) -> None:
    history = InputHistory.load(path=tmp_path / HISTORY_FILENAME, persist=False)
    history.record("bad-locale")
    history.record("bad-value")
    history.record("bad-os")
    history.record("good-preload")

    recorded: list[str] = []

    def _flaky_add_history(entry: str) -> None:
        if entry == "bad-locale":
            raise UnicodeEncodeError("ascii", entry, 0, 1, "ordinal not in range")
        if entry == "bad-value":
            raise ValueError("invalid entry")
        if entry == "bad-os":
            raise OSError("readline io error")
        recorded.append(entry)

    fake_readline = SimpleNamespace(
        set_auto_history=Mock(),
        clear_history=Mock(),
        add_history=Mock(side_effect=_flaky_add_history),
    )

    with ReadlineBridge(
        history,
        is_tty=lambda: True,
        import_readline=lambda: fake_readline,
    ) as bridge:
        assert bridge.active is True
        bridge.record("bad-locale")
        bridge.record("bad-value")
        bridge.record("bad-os")
        bridge.record("good-live")

    assert recorded == ["good-preload", "good-live"]


@pytest.mark.parametrize("failing_hook", ["set_auto_history", "clear_history"])
@pytest.mark.parametrize("exc", [OSError("libedit error"), ValueError("unsupported")])
def test_readline_bridge_fails_open_when_setup_hooks_raise(
    tmp_path: Path, failing_hook: str, exc: Exception
) -> None:
    history = InputHistory.load(path=tmp_path / HISTORY_FILENAME, persist=False)
    history.record("existing")

    fake_readline = SimpleNamespace(
        set_auto_history=Mock(),
        clear_history=Mock(),
        add_history=Mock(),
    )
    getattr(fake_readline, failing_hook).side_effect = exc

    with ReadlineBridge(
        history,
        is_tty=lambda: True,
        import_readline=lambda: fake_readline,
    ) as bridge:
        assert bridge.active is False
        bridge.record("ignored")

    fake_readline.add_history.assert_not_called()


def test_readline_bridge_handles_missing_readline_module_gracefully() -> None:
    importer = Mock(side_effect=ImportError("no readline"))
    with ReadlineBridge(
        is_tty=lambda: True,
        import_readline=importer,
    ) as bridge:
        assert bridge.active is False
        bridge.record("ignored")
    importer.assert_called_once_with()


def test_default_is_tty_guards_platform_and_never_calls_fileno() -> None:
    stdin = Mock()
    stdin.isatty.return_value = True
    stdin.fileno.side_effect = AssertionError("fileno must not be called")
    stdout = Mock()
    stdout.isatty.return_value = True
    stdout.fileno.side_effect = AssertionError("fileno must not be called")

    fake_sys_posix = SimpleNamespace(platform="linux", stdin=stdin, stdout=stdout)
    with patch.object(repl_input, "sys", fake_sys_posix):
        assert repl_input._default_is_tty() is True

    fake_sys_win = SimpleNamespace(platform="win32", stdin=stdin, stdout=stdout)
    with patch.object(repl_input, "sys", fake_sys_win):
        assert repl_input._default_is_tty() is False

    broken_stdin = Mock()
    broken_stdin.isatty.side_effect = ValueError("closed stream")
    fake_sys_broken = SimpleNamespace(
        platform="linux", stdin=broken_stdin, stdout=stdout
    )
    with patch.object(repl_input, "sys", fake_sys_broken):
        assert repl_input._default_is_tty() is False
