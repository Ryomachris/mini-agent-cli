import json
import sys
from pathlib import Path
from unittest.mock import Mock, call, create_autospec

import pytest

from mini_agent_cli.search import DiscoveryResult
from mini_agent_cli.tool_registry import ToolRegistry, ToolResult
from mini_agent_cli.tools import (
    EditResult,
    ExecuteResult,
    ReadResult,
    WorkspaceTools,
    WriteResult,
)


@pytest.fixture
def tools() -> Mock:
    mock: Mock = create_autospec(WorkspaceTools, instance=True, spec_set=True)
    return mock


def test_discovery_is_offline_and_returns_independent_definitions(
    tools: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ToolRegistry(tools)

    def unexpected_io(*args: object, **kwargs: object) -> None:
        pytest.fail("Tool discovery attempted I/O")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", unexpected_io)
        patch.setattr(Path, "stat", unexpected_io)
        patch.setattr("mini_agent_cli.tools.run_bounded", unexpected_io)
        definitions = registry.list_tools()

    assert tools.mock_calls == []
    assert [item["name"] for item in definitions] == [
        "read",
        "write",
        "edit",
        "execute",
        "list_dir",
        "glob",
        "grep",
    ]
    assert all(item["description"].strip() for item in definitions)
    assert json.loads(json.dumps(definitions, allow_nan=False)) == definitions
    definitions[0]["parameters"]["properties"].clear()
    assert "path" in registry.list_tools()[0]["parameters"]["properties"]


def test_parameter_schemas(tools: Mock) -> None:
    schemas = {
        item["name"]: item["parameters"] for item in ToolRegistry(tools).list_tools()
    }
    for schema in schemas.values():
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False

    assert schemas["read"]["required"] == ["path"]
    assert set(schemas["read"]["properties"]) == {"path", "offset", "column", "limit"}
    assert schemas["write"]["required"] == ["path", "content"]
    assert schemas["write"]["properties"] == {
        "path": {"type": "string"},
        "content": {"type": "string"},
        "overwrite": {"type": "boolean", "default": False},
    }
    assert schemas["edit"]["required"] == ["path", "old_text", "new_text"]
    assert schemas["edit"]["properties"] == {
        "path": {"type": "string"},
        "old_text": {"type": "string", "minLength": 1},
        "new_text": {"type": "string"},
    }
    assert schemas["execute"]["required"] == ["argv"]
    properties = schemas["execute"]["properties"]
    assert set(properties) == {"argv", "timeout"}
    assert properties["argv"] == {
        "type": "array",
        "minItems": 1,
        "prefixItems": [{"type": "string", "pattern": r"\S"}],
        "items": {"type": "string"},
    }
    assert properties["timeout"]["type"] == "number"
    assert properties["timeout"]["exclusiveMinimum"] == 0
    assert properties["timeout"]["default"] == 30
    assert schemas["list_dir"]["required"] == ["path"]
    assert schemas["list_dir"]["properties"] == {"path": {"type": "string"}}
    assert schemas["grep"]["required"] == ["query"]
    assert schemas["glob"]["required"] == ["pattern"]
    assert schemas["glob"]["properties"] == {"pattern": {"type": "string"}}


@pytest.mark.parametrize(
    ("name", "arguments", "expected_call", "result"),
    [
        (
            "read",
            {"path": "a"},
            call.read("a"),
            ReadResult(False, "a", error="Missing"),
        ),
        (
            "read",
            {"path": "a", "offset": 2, "column": 1, "limit": 3},
            call.read("a", offset=2, column=1, limit=3),
            ReadResult(True, "a", "hello"),
        ),
        (
            "write",
            {"path": "a", "content": ""},
            call.write("a", ""),
            WriteResult(True, "a"),
        ),
        (
            "write",
            {"path": "a", "content": "b", "overwrite": True},
            call.write("a", "b", overwrite=True),
            WriteResult(True, "a", bytes_written=1),
        ),
        (
            "edit",
            {"path": "a", "old_text": " ", "new_text": ""},
            call.edit("a", " ", ""),
            EditResult(True, "a", replacements=1),
        ),
        (
            "execute",
            {"argv": ["prog", ""]},
            call.execute(["prog", ""]),
            ExecuteResult(True, ("prog", ""), exit_code=2),
        ),
        (
            "execute",
            {"argv": ["prog"], "timeout": 0.5},
            call.execute(["prog"], timeout=0.5),
            ExecuteResult(False, ("prog",), timed_out=True),
        ),
        (
            "list_dir",
            {"path": "."},
            call.list_dir("."),
            DiscoveryResult(True, ("docs/", "notes.txt"), False, None),
        ),
        (
            "glob",
            {"pattern": "**/*.txt"},
            call.glob("**/*.txt"),
            DiscoveryResult(True, ("docs/notes.txt",), False, None),
        ),
    ],
)
def test_dispatch_once_and_preserve_result(
    tools: Mock,
    name: str,
    arguments: dict[str, object],
    expected_call: object,
    result: ToolResult,
) -> None:
    getattr(tools, name).return_value = result
    assert ToolRegistry(tools).invoke(name, arguments) is result
    assert tools.mock_calls == [expected_call]


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("_resolve_path", {"path": "a"}, "Unknown tool"),
        ("workspace_root", {}, "Unknown tool"),
        ("delete", {}, "Unknown tool"),
        ("read", None, "object"),
        ("read", [], "object"),
        ("read", "{}", "object"),
        ("read", {1: "a"}, "string keys"),
        ("read", {}, "path"),
        ("read", {"path": "a", "workspace_root": "."}, "workspace_root"),
        ("read", {"path": Path("a")}, "path"),
        ("write", {"path": "a"}, "content"),
        ("write", {"path": 1, "content": "b"}, "path"),
        ("write", {"path": "a", "content": None}, "content"),
        ("edit", {"path": "a", "old_text": "b"}, "new_text"),
        ("edit", {"path": "a", "old_text": "", "new_text": "c"}, "old_text"),
        ("edit", {"path": "a", "old_text": 1, "new_text": "c"}, "old_text"),
        ("edit", {"path": "a", "old_text": "b", "new_text": None}, "new_text"),
        ("execute", {}, "argv"),
        ("execute", {"argv": ["prog"], "shell": True}, "shell"),
        ("list_dir", {}, "path"),
        ("list_dir", {"path": 1}, "path"),
        ("glob", {}, "pattern"),
        ("grep", {}, "query"),
        ("grep", {"query": 1}, "query"),
        ("grep", {"query": "x", "pattern": None}, "pattern"),
        ("glob", {"pattern": ["*"]}, "pattern"),
    ],
)
def test_invalid_calls_never_dispatch(
    tools: Mock, name: str, arguments: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ToolRegistry(tools).invoke(name, arguments)
    assert tools.mock_calls == []


def test_preflight_without_dispatch(tools: Mock) -> None:
    registry = ToolRegistry(tools)
    registry.validate("read", {"path": "file"})
    registry.validate("write", {"path": "file", "content": ""})
    registry.validate("edit", {"path": "file", "old_text": "a", "new_text": ""})
    registry.validate("execute", {"argv": ["prog", ""], "timeout": 1})
    registry.validate("list_dir", {"path": "."})
    registry.validate("glob", {"pattern": "**/*.txt"})
    registry.validate("grep", {"query": "def main"})
    assert tools.mock_calls == []


def test_preflight_preserves_trusted_failures(tmp_path: Path) -> None:
    registry = ToolRegistry(WorkspaceTools(tmp_path))
    with pytest.raises(ValueError):
        registry.validate("read", {"path": " "})
    with pytest.raises(ValueError):
        registry.validate("execute", {"argv": ["bad\x00"]})
    with pytest.raises(ValueError):
        registry.validate("list_dir", {"path": " "})
    with pytest.raises(ValueError):
        registry.validate("glob", {"pattern": "../*.txt"})
    with pytest.raises(ValueError):
        registry.validate("grep", {"query": "a\nb"})
    with pytest.raises(ValueError):
        registry.validate("grep", {"query": "a", "pattern": "../*"})
    assert not registry.invoke("read", {"path": " "}).ok
    assert not registry.invoke("execute", {"argv": ["bad\x00"]}).ok
    assert not registry.invoke("list_dir", {"path": " "}).ok
    assert not registry.invoke("glob", {"pattern": "../*.txt"}).ok


@pytest.mark.parametrize("overwrite", [0, 1, "false", None])
def test_invalid_overwrite(tools: Mock, overwrite: object) -> None:
    with pytest.raises(ValueError, match="overwrite"):
        ToolRegistry(tools).invoke(
            "write", {"path": "a", "content": "b", "overwrite": overwrite}
        )
    assert tools.mock_calls == []


@pytest.mark.parametrize(
    "argv", ["prog", ("prog",), [], [""], [" \t"], [1], ["prog", None]]
)
def test_invalid_argv(tools: Mock, argv: object) -> None:
    with pytest.raises(ValueError, match="argv"):
        ToolRegistry(tools).invoke("execute", {"argv": argv})
    assert tools.mock_calls == []


@pytest.mark.parametrize(
    "timeout",
    [
        True,
        False,
        0,
        -1,
        "30",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
    ],
)
def test_invalid_timeout(tools: Mock, timeout: object) -> None:
    with pytest.raises(ValueError, match="timeout"):
        ToolRegistry(tools).invoke("execute", {"argv": ["prog"], "timeout": timeout})
    assert tools.mock_calls == []


def test_file_roundtrip_and_implicit_overwrite_refusal(tmp_path: Path) -> None:
    registry = ToolRegistry(WorkspaceTools(tmp_path))
    path = "notes.txt"
    assert registry.invoke("write", {"path": path, "content": "hello"}).ok
    assert registry.invoke("read", {"path": path}) == ReadResult(True, path, "hello")
    assert registry.invoke(
        "edit", {"path": path, "old_text": "hello", "new_text": "world"}
    ) == EditResult(True, path, replacements=1)
    refused = registry.invoke("write", {"path": path, "content": "other"})
    assert isinstance(refused, WriteResult) and not refused.ok and refused.error
    assert registry.invoke("read", {"path": path}) == ReadResult(True, path, "world")


@pytest.mark.parametrize("exit_code", [0, 2])
def test_completed_process(tmp_path: Path, exit_code: int) -> None:
    registry = ToolRegistry(WorkspaceTools(tmp_path))
    argv = [sys.executable, "-c", f"raise SystemExit({exit_code})"]
    result = registry.invoke("execute", {"argv": argv, "timeout": 5})
    assert result == ExecuteResult(True, tuple(argv), exit_code=exit_code)


def test_launch_failure(tmp_path: Path) -> None:
    registry = ToolRegistry(WorkspaceTools(tmp_path))
    result = registry.invoke("execute", {"argv": [str(tmp_path / "missing-program")]})
    assert isinstance(result, ExecuteResult)
    assert not result.ok and result.error
    assert result.exit_code is None
    assert not result.timed_out


def test_list_tools_read_only_filter(tools: Mock) -> None:
    registry = ToolRegistry(tools)
    read_only = registry.list_tools(read_only=True)
    assert [item["name"] for item in read_only] == [
        "read",
        "list_dir",
        "glob",
        "grep",
    ]
    assert tools.mock_calls == []
    read_only[0]["parameters"]["properties"].clear()
    assert "path" in registry.list_tools(read_only=True)[0]["parameters"]["properties"]
