"""Discover and invoke workspace tools from trusted Python code."""

import math
from collections.abc import Callable
from copy import deepcopy
from functools import partial
from pathlib import Path

from mini_agent_cli.permissions import READ_ONLY_TOOLS
from mini_agent_cli.read_page import MAX_READ_LIMIT
from mini_agent_cli.search import (
    DiscoveryResult,
    GrepResult,
    validate_directory,
    validate_pattern,
    validate_query,
)
from mini_agent_cli.tool_types import ToolDefinition as ToolDefinition
from mini_agent_cli.tools import (
    EditResult,
    ExecuteResult,
    ReadResult,
    WorkspaceTools,
    WriteResult,
    validate_command_text,
    validate_path_text,
)

type ToolResult = (
    ReadResult | WriteResult | EditResult | ExecuteResult | DiscoveryResult | GrepResult
)


_TOOL_DEFINITIONS: list[ToolDefinition] = [
    {
        "name": "read",
        "description": (
            "Read a UTF-8 file from zero-based line offset and character column "
            "(both default 0). Default 200 lines, at most 32 KiB. When truncated, "
            "continue with next_offset and next_column as offset and column."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "column": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_READ_LIMIT},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "write",
        "description": "Write UTF-8 text to a workspace file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "edit",
        "description": "Replace a unique occurrence of text in a workspace file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string", "minLength": 1},
                "new_text": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "execute",
        "description": "Run a trusted command from the workspace root without a sandbox.",
        "parameters": {
            "type": "object",
            "properties": {
                "argv": {
                    "type": "array",
                    "minItems": 1,
                    "prefixItems": [{"type": "string", "pattern": r"\S"}],
                    "items": {"type": "string"},
                },
                "timeout": {
                    "type": "number",
                    "description": "Timeout in seconds.",
                    "exclusiveMinimum": 0,
                    "default": 30,
                },
            },
            "required": ["argv"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_dir",
        "description": (
            "List immediate workspace directory entries. Use '.' for the root. "
            "Results are sorted workspace-relative paths with '/' after directories "
            "and capped at 100 entries."
        ),
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "glob",
        "description": (
            "Find files using a workspace-relative pattern with '/' separators. "
            "Use '*', '?' or '[]' within a component, or '**' for zero or more "
            "components. Results are sorted and capped at 100 entries."
        ),
        "parameters": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
    {
        "name": "grep",
        "description": (
            "Find a case-sensitive literal on a single line of UTF-8 workspace files. "
            "Optionally restrict files with a glob pattern (default **/*). "
            "Returns relative paths, one-based line numbers and bounded previews."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "pattern": {"type": "string"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


class UnknownToolError(ValueError):
    """The requested name is not registered."""


def _validate_fields(name: str, arguments: object) -> dict[str, object]:
    for definition in _TOOL_DEFINITIONS:
        if definition["name"] == name:
            schema = definition["parameters"]
            break
    else:
        raise UnknownToolError(f"Unknown tool: {name!r}.")

    if not isinstance(arguments, dict) or not all(
        isinstance(key, str) for key in arguments
    ):
        raise ValueError(f"Tool '{name}' expects an object with string keys.")
    for field in schema["required"]:
        if field not in arguments:
            raise ValueError(f"Tool '{name}' is missing required argument '{field}'.")
    for field in arguments:
        if field not in schema["properties"]:
            raise ValueError(f"Tool '{name}' received unexpected argument {field!r}.")
    return arguments


def _require_string(name: str, field: str, value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Tool '{name}' argument '{field}' must be a string.")
    return value


def _validate_argv(value: object) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(arg, str) for arg in value)
    ):
        raise ValueError(
            "Tool 'execute' argument 'argv' must be a non-empty array of strings."
        )
    if not value[0].strip():
        raise ValueError("Tool 'execute' requires a nonblank program name in argv[0].")
    return value


def _validate_timeout(value: object) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        try:
            if math.isfinite(value):
                return value
        except OverflowError:
            # An integer can exceed the range supported by subprocess timeouts.
            pass
    raise ValueError(
        "Tool 'execute' argument 'timeout' must be a finite positive number."
    )


class ToolRegistry:
    """Expose registered tools bound to an existing workspace."""

    def __init__(self, tools: WorkspaceTools) -> None:
        self._tools = tools

    def list_tools(self, *, read_only: bool = False) -> list[ToolDefinition]:
        """Return independent, JSON-serializable definitions without running tools."""
        if not read_only:
            return deepcopy(_TOOL_DEFINITIONS)
        return deepcopy(
            [
                definition
                for definition in _TOOL_DEFINITIONS
                if definition["name"] in READ_ONLY_TOOLS
            ]
        )

    @property
    def workspace_root(self) -> Path:
        return self._tools.workspace_root

    def resolve_path(self, path: str) -> Path:
        return self._tools.resolve_path(path)

    def validate(self, name: str, arguments: dict[str, object]) -> None:
        """Preflight untrusted input without invoking a tool."""
        self._prepare(name, arguments)
        # Direct trusted calls report these errors as typed tool results.
        if name == "execute":
            argv = arguments["argv"]
            assert isinstance(argv, list)
            validate_command_text(argv)
        elif name in ("glob", "grep"):
            if name == "grep":
                query = arguments["query"]
                assert isinstance(query, str)
                validate_query(query)
            pattern = arguments.get("pattern", "**/*")
            assert isinstance(pattern, str)
            validate_pattern(pattern)
        else:
            path = arguments["path"]
            assert isinstance(path, str)
            if name == "list_dir":
                validate_directory(path)
            else:
                validate_path_text(path)

    def invoke(self, name: str, arguments: object) -> ToolResult:
        """Raise ValueError for invalid calls and preserve tool results verbatim."""
        return self._prepare(name, arguments)()

    def _prepare(self, name: str, arguments: object) -> Callable[[], ToolResult]:
        args = _validate_fields(name, arguments)
        match name:
            case "read":
                path = _require_string(name, "path", args["path"])
                page: dict[str, int] = {}
                for field in ("offset", "column", "limit"):
                    if field not in args:
                        continue
                    value = args[field]
                    if (
                        not isinstance(value, int)
                        or isinstance(value, bool)
                        or value < 0
                        or (field == "limit" and not 1 <= value <= MAX_READ_LIMIT)
                    ):
                        raise ValueError(f"Invalid read argument '{field}'.")
                    page[field] = value
                return partial(self._tools.read, path, **page)
            case "write":
                path = _require_string(name, "path", args["path"])
                content = _require_string(name, "content", args["content"])
                if "overwrite" not in args:
                    return partial(self._tools.write, path, content)
                overwrite = args["overwrite"]
                if not isinstance(overwrite, bool):
                    raise ValueError(
                        "Tool 'write' argument 'overwrite' must be a boolean."
                    )
                return partial(self._tools.write, path, content, overwrite=overwrite)
            case "edit":
                path = _require_string(name, "path", args["path"])
                old_text = _require_string(name, "old_text", args["old_text"])
                new_text = _require_string(name, "new_text", args["new_text"])
                if not old_text:
                    raise ValueError(
                        "Tool 'edit' argument 'old_text' must not be empty."
                    )
                return partial(self._tools.edit, path, old_text, new_text)
            case "execute":
                argv = _validate_argv(args["argv"])
                if "timeout" not in args:
                    return partial(self._tools.execute, argv)
                return partial(
                    self._tools.execute,
                    argv,
                    timeout=_validate_timeout(args["timeout"]),
                )
            case "list_dir":
                return partial(
                    self._tools.list_dir, _require_string(name, "path", args["path"])
                )
            case "glob":
                return partial(
                    self._tools.glob, _require_string(name, "pattern", args["pattern"])
                )
            case "grep":
                query = _require_string(name, "query", args["query"])
                pattern = _require_string(name, "pattern", args.get("pattern", "**/*"))
                return partial(self._tools.grep, query, pattern)
            case _:
                raise ValueError(f"Unknown tool: {name!r}.")
