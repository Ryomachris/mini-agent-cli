"""Provider-independent tool definition types."""

from typing import Literal, TypedDict


class _Parameters(TypedDict):
    type: Literal["object"]
    properties: dict[str, dict[str, object]]
    required: list[str]
    additionalProperties: Literal[False]


class ToolDefinition(TypedDict):
    name: str
    description: str
    parameters: _Parameters
