"""Read a bounded UTF-8 page while retaining the original line endings."""

import re
from collections.abc import Iterator
from typing import TextIO

DEFAULT_READ_LIMIT = 200
MAX_READ_LIMIT = 1000
MAX_READ_BYTES = 32 * 1024
_SEGMENTS = re.compile(r"[^\r\n]+|\r\n?|\n")


def _segments(stream: TextIO) -> Iterator[str]:
    pending = ""
    while chunk := stream.read(8192):
        chunk = pending + chunk
        pending = ""
        if chunk.endswith("\r"):
            pending = "\r"
            chunk = chunk[:-1]
        for match in _SEGMENTS.finditer(chunk):
            yield match[0]
    if pending:
        yield pending


def read_page(
    stream: TextIO, offset: int, limit: int, column: int
) -> tuple[str, int | None, int | None]:
    content: list[str] = []
    remaining = MAX_READ_BYTES
    line = position = 0
    for segment in _segments(stream):
        if line == offset + limit or remaining == 0:
            return "".join(content), line, position

        line_ending = segment in ("\n", "\r", "\r\n")
        if line >= offset:
            start = max(0, column - position) if line == offset else 0
            part = segment[start:]
            encoded = part.encode("utf-8")
            if len(encoded) > remaining:
                prefix = (
                    "" if line_ending else encoded[:remaining].decode("utf-8", "ignore")
                )
                content.append(prefix)
                return "".join(content), line, position + start + len(prefix)
            content.append(part)
            remaining -= len(encoded)

        if line_ending:
            line += 1
            position = 0
        else:
            position += len(segment)

    return "".join(content), None, None
