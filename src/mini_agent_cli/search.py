"""Bounded, read-only workspace discovery."""

import os
import stat
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PureWindowsPath

from .file_reads import is_link, is_regular_file, read_checked
from .permissions import is_sensitive

_RESULT_LIMIT = 100
_SCAN_LIMIT = 10_000
_PATTERN_LIMIT = 1024
_PATTERN_PART_LIMIT = 64
_FILE_BYTE_LIMIT = 256 * 1024
_TOTAL_BYTE_LIMIT = 8 * 1024 * 1024
_PREVIEW_LIMIT = 300
_EXCLUDED_NAMES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".uv-cache",
    ".venv",
    "__pycache__",
    "node_modules",
}


@dataclass(frozen=True)
class DiscoveryResult:
    ok: bool
    entries: tuple[str, ...] = ()
    truncated: bool = False
    error: str | None = None


@dataclass(frozen=True)
class GrepMatch:
    path: str
    line_number: int
    text: str


@dataclass(frozen=True)
class GrepResult:
    ok: bool
    matches: tuple[GrepMatch, ...] = ()
    truncated: bool = False
    error: str | None = None


def _parts(raw: str) -> tuple[str, ...]:
    if not raw.strip() or "\x00" in raw:
        raise ValueError("Enter a non-empty workspace-relative path or pattern.")
    path = PureWindowsPath(raw)
    if path.anchor or ".." in path.parts:
        raise ValueError("Use a workspace-relative path without parent traversal.")
    if any(":" in part for part in path.parts):
        raise ValueError("Path components must not contain colons.")
    return path.parts


def validate_directory(path: str) -> None:
    _parts(path)


def validate_pattern(pattern: str) -> None:
    _pattern_parts(pattern)


def _pattern_parts(pattern: str) -> tuple[str, ...]:
    if len(pattern) > _PATTERN_LIMIT:
        raise ValueError("Glob patterns must be at most 1024 characters.")
    parts = _parts(pattern)
    if not parts:
        raise ValueError("Enter a glob pattern with at least one path component.")
    if len(parts) > _PATTERN_PART_LIMIT:
        raise ValueError("Glob patterns must have at most 64 path components.")
    return tuple(
        part
        for index, part in enumerate(parts)
        if part != "**" or index == 0 or parts[index - 1] != "**"
    )


def validate_query(query: str) -> None:
    if len(query) > _PATTERN_LIMIT:
        raise ValueError("Search queries must be at most 1024 characters.")
    if not query.strip() or "\x00" in query or query.splitlines() != [query]:
        raise ValueError("Enter a non-blank single-line search query.")


def _excluded(path: Path) -> bool:
    return path.name.casefold().rstrip(" .") in _EXCLUDED_NAMES or is_sensitive(path)


def _directory(root: Path, parts: tuple[str, ...]) -> Path:
    directory = root
    for part in parts:
        if os.name == "nt" and part != part.rstrip(" ."):
            raise ValueError("Windows path components must not end in spaces or dots.")
        directory /= part
        if _excluded(directory):
            raise ValueError("Directory is excluded from workspace discovery.")
        info = directory.lstat()
        if is_link(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError(
                "Path must identify a directory without symbolic links or junctions."
            )
    resolved = directory.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError("Path escapes the configured workspace.")
    if any(_excluded(Path(part)) for part in resolved.relative_to(root).parts):
        raise ValueError("Directory is excluded from workspace discovery.")
    return resolved


def _children(
    directory: Path, remaining: int
) -> tuple[list[tuple[Path, bool]], int, bool]:
    children: list[tuple[Path, bool]] = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if remaining == 0:
                return children, remaining, True
            remaining -= 1
            path = directory / entry.name
            if _excluded(path):
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if is_link(info):
                continue
            if stat.S_ISDIR(info.st_mode):
                children.append((path, True))
            elif stat.S_ISREG(info.st_mode):
                children.append((path, False))
    return children, remaining, False


def _success(entries: list[str], scan_truncated: bool) -> DiscoveryResult:
    return DiscoveryResult(
        ok=True,
        entries=tuple(sorted(entries)[:_RESULT_LIMIT]),
        truncated=scan_truncated or len(entries) > _RESULT_LIMIT,
    )


def list_dir(root: Path, path: str) -> DiscoveryResult:
    try:
        directory = _directory(root, _parts(path))
        children, _, scan_truncated = _children(directory, _SCAN_LIMIT)
    except ValueError as exc:
        return DiscoveryResult(ok=False, error=str(exc))
    except (OSError, RuntimeError):
        return DiscoveryResult(
            ok=False, error="Could not list the requested directory."
        )
    entries = [
        child.relative_to(root).as_posix() + ("/" if is_dir else "")
        for child, is_dir in children
    ]
    return _success(entries, scan_truncated)


def _recursive_states(parts: tuple[str, ...], states: set[int]) -> set[int]:
    """Include positions reached by matching zero components with **."""
    return states | {
        index + 1 for index in states if index < len(parts) and parts[index] == "**"
    }


def _match_name(parts: tuple[str, ...], states: set[int], name: str) -> set[int]:
    matched = set()
    for index in states:
        if index == len(parts):
            continue
        segment = parts[index]
        if segment == "**":
            matched.add(index)
        elif fnmatchcase(name, segment):
            matched.add(index + 1)
    return _recursive_states(parts, matched)


def _scan_files(root: Path, pattern: str) -> tuple[list[str], bool]:
    parts = _pattern_parts(pattern)
    pending = [(root, _recursive_states(parts, {0}))]
    remaining = _SCAN_LIMIT
    entries: list[str] = []
    scan_truncated = False
    while pending and not scan_truncated:
        directory, states = pending.pop()
        directory = _directory(root, directory.relative_to(root).parts)
        children, remaining, scan_truncated = _children(directory, remaining)
        for child, is_dir in sorted(children, reverse=True):
            matched = _match_name(parts, states, child.name)
            if is_dir:
                matched.discard(len(parts))
                if matched:
                    pending.append((child, matched))
            elif len(parts) in matched:
                entries.append(child.relative_to(root).as_posix())
    return entries, scan_truncated


def glob(root: Path, pattern: str) -> DiscoveryResult:
    try:
        entries, scan_truncated = _scan_files(root, pattern)
    except ValueError as exc:
        return DiscoveryResult(ok=False, error=str(exc))
    except (OSError, RuntimeError):
        return DiscoveryResult(ok=False, error="Could not search the workspace.")
    return _success(entries, scan_truncated)


def _read_text(path: Path, remaining: int) -> tuple[str, int, bool]:
    info = path.lstat()
    if not is_regular_file(info) or info.st_size > _FILE_BYTE_LIMIT:
        return "", remaining, False
    if info.st_size > remaining:
        return "", remaining, True
    content = read_checked(path, info, min(_FILE_BYTE_LIMIT + 1, remaining))
    remaining -= len(content)
    if len(content) > _FILE_BYTE_LIMIT:
        return "", remaining, False
    if b"\x00" in content:
        return "", remaining, False
    try:
        return content.decode("utf-8"), remaining, False
    except UnicodeDecodeError:
        return "", remaining, False


def grep(root: Path, query: str, pattern: str) -> GrepResult:
    try:
        validate_query(query)
        entries, scan_truncated = _scan_files(root, pattern)
        remaining = _TOTAL_BYTE_LIMIT
        matches: list[GrepMatch] = []
        for entry in sorted(entries):
            path = root / entry
            try:
                parent = _directory(root, path.parent.relative_to(root).parts)
                content, remaining, budget_reached = _read_text(
                    parent / path.name, remaining
                )
            except FileNotFoundError:
                continue
            if budget_reached:
                return GrepResult(ok=True, matches=tuple(matches), truncated=True)
            for line_number, line in enumerate(content.splitlines(), start=1):
                position = line.find(query)
                if position == -1:
                    continue
                if len(matches) == _RESULT_LIMIT:
                    return GrepResult(ok=True, matches=tuple(matches), truncated=True)
                preview_start = min(position, max(len(line) - _PREVIEW_LIMIT, 0))
                preview = line[preview_start : preview_start + _PREVIEW_LIMIT]
                matches.append(GrepMatch(entry, line_number, preview))
    except ValueError as exc:
        return GrepResult(ok=False, error=str(exc))
    except (OSError, RuntimeError):
        return GrepResult(ok=False, error="Could not search the workspace.")
    return GrepResult(ok=True, matches=tuple(matches), truncated=scan_truncated)
