"""Bounded reads for automatic searches, guidance and approval previews."""

import os
import stat
from pathlib import Path


def is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def is_regular_file(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not is_link(info)


def read_checked(path: Path, expected: os.stat_result, limit: int) -> bytes:
    """Read up to limit bytes from the previously inspected regular file."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    with open(
        path, "rb", buffering=0, opener=lambda name, _: os.open(name, flags)
    ) as stream:
        opened = os.fstat(stream.fileno())
        current = path.lstat()
        if not (
            is_regular_file(opened)
            and is_regular_file(current)
            and os.path.samestat(expected, opened)
            and os.path.samestat(current, opened)
        ):
            raise OSError("File changed during inspection.")
        return stream.read(limit)
