"""Capture bounded output from both pipes without blocking the timeout."""

import codecs
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

_MAX_OUTPUT_BYTES = 32 * 1024


@dataclass(frozen=True)
class CapturedCommand:
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    exit_code: int | None = None


class _Capture:
    def __init__(self, pipe: IO[bytes]) -> None:
        os.set_blocking(pipe.fileno(), False)
        self._pipe = pipe
        self._prefix = bytearray()
        self._truncated = False
        self._eof = False

    def read_available(self, *, finished: bool) -> bool:
        if self._eof or (finished and self._truncated):
            return False
        chunk = self._pipe.read(8192)
        if chunk is None:
            return False
        if not chunk:
            self._eof = True
            return False
        remaining = _MAX_OUTPUT_BYTES - len(self._prefix)
        self._prefix.extend(chunk[:remaining])
        self._truncated |= len(chunk) > remaining
        return True

    def result(self) -> tuple[str, bool]:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        value = decoder.decode(self._prefix, final=not self._truncated)
        value = value.replace("\r\n", "\n").replace("\r", "\n")
        encoded = value.encode("utf-8")
        if len(encoded) > _MAX_OUTPUT_BYTES:
            return encoded[:_MAX_OUTPUT_BYTES].decode("utf-8", "ignore"), True
        return value, self._truncated


def run_bounded(argv: tuple[str, ...], cwd: Path, timeout: float) -> CapturedCommand:
    with subprocess.Popen(
        argv,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        shell=False,
    ) as process:
        assert process.stdout is not None and process.stderr is not None
        deadline = time.monotonic() + timeout
        exit_code = None
        try:
            stdout = _Capture(process.stdout)
            stderr = _Capture(process.stderr)
            while (exit_code := process.poll()) is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    process.kill()
                    process.wait()
                    break
                read_stdout = stdout.read_available(finished=False)
                read_stderr = stderr.read_available(finished=False)
                if not read_stdout and not read_stderr:
                    time.sleep(min(remaining, 0.01))

            # Drain data already in the pipes after the direct child exits.
            for capture in (stdout, stderr):
                while capture.read_available(finished=True):
                    pass
        finally:
            if process.poll() is None:
                process.kill()

        out, out_truncated = stdout.result()
        err, err_truncated = stderr.result()
        return CapturedCommand(out, err, out_truncated, err_truncated, exit_code)
