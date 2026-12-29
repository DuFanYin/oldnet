"""The logs of a run's processes: written (LogWriter), and what they say for a program, by common.line, the one reader
of their lines."""

import os
import selectors
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from common import line


class LogWriter:
    """The processes' logs, as a device's system logger takes them: a process's stdout and stderr are a pipe, and a
    thread of the run's own appends what comes of it to the log file. So no node's loop waits for the host's disk when
    it logs a line, and what a killed process had logged is still written."""

    def __init__(self) -> None:
        self.sel = selectors.DefaultSelector()
        self.wake_r, self.wake_w = os.pipe()
        self.sel.register(self.wake_r, selectors.EVENT_READ)
        self.lock = threading.Lock()
        self.adds: list[tuple[int, int]] = []  # (the pipe's read end, the log file's) to take
        self.open = 0  # pipes not yet at their end
        self.ended = threading.Condition(self.lock)
        self.thread = threading.Thread(target=self.loop, name="logs", daemon=True)
        self.thread.start()

    def popen(self, argv: Sequence[str], path: Path, mode: str, **kw: Any) -> subprocess.Popen[bytes]:
        """argv started, its stdout and stderr a pipe to the log at path (mode "a" or "w")"""
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode == "a" else os.O_TRUNC), 0o644)
        r, w = os.pipe()
        try:
            p = subprocess.Popen(argv, stdout=w, stderr=subprocess.STDOUT, **kw)
        except BaseException:
            os.close(r)
            os.close(fd)
            raise
        finally:
            os.close(w)
        os.set_blocking(r, False)
        with self.lock:
            self.adds.append((r, fd))
            self.open += 1
        os.write(self.wake_w, b"x")
        return p

    def loop(self) -> None:
        while True:
            for key, _ in self.sel.select():
                if key.fd == self.wake_r:
                    os.read(self.wake_r, 4096)
                    with self.lock:
                        adds, self.adds = self.adds, []
                    for r, fd in adds:
                        self.sel.register(r, selectors.EVENT_READ, fd)
                    continue
                try:
                    data = os.read(key.fd, 1 << 16)
                except BlockingIOError:
                    continue
                if data:
                    while data:
                        data = data[os.write(key.data, data) :]
                    continue
                self.sel.unregister(key.fd)
                os.close(key.fd)
                os.close(key.data)
                with self.lock:
                    self.open -= 1
                    self.ended.notify_all()

    def drain(self, timeout: float = 30) -> None:
        """once the processes have ended: until every pipe is at its end (what they logged written)"""
        with self.lock:
            self.ended.wait_for(lambda: self.open == 0 and not self.adds, timeout)


def lines_of(path: Path) -> list[line.Line]:
    """the Lines of a process's log; none when it is not there"""
    return line.read_all(path.read_text(errors="replace")) if path.exists() else []


def last_lines(path: Path, size: int = 1 << 14) -> list[line.Line]:
    """the Lines at the end of a process's log: of its last size bytes, the whole lines"""
    try:
        with open(path, "rb") as f:
            start = max(0, f.seek(0, os.SEEK_END) - size)
            f.seek(start)
            text = f.read().decode(errors="replace")
    except OSError:
        return []
    return line.read_all(text if start == 0 else text.partition("\n")[2])


def counts_of(lines: Sequence[line.Line]) -> dict[str, int]:
    """a node's last counts, the last line of each kind (common/line.h: "counts", its kind, then name=value),
    {name: number} in the order written; a restarted node's are its last process's"""
    last = {}
    for x in lines:
        if x.is_counts:
            last[x.kind] = x.values
    return {name: v for values in last.values() for name, v in values.items()}


def counts_time(lines: Sequence[line.Line]) -> float | None:
    """when (s in the logs) a node last wrote its counts (its steps line, the last of them), None if it has not"""
    return next((x.time for x in reversed(lines) if x.kind == "counts steps"), None)


def shards_loaded(lines: Sequence[line.Line]) -> list[tuple[int, float, float]]:
    """the loads of a shard's weights a node's lines tell of (its `loaded` events), in order: [(shard, seconds, GiB
    read)]"""
    return [(x.values["shard"], x.values["s"], x.values["bytes"] / (1 << 30)) for x in lines if x.kind == "loaded"]
