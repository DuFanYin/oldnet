#!/usr/bin/env python3
"""The host's side of the emulator's guard: on the host, as the user, python3 emulator/guard/host_watch.py. Nothing of
the emulator comes up while it does not run, and what is up is ended when it stops (watchdog.py).

It looks at what only the host sees, and only looks:
- docker: a container unhealthy or restarting, or docker itself not answering;
- the host's processes in D state: the same ones there through several looks on end. How many are at one look says
  nothing: many at once each wait a moment on a lock, as a run's do while it comes up, and that passes;
- the root disk, where the other users' containers live: 4 KiB written and synced every other second, and back in time.

What it finds goes into one file, MARK, every PERIOD s: when it looked, and what is wrong. One file, so that no two can
say otherwise; on the repository's disk, which the container has too, so that it gets there with docker or the root disk
standing still. It is the main checkout's: one host's side serves the runs of every checkout. A line each look to stdout
as well: the load, the memory available, the processes in D state, what is wrong.

To have it stay up:

  systemd-run --user --unit oldnet-host-watch --property Restart=always \\
      python3 /path/to/emulator/guard/host_watch.py

(journalctl --user -u oldnet-host-watch for its lines; systemctl --user stop oldnet-host-watch to end it.) Standard
library only, and nothing of the repository's: the host has no environment of it.
"""

import collections
import glob
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

PERIOD = 5  # s from a look to the next
DOCKER_LIMIT = 40  # s since docker last answered: it is asked every PERIOD s, and has 30 to answer
PROBE = f"/var/tmp/oldnet-root-probe-{os.getuid()}"
PROBE_LIMIT = 10  # s since the root disk's last probe was back: it stands still
STUCK_LOOKS = 6  # a process in D state at so many looks on end is stuck,
STUCK = 3  # and with so many stuck the host is: one or two may be a device's


def main_checkout(root: Path) -> Path:
    """the checkout that root is a worktree of, or root itself"""
    git = root / ".git"
    if not git.is_file():
        return root
    return (root / git.read_text().partition("gitdir:")[2].strip()).resolve().parents[2]


MARK = main_checkout(Path(__file__).resolve().parents[2]) / "runs" / "host-watch"


class Repeated[Found](threading.Thread):
    """A look that may hang, made over and over by a thread of its own: `found`, what the last one to come back gave,
    and when it did"""

    def __init__(self, look: Callable[[], Found | None], pause: float) -> None:
        super().__init__(daemon=True)
        self.look, self.pause = look, pause
        self.found: Found | None = None
        self.back = -math.inf
        self.start()

    def run(self) -> None:
        while True:
            found = self.look()
            if found is not None:
                self.back, self.found = time.monotonic(), found
            time.sleep(self.pause)

    def age(self) -> float:
        return time.monotonic() - self.back


def look_at_docker() -> list[str] | None:
    """the containers that are unhealthy or restarting, as docker says, in words; None: it did not answer"""
    try:
        r = subprocess.run(
            ["docker", "ps", "-a", "--format", "{{.Names}}\t{{.Status}}"], capture_output=True, text=True, timeout=30
        )
    except subprocess.TimeoutExpired:
        return None
    if r.returncode:
        return ["docker ps failed: " + " ".join(r.stderr.split())[:200]]
    return sorted(
        f"{name}: {status}"
        for name, _, status in (line.partition("\t") for line in r.stdout.splitlines())
        if "(unhealthy)" in status or status.startswith("Restarting")
    )


def probe_root_disk() -> float:
    """ms that 4 KiB took to the root disk"""
    t0 = time.monotonic()
    fd = os.open(PROBE, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        os.pwrite(fd, b"w" * 4096, 0)
        os.fsync(fd)
    finally:
        os.close(fd)
    return 1000 * (time.monotonic() - t0)


def in_d_state() -> dict[tuple[int, str], str]:
    """the host's processes in D state now: {(pid, when it started): its name}"""
    found = {}
    for path in glob.glob("/proc/[0-9]*/stat"):
        try:
            with open(path) as f:
                text = f.read()
        except OSError:
            continue
        rest = text[text.rfind(")") + 2 :].split()
        if rest[0] == "D":
            found[int(text.split()[0]), rest[19]] = text[text.find("(") + 1 : text.rfind(")")]
    return found


def find_stuck(looks: Sequence[Mapping[tuple[int, str], str]]) -> list[str]:
    """the names of the processes that were in D state at each of the last STUCK_LOOKS looks (in_d_state())"""
    last = list(looks)[-STUCK_LOOKS:]
    if len(last) < STUCK_LOOKS:
        return []
    return sorted(last[-1][p] for p in set.intersection(*map(set, last)))


def find_wrong(docker: list[str], docker_age: float, probe_age: float, stuck: list[str]) -> list[str]:
    """what is wrong with the host, in words, by what was looked at"""
    wrong = list(docker)
    if docker_age >= DOCKER_LIMIT:
        wrong.append(f"docker has not answered for {docker_age:.0f} s")
    if probe_age >= PROBE_LIMIT:
        wrong.append(f"4 KiB written to the root disk have not come back for {probe_age:.0f} s")
    if len(stuck) >= STUCK:
        wrong.append(
            f"{len(stuck)} processes in D state for {PERIOD * (STUCK_LOOKS - 1)} s on end "
            f"({', '.join(sorted(set(stuck)))})"
        )
    return wrong


def write_mark(wrong: list[str], path: Path = MARK) -> None:
    """what is wrong, looked at now; whole or not at all to whoever reads it"""
    new, said = path.with_name(f"{path.name}.{os.getpid()}"), "; ".join(wrong)[:500].replace("\n", " ")
    new.write_text(f"{time.time():.3f}\n{said}\n")
    os.replace(new, path)


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    docker, disk = Repeated(look_at_docker, PERIOD), Repeated(probe_root_disk, 2)
    looks: collections.deque[dict[tuple[int, str], str]] = collections.deque(maxlen=STUCK_LOOKS)
    print(f"marks {MARK} every {PERIOD} s", flush=True)
    MARK.parent.mkdir(exist_ok=True)
    try:
        while docker.found is None or disk.found is None:  # nothing is said before each has been back once
            time.sleep(0.2)
        while True:
            t0 = time.monotonic()
            looks.append(in_d_state())
            wrong = find_wrong(docker.found, docker.age(), disk.age(), find_stuck(looks))
            write_mark(wrong)
            with open("/proc/meminfo") as f:
                available = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) >> 20
            print(
                f"{time.strftime('%F %T')} | load {os.getloadavg()[0]:.1f} | {available} GiB available | "
                f"root disk {disk.found:.0f} ms | {len(looks[-1])} in D state "
                f"{sorted(set(looks[-1].values()))[:6]} | {'; '.join(wrong) or 'nothing wrong'}",
                flush=True,
            )
            time.sleep(max(0.0, PERIOD - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:  # nothing comes up on a mark whose maker is gone
        MARK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
