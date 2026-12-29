"""The guard in the container: a process of its own beside every bring-up, started by lifecycle.up() before anything is
made and there until all is gone. It ends what is up when the host is in trouble, by itself: the run may be stuck in
the very trouble.

Once a second it reads (Look, trouble.py) how the repository's disk does, which the host shares with others: a thread
(DiskSide) writes 4 KiB to it and syncs them, over and over; the host's available memory, and the container's against
its limit; and what the host's side says of what it alone sees (host_watch.py), whose file the same thread reads. What
is a reason to end, trouble.find_trouble() decides, the same before it says "ready", so that nothing comes up into it.

To end it, it first frees the host: what runs in the nodes killed, their cgroups removed, the storages detached, which
starts no program and reads no disk. Then SIGTERM to its owner, the process that brought the emulator up, which takes
down what is left if it can and finds why in why_of(); then it does so itself. All it needs is in memory before it says
ready: its code is locked there (lock_code()), and its log is in SHM.

Its owner's life is its stdin's. At its end the owner is gone, and what it left is taken down; unless the owner handed
the bring-up over first (`emulator up`, which ends with the emulator up): then the guard stays until that one is down.

The log has a line a look, and every few seconds the processes in D state with the kernel function each sleeps in:
what they wait on as the nodes come up is what tells a crowd at a lock from a disk that stands still. It is kept with
the owner's record.
"""

import argparse
import ctypes
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import IO, TextIO, cast

from common import ROOT, main_checkout
from emulator.guard.host_watch import MARK
from emulator.guard.trouble import PROBE_LIMIT_S, HostSide, Look, find_silence, find_trouble, read_mark
from emulator.host import facts
from emulator.kernel import cgroup, storage
from emulator.kernel.teardown import describe_removed, take_down
from emulator.state import ACTIVE, STATE

SHM = Path("/dev/shm/oldnet-watch")
PROBE = STATE / ".watch-probe"
HOST_SIDE = f"python3 {main_checkout()}/emulator/guard/host_watch.py"
OWNER_S = 120  # how long the owner has to take down what is left
D_STATE_EVERY = 4  # looks between two at the processes in D state
HANDED_OVER = "handed over"


class NotReadyError(RuntimeError):
    """the guard did not say that it is ready"""


def why_of(owner: int) -> Path:
    """where the guard of that process's bring-up says why it ended it"""
    return SHM / f"TRIGGERED-{owner}"


def log_of(owner: int) -> Path:
    return SHM / f"watch-{owner}.log"


def identity(path: Path) -> tuple[int, int] | None:
    """which file is there: another one written in its place is another; None: none"""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_ino, st.st_mtime_ns


class Watch:
    """The guard of this process's bring-up. NotReadyError, with why, unless it says that it is ready. groups: the
    resctrl groups that the bring-up will make, which it removes if this process does not live to. A guard that ends
    before its time ends this process too, by SIGTERM: nothing stays up unguarded."""

    def __init__(self, groups: Sequence[str] = ()) -> None:
        self.log = log_of(os.getpid())
        self.p = subprocess.Popen(
            [sys.executable, "-m", "emulator.guard.watchdog", *groups],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            process_group=0,
        )
        self.owner_end = cast(IO[bytes], self.p.stdin)  # (what is asked to be a pipe is one)
        said = cast(IO[bytes], self.p.stdout).readline().decode().strip()
        if said != "ready":
            self.end()
            raise NotReadyError(f"the emulator's guard is not ready: {said or 'it ended'}")
        threading.Thread(target=self.miss, daemon=True).start()

    def miss(self) -> None:
        self.p.wait()
        if not self.owner_end.closed:
            os.kill(os.getpid(), signal.SIGTERM)

    def why(self) -> str | None:
        """why it ended this process's bring-up, if it did"""
        try:
            return why_of(os.getpid()).read_text().strip() or None
        except OSError:
            return None

    def hand_over(self) -> None:
        """from here on the guard of what is up now (ACTIVE), whatever becomes of this process, until that is down"""
        self.owner_end.write(f"{HANDED_OVER} {' '.join(map(str, identity(ACTIVE) or ()))}\n".encode())
        self.owner_end.close()

    def end(self, record: Path | None = None) -> None:
        """its end, waited for: it first removes what is left of the emulator's, which must not meet the next
        bring-up's. Its log goes to the end of the file record"""
        self.owner_end.close()
        try:
            self.p.wait(timeout=300)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        if record is not None and self.log.exists():
            with open(record, "a") as f:
                f.write(self.log.read_text())
        self.log.unlink(missing_ok=True)
        why_of(os.getpid()).unlink(missing_ok=True)


class DiskSide(threading.Thread):
    """All that the guard has to do with the repository's disk, in a thread of its own, which a disk that stands still
    holds alone: the probe written and synced; then the host's side's file, and which state file is there. A file that
    cannot be read leaves what was read last, which grows old"""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.back = time.monotonic()  # when the last probe was back
        self.ms = 0.0
        self.host_side: HostSide | None = None
        self.active: tuple[int, int] | None = None
        self.active_seen = 0.0  # when that was looked at
        self.first, self.over = threading.Event(), threading.Event()
        self.start()

    def run(self) -> None:
        n, pause = 0, 0.0
        while not self.over.wait(pause):
            t0 = time.monotonic()
            fd = os.open(PROBE, os.O_WRONLY | os.O_CREAT, 0o644)
            os.pwrite(fd, b"w" * 4096, (n % 256) * 4096)
            os.fdatasync(fd)
            os.close(fd)
            self.host_side = read_mark(read(MARK)) or self.host_side
            seen, self.active = time.monotonic(), identity(ACTIVE)
            self.active_seen = seen
            self.back, n = time.monotonic(), n + 1
            self.ms = 1000 * (self.back - t0)
            self.first.set()
            pause = max(0.0, 1.0 - (self.back - t0))


class Owner(threading.Thread):
    """What becomes of the process that brought the emulator up, by the guard's stdin: `exited` is set at its end;
    `handed`, which state file is the guard's to stand by instead"""

    def __init__(self, pid: int) -> None:
        super().__init__(daemon=True)
        self.pid, self.exited = pid, threading.Event()
        self.handed: tuple[int, ...] | None = None
        self.handed_at = 0.0
        self.start()

    def run(self) -> None:
        said = sys.stdin.buffer.read().decode()
        if said.startswith(HANDED_OVER):
            self.handed_at = time.monotonic()
            self.handed = tuple(map(int, said.removeprefix(HANDED_OVER).split()))
        else:
            self.exited.set()

    def end(self) -> None:
        """SIGTERM, and until it is gone, OWNER_S at most"""
        if self.handed is not None or self.exited.is_set():
            return
        try:
            os.kill(self.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        self.exited.wait(OWNER_S)


def read(path: Path) -> str:
    try:
        return path.read_text()
    except OSError:
        return ""


def look_at(disk: DiskSide) -> Look:
    return Look(
        now=time.time(),
        probe_age_s=time.monotonic() - disk.back,
        available=facts.available_memory(),
        held=facts.held_memory(),
        limit=facts.limits()[1],
        host_side=disk.host_side,
    )


def lock_code() -> str:
    """This process's code held in memory, whatever becomes of the disk it came from: first what is executed, then as
    much of the read-only data beside it as a process may lock here. In words, how much."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    locked, asked = 0, 0
    maps = re.findall(r"^(\w+)-(\w+) (r-xp|r--p) \S+ \S+ [1-9]\d*", read(Path("/proc/self/maps")), re.M)
    for a, b, _ in sorted(maps, key=lambda m: m[2] != "r-xp"):
        size = int(b, 16) - int(a, 16)
        asked += size
        if libc.mlock(int(a, 16), size) == 0:
            locked += size
    return f"{locked >> 10} of its files' {asked >> 10} KiB locked in memory"


def describe(look: Look, disk: DiskSide) -> str:
    """a look's line in the log (LOG_HEAD)"""
    psi = [x.split()[1].split("=")[1] for x in read(Path("/proc/pressure/io")).splitlines() if x] or ["-", "-"]
    nodes = sum(1 for d in cgroup.NODES.iterdir() if d.is_dir()) if cgroup.NODES.is_dir() else 0
    side = f"{look.now - look.host_side.looked_at:.1f}" if look.host_side else "-"
    return (
        f"{look.now:.3f} | {look.probe_age_s:.2f} {disk.ms:.2f} | {' '.join(psi)} | {look.available / 2**30:.1f} | "
        f"{look.held / 2**30:.1f} | {side} | {nodes}"
    )


LOG_HEAD = (
    "# unix time | the disk's probe: s since the last was back, its ms | io pressure some avg10, full avg10 | "
    "the host's available GiB | the container's GiB held | s since the host's side looked | node cgroups"
)


def stand_by(disk: DiskSide, owner: Owner, log: TextIO) -> str | None:
    """A look a second, until there is a reason to end what is up (which it is), or no more to guard (None)"""
    looks = 0
    while not owner.exited.wait(1.0):
        if owner.handed is not None and disk.active_seen > owner.handed_at and disk.active != owner.handed:
            return None
        look = look_at(disk)
        log.write(describe(look, disk) + "\n")
        why = find_trouble(look)
        if (why or looks % D_STATE_EVERY == 0) and (waiting := Counter(facts.in_d_state())):
            log.write(
                f"{look.now:.3f} | in D state: "
                + ", ".join(f"{n} {name} at {at or '?'}" for (name, at), n in waiting.most_common())
                + "\n"
            )
        if why:
            return why
        looks += 1
    return None


def free_host() -> str:
    """The host's memory and CPUs given back, by what starts no program and reads no disk"""
    removed, left = cgroup.destroy()
    stored, more = storage.detach()
    return describe_removed({"node cgroups": removed, "storages": stored}, left + more)


def main() -> int:
    ap = argparse.ArgumentParser(prog="emulator.guard.watchdog", description="The guard of its parent's bring-up.")
    ap.add_argument("groups", nargs="*", help="the resctrl groups the bring-up makes")
    groups = ap.parse_args().groups
    pid = os.getppid()
    SHM.mkdir(exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    why_of(pid).unlink(missing_ok=True)  # an earlier one's of the same number
    disk = DiskSide()
    try:
        with open(log_of(pid), "w", buffering=1) as log:
            return guard(pid, groups, disk, log)
    finally:
        disk.over.set()


def guard(pid: int, groups: Sequence[str], disk: DiskSide, log: TextIO) -> int:
    """the guard of process pid's bring-up, from before anything is made until all is gone; its exit status"""
    locked, owner = lock_code(), Owner(pid)
    disk.first.wait(PROBE_LIMIT_S)
    look = look_at(disk)
    if why := find_trouble(look):
        print(why + (f"; it is started on the host by {HOST_SIDE}" if find_silence(look) else ""), flush=True)
        return 1
    log.write(f"# {time.strftime('%F %T')} the guard of process {pid}; {locked}\n{LOG_HEAD}\n")
    print("ready", flush=True)
    if why := stand_by(disk, owner, log):
        log.write(f"TRIGGER {time.strftime('%F %T')}: {why}\n")
        why_of(pid).write_text(why + "\n")
        log.write(f"  {free_host()}\n")
        owner.end()
    elif owner.handed is not None:
        log.write(f"# {time.strftime('%F %T')} what is up is down\n")
        return 0
    removed, left = take_down(groups, [])  # whatever the owner left: all of it, if it was killed
    log.write(f"# {time.strftime('%F %T')} the owner's end; {describe_removed(removed, left)}\n")
    if not left:  # the state file of an owner that was killed says otherwise
        ACTIVE.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
