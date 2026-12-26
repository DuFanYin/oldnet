"""The emulator's watchdog: python -m emulator.watch, started by emulated() (its parent, the run it watches) before
anything is made, in the container, as root. It ends what the emulator made when the host is in trouble, by itself:
the run it watches may be stuck in the very trouble.

It looks, once a second, at two things the emulator does not make safe by construction:
- the disk the repository is on, which the host shares with others: a thread writes 4 KB to PROBE and syncs it; a
  probe not back for LIMIT s is that disk frozen, whoever froze it;
- STOP, a file the host's side makes (emulator/host_watch.py) while another container of the host is unhealthy.
Either ends the run: every process in the emulator's cgroups killed and the cgroups removed, the nodes' storages
unmounted, the namespaces removed (cgroupfs, tmpfs and netlink: none of it waits for a disk), then SIGTERM to the
parent, which takes down what is left when it can (its state file, the storages' directories) and finds why in
TRIGGERED. The node's memory, its storage and the container's memory are the kernel's to hold (emulator/cgroup.py,
emulator/storage.py, launch.c): not looked at here.

Its life is its stdin's: at the end of it (the parent closed it going down, or was killed) it takes down whatever of
the emulator's is still there (and with nothing left, the file that says something is up), and ends. It prints
"ready" once its first probe is back and there is no STOP, or why not. Its memory is locked, what it writes goes to
SHM (memory), and it imports what it needs before it says ready.
"""
import ctypes
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from emulator import ACTIVE, STATE, cgroup, netns, storage

SHM = Path("/dev/shm/oldnet-watch")
STOP = SHM / "STOP"
PROBE = STATE / ".watch-probe"
LIMIT = 10.0            # s a probe may be out
MCL_CURRENT_FUTURE = 3


def why_of(parent):
    """where the watchdog of the run `parent` says why it ended it"""
    return SHM / f"TRIGGERED-{parent}"


def prober(state):
    buf, n = b"w" * 4096, 0
    while True:
        t0 = time.monotonic()
        fd = os.open(PROBE, os.O_WRONLY | os.O_CREAT, 0o644)
        os.pwrite(fd, buf, (n % 256) * 4096)
        os.fdatasync(fd)
        os.close(fd)
        t1 = time.monotonic()
        state["ok"], state["ms"], n = t1, 1000 * (t1 - t0), n + 1
        time.sleep(max(0.0, 1.0 - (t1 - t0)))


def take_down():
    """everything of the emulator's that is there, by what needs no disk; what was removed and what could not be"""
    gone, left = cgroup.destroy()
    stored = storage.mounted()
    for t in stored:
        if subprocess.run(["umount", "-l", t], capture_output=True, process_group=0).returncode:
            left.append(f"storage {t}")
    spaces, more = netns.down()
    left += more
    return f"{gone} node cgroups, {len(stored)} storages, {spaces} namespaces" + (f"; left: {left}" if left else "")


def read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def main():
    parent = os.getppid()
    SHM.mkdir(exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    why_of(parent).unlink(missing_ok=True)      # an earlier run's of the same number
    log = open(SHM / f"watch-{parent}.log", "a", buffering=1)
    ctypes.CDLL(None, use_errno=True).mlockall(MCL_CURRENT_FUTURE)
    state = {"ok": None, "ms": 0.0}
    ended = threading.Event()
    threading.Thread(target=prober, args=(state,), daemon=True).start()
    threading.Thread(target=lambda: (sys.stdin.buffer.read(), ended.set()), daemon=True).start()
    t0 = time.monotonic()
    while state["ok"] is None and time.monotonic() - t0 < LIMIT:
        time.sleep(0.01)
    stop = read(STOP).strip()
    if state["ok"] is None or stop:
        print(f"the first probe of {PROBE} is not back after {LIMIT:g} s" if state["ok"] is None else f"STOP: {stop}",
              flush=True)
        return 1
    log.write(f"# {time.strftime('%F %T')} watching for {parent}; probe {PROBE}, limit {LIMIT:g} s\n"
              f"# unix time | the probe: s since the last back, its ms | io pressure some avg10, full avg10 | the "
              f"container GiB | node cgroups\n")
    print("ready", flush=True)
    why = None
    while not ended.wait(1.0):
        age = time.monotonic() - state["ok"]
        psi = [x.split()[1].split("=")[1] for x in read("/proc/pressure/io").splitlines() if x] or ["-", "-"]
        mem = int(read(cgroup.CG / "memory.current") or 0) / 2**30
        nodes = sum(1 for d in cgroup.NODES.iterdir() if d.is_dir()) if cgroup.NODES.is_dir() else 0
        log.write(f"{time.time():.3f} | {age:.2f} {state['ms']:.2f} | {' '.join(psi)} | {mem:.1f} | {nodes}\n")
        stop = read(STOP).strip()
        why = (f"the probe of {PROBE} has not come back for {age:.1f} s" if age > LIMIT else
               f"STOP: {stop}" if stop else None)
        if why:
            break
    if why:
        log.write(f"TRIGGER {time.strftime('%F %T')}: {why}\n")
        why_of(parent).write_text(why + "\n")
        log.write(f"  removed {take_down()}\n")
        try:
            if not ended.is_set():
                os.kill(parent, signal.SIGTERM)
        except ProcessLookupError:
            pass
        ended.wait(120)
    removed = take_down()       # the parent's end: whatever it left (all of it, if it was killed)
    log.write(f"# {time.strftime('%F %T')} the run's end; then removed {removed}\n")
    if "left" not in removed:   # nothing of the emulator's is up: the state file of a parent killed says otherwise
        ACTIVE.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
