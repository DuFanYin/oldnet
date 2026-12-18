"""cgroups for the nodes, under the container's own cgroup.

Docker mounts the container's cgroup read-only with no controllers delegated.
init() remounts it read-write, moves the container's processes into a leaf
cgroup "init" (cgroup v2 allows no processes next to delegated controllers),
and delegates cpu, cpuset, memory and pids to "nodes", under which every node
gets "nodes/n<i>". `docker exec` must still work afterwards; init_test() checks
that with a dead-man switch before anything relies on it.
"""
import os
import re
import subprocess
import time
from pathlib import Path

from emulator.stats import keyed

CG = Path("/sys/fs/cgroup")
INIT = CG / "init"
NODES = CG / "nodes"
CONTROLLERS = ("cpu", "cpuset", "memory", "pids")


def _w(path, value):
    Path(path).write_text(f"{value}\n")


def _procs(path):
    return [int(x) for x in (Path(path) / "cgroup.procs").read_text().split()]


def is_ready():
    return NODES.is_dir() and set(CONTROLLERS) <= set((NODES / "cgroup.subtree_control").read_text().split())


def limits():
    """The container's allowed CPUs and memory (bytes, None when unlimited)."""
    cpus = (CG / "cpuset.cpus.effective").read_text().strip()
    mem = (CG / "memory.max").read_text().strip()
    return cpus, None if mem == "max" else int(mem)


def _move_all(src, dst):
    for _ in range(5):          # processes come and go; repeat until src is empty
        pids = _procs(src)
        if not pids:
            return
        for pid in pids:
            try:
                _w(Path(dst) / "cgroup.procs", pid)
            except (ProcessLookupError, OSError):
                pass


def init():
    if is_ready():
        return
    if not os.access(CG / "cgroup.procs", os.W_OK):
        subprocess.run(["mount", "-o", "remount,rw", str(CG)], check=True)
    INIT.mkdir(exist_ok=True)
    _move_all(CG, INIT)
    _w(CG / "cgroup.subtree_control", " ".join("+" + c for c in CONTROLLERS))
    NODES.mkdir(exist_ok=True)
    _w(NODES / "cgroup.subtree_control", " ".join("+" + c for c in CONTROLLERS))


def undo():
    """Put the container's cgroup back the way docker made it (no nodes may exist)."""
    if NODES.is_dir():
        for d in NODES.iterdir():
            if d.is_dir():
                raise RuntimeError(f"{d} still exists; run `uv run -m emulator down` first")
        _w(NODES / "cgroup.subtree_control", " ".join("-" + c for c in CONTROLLERS))
        NODES.rmdir()
    _w(CG / "cgroup.subtree_control", " ".join("-" + c for c in CONTROLLERS))
    if INIT.is_dir():
        _move_all(INIT, CG)
        INIT.rmdir()


def init_test(marker, wait_s):
    """init(), then keep it only if a new `docker exec` manages to create marker within wait_s."""
    try:
        marker.unlink()
    except FileNotFoundError:
        pass
    init()
    print(f"cgroup delegation on; waiting {wait_s} s for {marker}", flush=True)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if marker.exists():
            print("docker exec still works: keeping it", flush=True)
            marker.unlink()
            return True
        time.sleep(0.5)
    undo()
    print("no marker: delegation undone", flush=True)
    return False


def create(cluster):
    c = cluster["cpu"]
    for n in cluster["nodes"]:
        d = NODES / n["ns"]
        d.mkdir()
        _w(d / "cpuset.cpus", n["cpus"])
        if c["mode"] == "quota":
            _w(d / "cpu.max", f"{int(n['share'] * c['period_us'])} {c['period_us']}")
        # No memory.high: with no swap a node over memory.high cannot reclaim its anonymous
        # memory and is throttled in mem_cgroup_handle_over_high for good instead of reaching
        # memory.max. A swapless small machine gets OOM-killed, so only memory.max is set.
        _w(d / "memory.max", n["memory"])
        _w(d / "memory.swap.max", 0)
        _w(d / "pids.max", 4096)


def burners_on(cpus, launch_exe, burn_exe, wait=2.0):
    """A burner (burn.c) on each of cpus, each in nodes/burn<cpu>: cpu.idle 1 beside the nodes' cgroups, so
    that a node takes the thread from it at once and it gets no share against them (in the container's
    own cgroup it got half a thread against them). It keeps the core from clocking down while the nodes
    on it sleep through their padding. Each starts in its cgroup (launch -c moves itself there and execs
    burn, so that no burner ever runs elsewhere) and sets SCHED_IDLE and its CPU itself before it spins.
    Returns their processes once every one is in its cgroup and running (RuntimeError otherwise)."""
    procs = {}
    for c in cpus:
        d = NODES / f"burn{c}"
        d.mkdir()
        _w(d / "cpuset.cpus", c)
        _w(d / "cpu.idle", 1)
        procs[c] = subprocess.Popen([str(launch_exe), "-c", str(d), "--", str(burn_exe), str(c)],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    start_new_session=True)
    end = time.monotonic() + wait
    waiting = set(procs)
    while waiting and time.monotonic() < end:
        waiting = {c for c in waiting if procs[c].poll() is None and procs[c].pid not in _procs(NODES / f"burn{c}")}
        time.sleep(0.01)
    time.sleep(0.05)            # one that could not set SCHED_IDLE or its CPU ends at once
    bad = sorted(waiting | {c for c, p in procs.items() if p.poll() is not None})
    if bad:
        raise RuntimeError(f"burners on CPUs {bad} did not start in their cgroups")
    return list(procs.values())


def burn_usage():
    """CPU time of the burners (usec), by CPU"""
    out = {}
    if NODES.is_dir():
        for d in NODES.iterdir():
            m = re.fullmatch(r"burn(\d+)", d.name)
            if m and d.is_dir():
                out[int(m.group(1))] = keyed(d / "cpu.stat").get("usage_usec", 0)
    return out


def burners():
    """{cpu: pids} of the burners' cgroups there are"""
    out = {}
    if NODES.is_dir():
        for d in NODES.iterdir():
            m = re.fullmatch(r"burn(\d+)", d.name)
            if m and d.is_dir():
                try:
                    out[int(m.group(1))] = _procs(d)
                except OSError:
                    out[int(m.group(1))] = []
    return out


def destroy():
    """Kill whatever runs in the nodes (only processes we started there) and the burners, and remove
    their cgroups; one that will not go (a process that does not die within 2 s) is left, and the others
    are removed all the same. Returns how many node cgroups there were and what could not be removed."""
    if not NODES.is_dir():
        return 0, []
    dirs = [d for d in NODES.iterdir() if d.is_dir() and re.fullmatch(r"n\d+|burn\d+", d.name)]

    def procs(d):
        try:
            return _procs(d)
        except OSError:
            return []
    for d in dirs:
        if procs(d):
            try:
                _w(d / "cgroup.kill", 1)
            except OSError:
                pass
    left = []
    for d in dirs:
        for _ in range(200):
            if not procs(d):
                break
            time.sleep(0.01)
        try:
            d.rmdir()
        except FileNotFoundError:
            pass
        except OSError as e:
            left.append(f"cgroup {d} ({e.strerror}; processes {procs(d)})")
    return sum(1 for d in dirs if d.name.startswith("n")), left
