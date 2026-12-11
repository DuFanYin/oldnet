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


def create(topo):
    c = topo["cpu"]
    for n in topo["nodes"]:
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


def burners_on(cpus, exe):
    """A burner (burn.c) on each of cpus, each in nodes/burn<cpu>: cpu.idle 1 beside the nodes' cgroups, so
    that a node takes the thread from it at once and it gets no share against them (in the container's
    own cgroup it got half a thread against them). It keeps the core from clocking down while the nodes
    on it sleep through their padding."""
    for c in cpus:
        d = NODES / f"burn{c}"
        d.mkdir()
        _w(d / "cpuset.cpus", c)
        _w(d / "cpu.idle", 1)

        def idle(c=c):
            os.sched_setaffinity(0, {c})
            os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
        p = subprocess.Popen([str(exe)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True, preexec_fn=idle)
        _w(d / "cgroup.procs", p.pid)


def burn_usage():
    """CPU time of the burners (usec), by CPU"""
    out = {}
    if NODES.is_dir():
        for d in NODES.iterdir():
            m = re.fullmatch(r"burn(\d+)", d.name)
            if m and d.is_dir():
                for line in (d / "cpu.stat").read_text().splitlines():
                    k, v = line.split()
                    if k == "usage_usec":
                        out[int(m.group(1))] = int(v)
    return out


def destroy():
    """Kill whatever runs in the nodes (only processes we started there) and the burners, and remove
    their cgroups. Returns how many node cgroups there were."""
    if not NODES.is_dir():
        return 0
    dirs = [d for d in NODES.iterdir() if d.is_dir() and re.fullmatch(r"n\d+|burn\d+", d.name)]
    for d in dirs:
        if _procs(d):
            _w(d / "cgroup.kill", 1)
    for d in dirs:
        for _ in range(200):
            if not _procs(d):
                break
            time.sleep(0.01)
        d.rmdir()
    return sum(1 for d in dirs if d.name.startswith("n"))
