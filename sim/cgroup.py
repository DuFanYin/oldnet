"""cgroups for the nodes, under the swarm container's own cgroup.

Docker mounts the container's cgroup read-only with no controllers delegated.
init() remounts it read-write, moves the container's processes into a leaf
cgroup "init" (cgroup v2 allows no processes next to delegated controllers),
and delegates cpu, cpuset, memory and pids to "swarm", under which every node
gets "swarm/n<i>". `docker exec` must still work afterwards; init_test() checks
that with a dead-man switch before anything relies on it.
"""
import os
import re
import subprocess
import time
from pathlib import Path

CG = Path("/sys/fs/cgroup")
INIT = CG / "init"
SWARM = CG / "swarm"
CONTROLLERS = ("cpu", "cpuset", "memory", "pids")


def _w(path, value):
    Path(path).write_text(f"{value}\n")


def _procs(path):
    return [int(x) for x in (Path(path) / "cgroup.procs").read_text().split()]


def is_ready():
    return SWARM.is_dir() and set(CONTROLLERS) <= set((SWARM / "cgroup.subtree_control").read_text().split())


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
    SWARM.mkdir(exist_ok=True)
    _w(SWARM / "cgroup.subtree_control", " ".join("+" + c for c in CONTROLLERS))


def undo():
    """Put the container's cgroup back the way docker made it (no nodes may exist)."""
    if SWARM.is_dir():
        for d in SWARM.iterdir():
            if d.is_dir():
                raise RuntimeError(f"{d} still exists; run `uv run -m sim down` first")
        _w(SWARM / "cgroup.subtree_control", " ".join("-" + c for c in CONTROLLERS))
        SWARM.rmdir()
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
        d = SWARM / n["ns"]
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


def destroy():
    """Kill whatever runs in the nodes (only processes we started there) and remove their cgroups."""
    if not SWARM.is_dir():
        return 0
    dirs = [d for d in SWARM.iterdir() if d.is_dir() and re.fullmatch(r"n\d+", d.name)]
    for d in dirs:
        if _procs(d):
            _w(d / "cgroup.kill", 1)
    for d in dirs:
        for _ in range(200):
            if not _procs(d):
                break
            time.sleep(0.01)
        d.rmdir()
    return len(dirs)
