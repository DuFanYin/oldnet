"""cgroups for the nodes, under the container's own cgroup.

Docker mounts the container's cgroup read-only with no controllers delegated.
init() remounts it read-write, moves the container's processes into a leaf
cgroup "init" (cgroup v2 allows no processes next to delegated controllers),
and delegates cpu, cpuset, memory and pids to "nodes", under which every node
gets "nodes/n<i>". `docker exec` must still work afterwards; init_test() checks
that with a dead-man switch before anything relies on it.
"""

import os
import subprocess
import time
from collections.abc import Collection
from itertools import batched
from pathlib import Path

from emulator.cluster.cluster import Cluster
from emulator.cluster.names import BURNER_RE, CGROUP_RE, burner_cgroup
from emulator.host.facts import CG, keyed
from emulator.kernel import AT_ONCE

INIT = CG / "init"
NODES = CG / "nodes"
CONTROLLERS = ("cpu", "cpuset", "memory", "pids")


type Settings = list[tuple[str, object]]  # a cgroup's files, and what is written into each


def _w(path: Path, value: object) -> None:
    Path(path).write_text(f"{value}\n")


def procs(path: Path) -> list[int]:
    """the processes in the cgroup at path"""
    return [int(x) for x in (Path(path) / "cgroup.procs").read_text().split()]


def is_ready() -> bool:
    return NODES.is_dir() and set(CONTROLLERS) <= set((NODES / "cgroup.subtree_control").read_text().split())


def _move_all(src: Path, dst: Path) -> None:
    for _ in range(5):  # processes come and go; repeat until src is empty
        pids = procs(src)
        if not pids:
            return
        for pid in pids:
            try:
                _w(Path(dst) / "cgroup.procs", pid)
            except OSError:
                pass


def init() -> None:
    if is_ready():
        return
    if not os.access(CG / "cgroup.procs", os.W_OK):
        subprocess.run(["mount", "-o", "remount,rw", str(CG)], check=True)
    INIT.mkdir(exist_ok=True)
    _move_all(CG, INIT)
    _w(CG / "cgroup.subtree_control", " ".join("+" + c for c in CONTROLLERS))
    NODES.mkdir(exist_ok=True)
    _w(NODES / "cgroup.subtree_control", " ".join("+" + c for c in CONTROLLERS))


def undo() -> None:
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


def init_test(marker: Path, wait_s: float) -> bool:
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


def settings(cluster: Cluster) -> list[tuple[str, Settings]]:
    """[(cgroup, [(file, value)])]: each node's cgroup under nodes/ and what is written to it, in order: its CPUs (and
    its share of them in quota mode), its memory and its storage's (whose pages are the cgroup's: storage.py), no swap,
    its processes at most. No memory.high: with no swap a node over it would be throttled for good, where a small
    machine is OOM-killed."""
    stored = cluster.storage.each if cluster.storage else 0
    out = []
    for n in cluster.nodes:
        values: Settings = [("cpuset.cpus", n.cpus)]
        if cluster.cpu.mode == "quota":
            values.append(("cpu.max", f"{int(n.share * cluster.cpu.period_us)} {cluster.cpu.period_us}"))
        out.append((n.ns, values + [("memory.max", n.memory + stored), ("memory.swap.max", 0), ("pids.max", 4096)]))
    return out


def burner_settings(cpu: int) -> tuple[str, Settings]:
    """a burner's cgroup (nodes/burn<cpu>) and what is written to it: its CPU, cpu.idle 1 beside the nodes'"""
    return burner_cgroup(cpu), [("cpuset.cpus", cpu), ("cpu.idle", 1)]


def make(name: str, values: Settings) -> Path:
    """nodes/<name>, made, values written to it in order"""
    d = NODES / name
    d.mkdir()
    for f, v in values:
        _w(d / f, v)
    return d


def create(cluster: Cluster) -> None:
    for name, values in settings(cluster):
        make(name, values)


def burn_usage() -> dict[int, int]:
    """CPU time of the burners (usec), by CPU"""
    out = {}
    if NODES.is_dir():
        for d in NODES.iterdir():
            m = BURNER_RE.fullmatch(d.name)
            if m and d.is_dir():
                out[int(m.group(1))] = keyed(d / "cpu.stat").get("usage_usec", 0)
    return out


def burners() -> dict[int, list[int]]:
    """{cpu: pids} of the burners' cgroups there are"""
    out = {}
    if NODES.is_dir():
        for d in NODES.iterdir():
            m = BURNER_RE.fullmatch(d.name)
            if m and d.is_dir():
                try:
                    out[int(m.group(1))] = procs(d)
                except OSError:
                    out[int(m.group(1))] = []
    return out


def wait_empty(dirs: Collection[Path], seconds: float) -> bool:
    """until none of the cgroups has a process, at most so long; whether that is so"""
    end = time.monotonic() + seconds
    while any(there(d) for d in dirs):
        if time.monotonic() > end:
            return False
        time.sleep(0.01)
    return True


def there(d: Path) -> list[int]:
    try:
        return procs(d)
    except OSError:
        return []


def destroy() -> tuple[int, list[str]]:
    """Kill whatever runs in the nodes and the burners, AT_ONCE at a time, and remove their cgroups. A cgroup with a
    process that does not die within 2 s is left, and the others are removed all the same; once there is one, the rest
    are killed with no wait between, for the host is in trouble already. Returns how many node cgroups there were and
    what could not be removed."""
    if not NODES.is_dir():
        return 0, []
    dirs = [d for d in NODES.iterdir() if d.is_dir() and CGROUP_RE.fullmatch(d.name)]
    dying = True
    for some in batched(dirs, AT_ONCE, strict=False):
        for d in some:
            if there(d):
                try:
                    _w(d / "cgroup.kill", 1)
                except OSError:
                    pass
        dying = dying and wait_empty(some, 2.0)
    wait_empty(dirs, 2.0)
    left = []
    for d in dirs:
        try:
            d.rmdir()
        except FileNotFoundError:
            pass
        except OSError as e:
            left.append(f"cgroup {d} ({e.strerror}; processes {there(d)})")
    return sum(1 for d in dirs if d.name.startswith("n")), left
