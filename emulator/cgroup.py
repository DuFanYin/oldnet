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
from pathlib import Path

from emulator.config import BURNER_RE, CGROUP_RE, burner_cgroup
from emulator.host import CG, keyed

INIT = CG / "init"
NODES = CG / "nodes"
CONTROLLERS = ("cpu", "cpuset", "memory", "pids")


def _w(path, value):
    Path(path).write_text(f"{value}\n")


def procs(path):
    """the processes in the cgroup at path"""
    return [int(x) for x in (Path(path) / "cgroup.procs").read_text().split()]


def is_ready():
    return NODES.is_dir() and set(CONTROLLERS) <= set((NODES / "cgroup.subtree_control").read_text().split())


def _move_all(src, dst):
    for _ in range(5):          # processes come and go; repeat until src is empty
        pids = procs(src)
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


def settings(cluster):
    """[(cgroup, [(file, value)])]: each node's cgroup under nodes/ and what is written to it, in order: its CPUs (and
    its share of them in quota mode), its memory (and its storage's, whose pages are the cgroup's:
    emulator/storage.py), no swap, its processes at most. No memory.high: with no swap a node
    over memory.high cannot reclaim its anonymous memory and is throttled in mem_cgroup_handle_over_high for good
    instead of reaching memory.max. A swapless small machine gets OOM-killed, so only memory.max is set."""
    c = cluster["cpu"]
    stored = (cluster.get("storage") or {}).get("each", 0)
    out = []
    for n in cluster["nodes"]:
        values = [("cpuset.cpus", n["cpus"])]
        if c["mode"] == "quota":
            values.append(("cpu.max", f"{int(n['share'] * c['period_us'])} {c['period_us']}"))
        out.append((n["ns"], values + [("memory.max", n["memory"] + stored), ("memory.swap.max", 0),
                                       ("pids.max", 4096)]))
    return out


def burner_settings(cpu):
    """a burner's cgroup (nodes/burn<cpu>) and what is written to it: its CPU, cpu.idle 1 beside the nodes'"""
    return burner_cgroup(cpu), [("cpuset.cpus", cpu), ("cpu.idle", 1)]


def make(name, values):
    """nodes/<name>, made, values written to it in order"""
    d = NODES / name
    d.mkdir()
    for f, v in values:
        _w(d / f, v)
    return d


def create(cluster):
    for name, values in settings(cluster):
        make(name, values)


def burn_usage():
    """CPU time of the burners (usec), by CPU"""
    out = {}
    if NODES.is_dir():
        for d in NODES.iterdir():
            m = BURNER_RE.fullmatch(d.name)
            if m and d.is_dir():
                out[int(m.group(1))] = keyed(d / "cpu.stat").get("usage_usec", 0)
    return out


def burners():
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


def destroy():
    """Kill whatever runs in the nodes (only processes we started there) and the burners, and remove
    their cgroups; one that will not go (a process that does not die within 2 s) is left, and the others
    are removed all the same. Returns how many node cgroups there were and what could not be removed."""
    if not NODES.is_dir():
        return 0, []
    dirs = [d for d in NODES.iterdir() if d.is_dir() and CGROUP_RE.fullmatch(d.name)]

    def there(d):
        try:
            return procs(d)
        except OSError:
            return []
    for d in dirs:
        if there(d):
            try:
                _w(d / "cgroup.kill", 1)
            except OSError:
                pass
    left = []
    for d in dirs:
        for _ in range(200):
            if not there(d):
                break
            time.sleep(0.01)
        try:
            d.rmdir()
        except FileNotFoundError:
            pass
        except OSError as e:
            left.append(f"cgroup {d} ({e.strerror}; processes {there(d)})")
    return sum(1 for d in dirs if d.name.startswith("n")), left
