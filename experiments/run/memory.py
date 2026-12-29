"""The memory of a run's nodes while the requests run: watched (MemoryWatch), and the report's lines of it."""

import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from emulator.host.facts import keyed, pressure_full_us, proc_status
from experiments.run import MIB, stage_of

if TYPE_CHECKING:
    from experiments.run.run import Run

MEM_COLUMNS = ("hwm", "rss", "anon", "sock", "kernel", "at_one_look", "file", "dirty")


class MemoryWatch:
    """Each node process's memory while its block runs, looked at every interval s: its peak resident memory (VmHWM,
    reset as the block begins; one restarted meanwhile is not reset, so its peak holds its shard's read), what is
    resident, and, emulated, its cgroup's anonymous, socket and kernel memory and their sum at one look, which is what
    the device's memory has to hold. At the end, also the cgroup's peak since it was made, how often it reached
    memory.max and how long it stalled on memory. A look that differs by a quarter MiB is a row of mem.tsv."""

    def __init__(self, run: Run, interval: float = 0.5) -> None:
        self.run, self.interval = run, interval
        self.max_memory: dict[tuple[int, int], list[int]] = {}  # (node, pid) -> MEM_COLUMNS' most
        self.cg_peak: dict[int, int] = {}  # node -> its cgroup's memory.peak at the end
        # node -> (memory.events max, memory.pressure full total in us) at the end
        self.cg_stall: dict[int, tuple[int, int]] = {}
        # (node, pid) -> rss at the first sample (once ready: the shard loaded)
        self.first: dict[tuple[int, int], int] = {}
        self.reset_pids: set[int] = set()
        self.last: dict[tuple[int, int], list[int]] = {}
        self.t0 = time.time()
        self.out = open(run.dir / "mem.tsv", "w")
        self.out.write("t\tnode\tpid\thwm_mib\trss_mib\tanon_mib\tsock_mib\tkernel_mib\tfile_mib\tdirty_mib\n")
        self._stop = threading.Event()

    def reset(self) -> None:
        for p in self.run.nodes.values():
            try:
                Path(f"/proc/{p.pid}/clear_refs").write_text("5")
                self.reset_pids.add(p.pid)
            except OSError:
                pass

    def sample(self) -> None:
        t = time.time() - self.t0
        for i, p in list(self.run.nodes.items()):
            if p.poll() is not None:
                continue
            ps = proc_status(p.pid)
            if ps is None:
                continue
            cg = self.run.launcher.cgroup(i)
            cm = keyed(cg / "memory.stat") if cg else {}
            v = [ps[0], ps[1], *(cm.get(k, 0) for k in ("anon", "sock", "kernel"))]
            v.append(sum(v[2:5]))
            v += [cm.get(k, 0) for k in ("file", "file_dirty")]
            key = (i, p.pid)
            self.first.setdefault(key, ps[1])
            m = self.max_memory.setdefault(key, [0] * len(v))
            for k in range(len(v)):
                m[k] = max(m[k], v[k])
            old = self.last.get(key)
            if old is None or max(abs(a - b) for a, b in zip(v, old, strict=True)) >= MIB // 4:
                self.last[key] = v
                self.out.write(f"{t:.2f}\t{i}\t{p.pid}\t" + "\t".join(f"{x / MIB:.2f}" for x in v[:5] + v[6:]) + "\n")

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample()

    def __enter__(self) -> MemoryWatch:
        self.reset()
        self.sample()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._th.join()
        self.sample()
        self.out.close()
        for i in self.run.nodes:
            cg = self.run.launcher.cgroup(i)
            if not cg:
                continue
            try:
                self.cg_peak[i] = int((cg / "memory.peak").read_text())
            except OSError, ValueError:
                continue
            full = pressure_full_us(cg / "memory.pressure")
            if full is not None:
                self.cg_stall[i] = (keyed(cg / "memory.events").get("max", 0), full)

    def state(self) -> dict[str, Any]:
        """what memory_lines() needs, as JSON takes it (lists in the order things were seen)"""
        return {
            "most": [[i, pid, v] for (i, pid), v in self.max_memory.items()],
            "first": [[i, pid, v] for (i, pid), v in self.first.items()],
            "reset": sorted(self.reset_pids),
            "cg_peak": [[i, v] for i, v in self.cg_peak.items()],
            "cg_stall": [[i, *v] for i, v in self.cg_stall.items()],
            "cgroups": any(self.run.launcher.cgroup(i) for i in self.run.nodes),
            "storage": self.run.launcher.storage_each(),
        }


def memory_lines(state: dict[str, Any], stages: int, P: int, budget: list[dict[str, float]] | None = None) -> list[str]:
    """the summary's memory lines from a MemoryWatch's state: the most of every node reset when all were
    ready, the stage it is in, and the processes started during the run; with a budget (stage_bytes_of()), the
    node nearest its stage's: what it held at one look against the budget's running, the cgroup's peak
    against its peak and, where the storage's pages are the cgroup's, the storage's size"""
    out = []
    max_memory = {(i, pid): v for i, pid, v in state["most"]}
    first = {(i, pid): v for i, pid, v in state["first"]}
    reset = set(state["reset"])
    ready = {k: v for k, v in max_memory.items() if k[1] in reset}
    if ready:
        names = (
            "process peak",
            "resident",
            "anonymous",
            "socket buffers",
            "kernel",
            "anonymous + socket + kernel at one look",
        )
        for k, name in enumerate(names):
            if k >= 2 and not any(v[k] for v in ready.values()):
                continue
            (i, _), v = max(ready.items(), key=lambda e: e[1][k])
            xs = sorted(x[k] for x in ready.values())
            out.append(
                f"  memory, {name}: the most {v[k] / MIB:.1f} MiB (node {i}, stage {stage_of(i, stages, P)}), "
                f"median {xs[len(xs) // 2] / MIB:.1f}"
            )
        loaded = sorted(first[k] for k in ready)
        out.append(
            f"  memory once loaded (resident at the first look): {loaded[0] / MIB:.1f}-{loaded[-1] / MIB:.1f} MiB"
        )
    peaks = {i: v for i, v in state["cg_peak"] if v}
    if peaks:
        i, v = max(peaks.items(), key=lambda e: e[1])
        out.append(
            f"  memory, the cgroup's peak since it was made (the shard's read included): the most "
            f"{v / MIB:.1f} MiB (node {i}, stage {stage_of(i, stages, P)})"
        )
    stall = {i: (n, us) for i, n, us in state["cg_stall"]}
    if stall:
        i, v = max(stall.items(), key=lambda e: e[1][1])
        at_max = sum(1 for x in stall.values() if x[0])
        over = sum(1 for x in stall.values() if x[1] >= 1000000)
        out.append(
            f"  memory, cgroups that reached memory.max: {at_max} of {len(stall)} "
            f"(the most {max(x[0] for x in stall.values())} times); stalled on memory "
            f"(memory.pressure, full, since made): the most {v[1] / 1e6:.1f} s (node {i}, stage "
            f"{stage_of(i, stages, P)}), {over} nodes 1 s or more"
        )
    if budget and ready and state["cgroups"]:

        def min_margin(items: Iterable[tuple[int, int]], name: str, besides: int = 0) -> str:
            (i, have), b = min(
                ((e, budget[stage_of(e[0], stages, P)][name] + besides) for e in items), key=lambda x: x[1] - x[0][1]
            )
            return (
                f"{(b - have) / MIB:.1f} MiB (node {i}, stage {stage_of(i, stages, P)}: {have / MIB:.1f} of "
                f"{b / MIB:.1f})"
            )

        line = (
            f"  memory against the budget (budget.txt), the least margin: anonymous + socket + kernel at one "
            f"look against running, {min_margin([(i, v[5]) for (i, _), v in ready.items()], 'running')}"
        )
        if peaks:
            # 0: no page of a storage is counted in the cgroup.
            stored = state.get("storage", 0)
            also = f" and its storage, whose pages are the cgroup's ({stored / MIB:g} MiB at the most)"
            line += (
                f"; the cgroup's peak against the peak{also if stored else ''}, "
                f"{min_margin(list(peaks.items()), 'peak', stored)}"
            )
        out.append(line)
    for (i, pid), v in sorted(max_memory.items()):
        if pid not in reset:
            cg = f", anonymous {v[2] / MIB:.1f}, socket {v[3] / MIB:.1f}" if state["cgroups"] else ""
            out.append(
                f"  memory of node {i} started during the run (pid {pid}, its shard's read included): "
                f"peak {v[0] / MIB:.1f} MiB{cg}"
            )
    return out
