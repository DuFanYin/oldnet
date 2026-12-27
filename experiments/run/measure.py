"""What a run measures besides the tokens: each node's memory while the requests run (MemoryWatch, and its state as
seen.json keeps it), and what a node's lines say (experiments.line's Lines of its log: counts_of, counts_time,
shards_loaded)."""
import re
import threading
import time
from pathlib import Path

from emulator.host import keyed, pressure_full_us, proc_status
from experiments.run import MIB, stage_of

MEM_COLUMNS = ("hwm", "rss", "anon", "sock", "kernel", "at_one_look", "file", "dirty")


class MemoryWatch:
    """Each node process's memory while the requests run, every interval s: its peak resident
    memory (VmHWM; reset when every node is ready, with /proc/<pid>/clear_refs), what is resident now,
    and, emulated, its cgroup's anonymous, socket and kernel memory, and their sum at one look (what
    the device's memory has to hold; the model's pages are the host's ramdisk's, not the node's), and
    at the end the cgroup's own peak since it was made (its shard's read included), how often it
    reached memory.max and how long its tasks stalled on memory (memory.events, memory.pressure's full
    total). A process started during the run (a restart) is not reset: its peak holds its shard's read.
    Rows go to mem.tsv (with the cgroup's file pages, and the dirty among them) when something moved
    by a quarter MiB. state() is what memory_lines() needs."""

    def __init__(self, run, interval=0.5):
        self.run, self.interval = run, interval
        self.most = {}          # (node, pid) -> MEM_COLUMNS' most
        self.cg_peak = {}       # node -> its cgroup's memory.peak at the end
        self.cg_stall = {}      # node -> (memory.events max, memory.pressure full total in us) at the end
        self.first = {}         # (node, pid) -> rss at the first sample (once ready: the shard loaded)
        self.reset_pids = set()
        self.last = {}
        self.t0 = time.time()
        self.out = open(run.dir / "mem.tsv", "w")
        self.out.write("t\tnode\tpid\thwm_mib\trss_mib\tanon_mib\tsock_mib\tkernel_mib\tfile_mib\tdirty_mib\n")
        self._stop = threading.Event()

    def reset(self):
        for p in self.run.nodes.values():
            try:
                Path(f"/proc/{p.pid}/clear_refs").write_text("5")
                self.reset_pids.add(p.pid)
            except OSError:
                pass

    def sample(self):
        t = time.time() - self.t0
        for i, p in list(self.run.nodes.items()):
            if p.poll() is not None:
                continue
            ps = proc_status(p.pid)
            if ps is None:
                continue
            cg = self.run.place.cgroup(i)
            cm = keyed(cg / "memory.stat") if cg else {}
            v = [ps[0], ps[1], *(cm.get(k, 0) for k in ("anon", "sock", "kernel"))]
            v.append(sum(v[2:5]))
            v += [cm.get(k, 0) for k in ("file", "file_dirty")]
            key = (i, p.pid)
            self.first.setdefault(key, ps[1])
            m = self.most.setdefault(key, [0] * len(v))
            for k in range(len(v)):
                m[k] = max(m[k], v[k])
            old = self.last.get(key)
            if old is None or max(abs(a - b) for a, b in zip(v, old, strict=True)) >= MIB // 4:
                self.last[key] = v
                self.out.write(f"{t:.2f}\t{i}\t{p.pid}\t" + "\t".join(f"{x / MIB:.2f}" for x in v[:5] + v[6:]) + "\n")

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.reset()
        self.sample()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join()
        self.sample()
        self.out.close()
        for i in self.run.nodes:
            cg = self.run.place.cgroup(i)
            if not cg:
                continue
            try:
                self.cg_peak[i] = int((cg / "memory.peak").read_text())
            except (OSError, ValueError):
                continue
            full = pressure_full_us(cg / "memory.pressure")
            if full is not None:
                self.cg_stall[i] = (keyed(cg / "memory.events").get("max", 0), full)
        return False

    def state(self):
        """what memory_lines() needs, as JSON takes it (lists in the order things were seen)"""
        return {"most": [[i, pid, v] for (i, pid), v in self.most.items()],
                "first": [[i, pid, v] for (i, pid), v in self.first.items()],
                "reset": sorted(self.reset_pids),
                "cg_peak": [[i, v] for i, v in self.cg_peak.items()],
                "cg_stall": [[i, *v] for i, v in self.cg_stall.items()],
                "cgroups": any(self.run.place.cgroup(i) for i in self.run.nodes)}


def budget_of(text):
    """{stage: (running, loading, peak) in MiB} from model-info --budget's lines (planning/budget.h), each by the
    name its header gives its column, the parts in brackets aside: a budget of any version the same"""
    names, out = None, {}
    for line in text.splitlines():
        if line.startswith("# stage "):
            names = [t.split("(")[0] for t in line[2:].split(";")[0].split() if not t.startswith(("(", "+"))]
            continue
        f = [t for t in line.split() if not (t.startswith("(") or t.endswith(")"))]
        if names and len(f) > len(names) and f[0] == "stage":
            v = dict(zip(names, f[1:], strict=False))
            out[int(v["stage"])] = (float(v["running"]), float(v["loading"]), float(v["peak"]))
    return out


LOGS = re.compile(r"^layout .*\bn_ctx (\d+)|a longest request's logs (\d+\.\d+)", re.M)


def logged_of(text):
    """by model-info --budget's lines, what a node's storage takes of a token of a request at most, MiB: the logs of a
    longest request, of n_ctx tokens, on the node whose storage they fill the most, a token's share"""
    found = LOGS.findall(text)
    n_ctx, logs = [int(n) for n, _ in found if n], [float(gb) for _, gb in found if gb]
    return max(logs) * 1e9 / MIB / n_ctx[0]


NUMBERS = re.compile(r"^numbers: (failure_timeout_ms|poll_ms) (\d+)", re.M)


def let_go_in(text):
    """by model-info --budget's lines, the device's seconds from a request's end, or the last fault's, in which every
    node lets go of it, as the simulation's oracle has it (simulator/run.cpp): two failure timeouts and four polls (the
    nodes tell each other; one stopped or cut off, once it is reached again). None if they do not
    say"""
    n = {name: float(v) / 1e3 for name, v in NUMBERS.findall(text)}
    return 2 * n["failure_timeout_ms"] + 4 * n["poll_ms"] if len(n) == 2 else None


def memory_lines(state, stages, P, budget=None):
    """the summary's memory lines from a MemoryWatch's state: the most of every node reset when all were
    ready, the stage it is in, and the processes started during the run; with a budget (budget_of()), the
    node nearest its stage's: what it held at one look against the budget's running, the cgroup's peak
    against its peak"""
    out = []
    most = {(i, pid): v for i, pid, v in state["most"]}
    first = {(i, pid): v for i, pid, v in state["first"]}
    reset = set(state["reset"])
    ready = {k: v for k, v in most.items() if k[1] in reset}
    if ready:
        names = ("process peak", "resident", "anonymous", "socket buffers", "kernel",
                 "anonymous + socket + kernel at one look")
        for k, name in enumerate(names):
            if k >= 2 and not any(v[k] for v in ready.values()):
                continue
            (i, _), v = max(ready.items(), key=lambda e: e[1][k])
            xs = sorted(x[k] for x in ready.values())
            out.append(f"  memory, {name}: the most {v[k] / MIB:.1f} MiB (node {i}, stage {stage_of(i, stages, P)}), "
                       f"median {xs[len(xs) // 2] / MIB:.1f}")
        loaded = sorted(first[k] for k in ready)
        out.append(f"  memory once loaded (resident at the first look): {loaded[0] / MIB:.1f}-"
                   f"{loaded[-1] / MIB:.1f} MiB")
    peaks = {i: v for i, v in state["cg_peak"] if v}
    if peaks:
        i, v = max(peaks.items(), key=lambda e: e[1])
        out.append(f"  memory, the cgroup's peak since it was made (the shard's read included): the most "
                   f"{v / MIB:.1f} MiB (node {i}, stage {stage_of(i, stages, P)})")
    stall = {i: (n, us) for i, n, us in state["cg_stall"]}
    if stall:
        i, v = max(stall.items(), key=lambda e: e[1][1])
        at_max = sum(1 for x in stall.values() if x[0])
        over = sum(1 for x in stall.values() if x[1] >= 1000000)
        out.append(f"  memory, cgroups that reached memory.max: {at_max} of {len(stall)} "
                   f"(the most {max(x[0] for x in stall.values())} times); stalled on memory "
                   f"(memory.pressure, full, since made): the most {v[1] / 1e6:.1f} s (node {i}, stage "
                   f"{stage_of(i, stages, P)}), {over} nodes 1 s or more")
    if budget and ready and state["cgroups"]:
        def least(items, k):
            (i, have), b = min(((e, budget[stage_of(e[0], stages, P)][k]) for e in items),
                               key=lambda x: x[1] - x[0][1] / MIB)
            return (f"{b - have / MIB:.1f} MiB (node {i}, stage {stage_of(i, stages, P)}: {have / MIB:.1f} of "
                    f"{b:.1f})")
        line = (f"  memory against the budget (budget.txt), the least margin: anonymous + socket + kernel at one "
                f"look against running, {least([(i, v[5]) for (i, _), v in ready.items()], 0)}")
        if peaks:
            line += f"; the cgroup's peak against the peak, {least(list(peaks.items()), 2)}"
        out.append(line)
    for (i, pid), v in sorted(most.items()):
        if pid not in reset:
            cg = f", anonymous {v[2] / MIB:.1f}, socket {v[3] / MIB:.1f}" if state["cgroups"] else ""
            out.append(f"  memory of node {i} started during the run (pid {pid}, its shard's read included): "
                       f"peak {v[0] / MIB:.1f} MiB{cg}")
    return out


def counts_of(lines):
    """a node's last counts, the last line of each kind (device/line.h: "counts", its kind, then name=value),
    {name: number} in the order written; a restarted node's are its last process's"""
    last = {}
    for x in lines:
        if x.counts:
            last[x.kind] = x.values
    return {name: v for values in last.values() for name, v in values.items()}


def counts_time(lines):
    """when (s in the logs) a node last wrote its counts (its steps line, the last of them), None if it has not"""
    return next((x.t for x in reversed(lines) if x.kind == "counts steps"), None)


def shards_loaded(lines):
    """the loads of a shard's weights a node's lines tell of (its `loaded` events), in order: [(shard, seconds, GiB
    read)]"""
    return [(x.values["shard"], x.values["s"], x.values["bytes"] / (1 << 30)) for x in lines if x.kind == "loaded"]
