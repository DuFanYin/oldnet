"""What a run measures besides the tokens: each node's memory while the requests run (MemWatch, and its state as
seen.json keeps it, or as mem.tsv gives it back), and what the nodes' logs say (counts_of, counts_time,
shard_events)."""
import re
import threading
import time
from pathlib import Path

from emulator.stats import keyed, pressure_full_us, proc_status
from experiments.run import MIB, stage_of

MEM_COLUMNS = ("hwm", "rss", "anon", "sock", "kernel", "at_one_look", "file", "dirty")


class MemWatch:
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


def memory_from_tsv(text, cgroups):
    """memory_lines()'s state from mem.tsv alone (a run without seen.json): its rows are the samples in which
    something moved by a quarter MiB, so a most can be up to that much short; the processes reset are those
    of the first sample; nothing of the cgroups' peaks and stalls"""
    most, first, t_first, reset = {}, {}, None, set()
    for line in text.splitlines()[1:]:
        f = line.split("\t")
        if len(f) < 10:
            continue
        t, i, pid = float(f[0]), int(f[1]), int(f[2])
        x = [round(float(v) * MIB) for v in f[3:10]]
        v = x[:5] + [x[2] + x[3] + x[4]] + x[5:]
        if t_first is None:
            t_first = t
        if t == t_first:
            reset.add(pid)
        first.setdefault((i, pid), v[1])
        m = most.setdefault((i, pid), [0] * len(v))
        for k in range(len(v)):
            m[k] = max(m[k], v[k])
    return {"most": [[i, pid, v] for (i, pid), v in most.items()],
            "first": [[i, pid, v] for (i, pid), v in first.items()],
            "reset": sorted(reset), "cg_peak": [], "cg_stall": [], "cgroups": cgroups}


def budget_of(text):
    """{stage: (running, loading, peak) in MiB} from model-info --budget's lines (runtime/budget.h)"""
    out = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 18 and f[0] == "stage":
            out[int(f[1])] = (float(f[13]), float(f[14]), float(f[17]))
    return out


IN_FLIGHT = re.compile(r"in flight: chunks_in_flight (\d+), steps_in_flight (\d+)")
NODE_IN_FLIGHT = re.compile(r"node (\d+): budget of stage .*; chunks_in_flight (\d+), steps_in_flight (\d+)")


def in_flight_of(text):
    """(chunks_in_flight, steps_in_flight) that model-info --budget's lines say every node takes, None if they
    do not say"""
    m = IN_FLIGHT.search(text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def node_in_flight(log):
    """[(chunks_in_flight, steps_in_flight)] that a node's budget lines say it took, one a process it ran"""
    return [(int(m.group(2)), int(m.group(3))) for m in NODE_IN_FLIGHT.finditer(log)]


def memory_lines(state, stages, P, budget=None):
    """the summary's memory lines from a MemWatch's state: the most of every node reset when all were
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


COUNT_RES = {
    "net": re.compile(r"messages in: (\d+) tcp, (\d+) udp, (\d+) multicast, (\d+) bytes; out: (\d+) tcp, (\d+) udp, "
                      r"(\d+) multicast, (\d+) bytes; dropped going out (\d+)"),
    "protocol": re.compile(r"values pushed (\d+) \((\d+) bytes\), by rule L (\d+) \((\d+) bytes\) in (\d+) times; "
                           r"answered (\d+) \((\d+) bytes\); checkpoints pushed (\d+) \((\d+) bytes\), answered (\d+) "
                           r"\((\d+) bytes\)(?:; states given (\d+) \((\d+) bytes\))?; "
                           r"pulls (\d+) \(at once (\d+) times; names: partial sums (\d+), "
                           r"inputs (\d+), tokens (\d+)\); said no (\d+); "
                           r"values kept at most (\d+) bytes"
                           r"(?:; (?:messages in pieces put together (\d+), given up (\d+)|"
                           r"values put together from pieces (\d+), pieces again (\d+)), "
                           r"pieces that did not fit (\d+))?"
                           r"(?:; partial sums sent to nodes under another switch (\d+) \((\d+) bytes\))?"
                           r"(?:; names asked about (\d+), pulled by piece (\d+); pieces given when pulled by piece "
                           r"(?:or asked again of a checkpoint or state )?(\d+) \((\d+) bytes\); "
                           r"rule L pushes to every taker (\d+))?"
                           r"(?:; a prompt's chunks begun ahead of the last stage at most (\d+))?"
                           r"(?:; asked only to say (\d+); "
                           r"pieces taken (\d+), for a value no longer taken (\d+); caught up (\d+) times; "
                           r"told of a value made (\d+); pulled as lost by what came after them (\d+))?"
                           r"(?:; a checkpoint's or state's pieces asked (\d+) times)?"),
    "times": re.compile(r"steps: decode (\d+) \(computing ([\d.]+) s, at all-reduces ([\d.]+) s, for the CPU "
                        r"([\d.]+) s\); "
                        r"prompt (\d+) of (\d+) tokens \(computing ([\d.]+) s, at all-reduces ([\d.]+) s, for the CPU "
                        r"([\d.]+) s\)(?:; late ([\d.]+) s)?"
                        r"(?:.*?; the CPU let go mid-graph (\d+) times)?"),
}
COUNT_NAMES = {
    "net": ("in_tcp", "in_udp", "in_mc", "in_bytes", "out_tcp", "out_udp", "out_mc", "out_bytes", "dropped"),
    "protocol": ("pushed", "pushed_bytes", "pushed_rule_l", "pushed_rule_l_bytes", "rule_l_times",
                 "answered", "answered_bytes",
                 "checkpoints_pushed", "checkpoints_pushed_bytes", "checkpoints_answered",
                 "checkpoints_answered_bytes", "states_given", "states_given_bytes", "pulls", "pulls_at_once",
                 "pulled_partials", "pulled_inputs", "pulled_tokens", "said_no", "values_kept_most",
                 "pieces_whole", "pieces_given_up", "values_whole", "pieces_again", "pieces_wrong",
                 "pushed_away", "pushed_away_bytes",
                 "asked", "pulled_pieces", "repaired", "repaired_bytes", "pushed_rule_l_all", "chunks_ahead_most",
                 "asked_say", "pieces_taken", "pieces_not_taken", "caught_behind",
                 "promises_kept", "lost_by_order", "bulk_asks"),
    "times": ("decode_steps", "decode_compute_s", "decode_allreduce_s", "decode_cpu_s", "prompt_steps", "prompt_tokens",
              "prompt_compute_s", "prompt_allreduce_s", "prompt_cpu_s", "late_s", "gave"),
}
COUNTS_AT = re.compile(r"^\s*([\d.]+) node \d+: steps: ", re.M)     # the last of a node's three counts lines


def counts_of(log):
    """a node's last counts lines (every kind), {name: number}; a restarted node's are its last process's; late_s
    0.0 where the steps: line has no late part; no pieces_* where the protocol's line has no pieces (pieces_whole
    and pieces_given_up where it has multicast messages in pieces, before values went in pieces of a datagram;
    values_whole and pieces_again after), no pushed_away* where it does not say what went to nodes under another
    switch, no asked, pulled_pieces, repaired* or pushed_rule_l_all where it does not say how values were pulled by
    piece (before), no chunks_ahead_most where it does not say how far ahead stage 0 began a prompt's chunks
    (before), no asked_say, pieces_taken, pieces_not_taken, caught_behind, promises_kept or lost_by_order
    where it does not say how a value is asked about and waited for (before), no states_given* where it does not say
    the whole states given, no bulk_asks where it does not say how often a checkpoint's or state's pieces were asked
    (before them), no gave where the steps: line does not say how often the CPU was let go mid-graph (before them)"""
    optional = ("pieces_", "values_whole", "pushed_away", "asked", "pulled_pieces", "repaired", "pushed_rule_l_all",
                "chunks_ahead_most", "caught_behind", "promises_kept", "lost_by_order", "states_given", "bulk_asks")
    out = {}
    for kind, rx in COUNT_RES.items():
        last = None
        for m in rx.finditer(log):
            last = m
        if last:
            out.update((n, 0.0 if x is None else float(x) if "." in x else int(x))
                       for n, x in zip(COUNT_NAMES[kind], last.groups(), strict=True)
                       if x is not None or not (n.startswith(optional) or n == "gave"))
    return out


def counts_time(log):
    """when (s in the logs) a node last wrote its counts (its steps: line), None if it has not"""
    last = None
    for m in COUNTS_AT.finditer(log):
        last = m
    return float(last.group(1)) if last else None


SHARD_RES = (     # groups: shard, from node, GiB, seconds (absent: -1, 0)
    ("fetched", re.compile(r"fetched shard (?P<shard>\d+) from node (?P<src>\d+) \((?P<gib>[\d.]+) GiB.*?\) "
                          r"in (?P<s>[\d.]+) s")),
    ("fetch failed", re.compile(r"could not fetch shard (?P<shard>\d+) from node (?P<src>\d+) "
                               r"\((?P<s>[\d.]+) s\)")),
    ("loaded", re.compile(r"loaded shard (?P<shard>\d+) \(layers.*?, (?P<gib>[\d.]+) GiB.*?\) in (?P<s>[\d.]+) s")),
)


def shard_events(log):
    """the shard fetches and loads a node's log tells of, in order: [(what, shard, seconds, from node or
    -1, GiB or 0)]; a load's GiB are those read at load"""
    out = []
    for line in log.splitlines():
        for what, rx in SHARD_RES:
            m = rx.search(line)
            if m:
                d = m.groupdict()
                out.append((what, int(d["shard"]), float(d["s"]), int(d.get("src") or -1), float(d.get("gib") or 0)))
                break
    return out
