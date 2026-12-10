"""A run of real node processes (swarm/runtime/), checked against one process.

  docker exec swarm python3 -m lab.rt --groups 2 --P 2 --copies 2 --prompt p0 --prompt long0:150 --n-gen 32
  docker exec -u root swarm uv run -m lab.rt --emulate duo256m --groups 14 --P 16 --nodes 240 --storage-mbs 20

Writes the plan (swarm/runtime/plan.h) to runs/rt/<stamp>-<name>/, starts the N = copies * G * P
nodes (swarm-node, each logging to node<i>.log, its storage in n<i>/), waits until every node
says it is ready, then starts one client (swarm-client) per prompt, all at once. Faults are
given in seconds after the clients start:
  kill:I@T      node I killed (SIGKILL)
  restart:I@T   node I started again: its storage is kept (a new incarnation, memory empty)
  stop:I@T1-T2  node I stopped (SIGSTOP) from T1, continued (SIGCONT) at T2
When the clients end, every node is asked for its counts (SIGUSR1) and killed. A run passes when
every conversation got the tokens of the same model split over P ranks of one process (swarm-check
--gen: every layer split as the nodes split it, the prompt cut into the same steps, each rank with a
node's threads, runs/ref/rt/), no node logged WRONG and none ended by itself. A rank's thread count
is part of the bits: ggml's attention for one token over 512 positions or more splits the work by
threads, and adds the pieces in an order that depends on how many there are.

Where the processes run: on this host as they are (every node at this host's address), or with
--emulate DEVICE on the emulator (sim/, docs/emulator.md; needs root): every node and client in a
network namespace and cgroup of its own with the device's memory (--node-mem), on one switch with the
device's link (100 Mbit for duo256m; --loss), its memory bandwidth capped by resctrl (one group a
set of threads: the nodes on them take turns) and its CPU padded to the device's (the plan's pad
line), the hardware threads of --cpus shared in turn
(placement interleave: node i on the i-th thread, so that a group's P nodes are on P different cores;
with more nodes than seats, the nodes that compute at once on different threads, see placement();
checked before the nodes start, and network.json says which process runs in which of the emulator's
nodes). The default --cpus are CCD 0-2's 45 threads, the first stage's.
At most 32 node processes on this host without the owner's approval; at most 244 processes emulated,
nodes and clients (the owner approved about 240 for phase 2's step 4, 2026-12-10: 240 nodes and up to
4 clients). --emulate takes a device emulated in real time (dilation 1: duo256m), or host (the
network only). The run cleans up after itself however it ends: Ctrl-C, SIGTERM, SIGHUP.

Measured besides the tokens (summary.txt; mem.tsv, counts.tsv): each node's memory from when every
node is ready (its process's peak resident memory, reset then; emulated, its cgroup's anonymous and
socket memory too, and whether it was killed for memory), what it sent and how it asked for values
(its counts lines), each share copied and read and how long it took, and, emulated, the CPU others
used on the run's threads meanwhile.

Prompts: p0-p3 (lab.check's PROMPTS, as tokenized for their llama.cpp references), long0:M (the
first M tokens of the first long one), or a file of token ids. --break-sum 1|2: every node adds the
parts of a sync in the reverse order, or makes each sum one unit in the last place off (a broken
run, to check the check; the plan says so). --bin: the binaries to run (a batch copies them, so that
a build meanwhile does not change what it runs).
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path

from lab import BUILD, MODEL, ROOT, model_tag
from lab.check import ref_dir, ref_dir_long

REF = ROOT / "runs" / "ref"
RT_REF = REF / "rt"
RUNS = ROOT / "runs" / "rt"
BASE_PORT = 7100
MAX_NODES = 32
MAX_EMULATED = 244       # processes: nodes and clients
DUO_CPUS = "0-23,32-38,40-46,48-54"     # CCD 0-2, 15 threads each (docs/results/fewest-nodes.md)
MIB = 1 << 20


def group_of(a, i):
    """the group of node i's home seat (node i's is seat i mod S)"""
    return (i % (a.groups * a.P)) // a.P


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def host_ip(ifname="eth0"):
    """this host's address on ifname: multicast looped back on it reaches the other processes"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    return socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", ifname.encode()))[20:24])


def prompt_tokens(spec, model):
    """the token ids of a prompt spec (see the module's doc)"""
    if spec.startswith("p") and spec[1:].isdigit():
        k = int(spec[1:])
        return [int(x) for x in (ref_dir(model, k) / "tokens.txt").read_text().splitlines()[0].split()[1:]]
    if spec.startswith("long"):
        name, _, m = spec.partition(":")
        d = ref_dir_long(model, int(name[4:] or 0))
        toks = [int(x) for x in (d / "tokens.txt").read_text().splitlines()[0].split()[1:]]
        return toks[:int(m)] if m else toks
    return [int(x) for x in Path(spec).read_text().split()]


def references(model, P, seg, n_gen, prompts, threads, bin_dir):
    """the tokens each prompt must give (made once per model, P, seg, n_gen, a node's threads and prompt)"""
    RT_REF.mkdir(parents=True, exist_ok=True)
    paths, missing = [], []
    for p in prompts:
        h = hashlib.sha1(" ".join(map(str, p)).encode()).hexdigest()[:12]
        path = RT_REF / f"{model_tag(model)}-P{P}-L{seg}-n{n_gen}-t{threads}-{h}.txt"
        paths.append(path)
        if not path.exists():
            missing.append((p, path))
    if missing:
        tmp = RT_REF / f"tmp-{os.getpid()}"
        tmp.mkdir(exist_ok=True)
        cmd = [bin_dir / "swarm-check", "--gen", tmp / "gen", "--model", model, "--split", P, "--seg", seg,
               "--n-gen", n_gen, "-t", threads * P]       # each rank a node's threads
        for i, (p, _) in enumerate(missing):
            (tmp / f"prompt{i}.txt").write_text(" ".join(map(str, p)) + "\n")
            cmd += ["--prompt", tmp / f"prompt{i}.txt"]
        print(f"making {len(missing)} reference(s) in one process: {' '.join(map(str, cmd))}", flush=True)
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, preexec_fn=no_core)
        if r.returncode:
            sys.exit(f"lab.rt: the reference failed\n{(r.stdout + r.stderr)[-3000:]}")
        for i, (_, path) in enumerate(missing):
            src = tmp / ("gen" if len(missing) == 1 else f"gen.{i}")
            shutil.move(src, path)
        shutil.rmtree(tmp)
    return [[int(x) for x in path.read_text().splitlines()[1:]] for path in paths]


def options(argv=None):
    ap = argparse.ArgumentParser(prog="lab.rt", description=__doc__.split("\n")[0])
    ap.add_argument("--groups", "-G", type=int, default=1)
    ap.add_argument("--P", type=int, default=1, help="seats a group")
    ap.add_argument("--copies", type=int, default=1, help="nodes a seat (N = copies * G * P)")
    ap.add_argument("--nodes", type=int, default=0, help="N, instead of copies")
    ap.add_argument("--store", type=int, default=1, help="shares a node stores at first")
    ap.add_argument("--seg", type=int, default=8, help="a prompt's segments, tokens at most")
    ap.add_argument("--prompt", action="append", default=[], help="a conversation's prompt (repeat)")
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1, help="compute threads a node")
    ap.add_argument("--set", action="append", default=[], help="a core setting: name=value (repeat)")
    ap.add_argument("--fault", action="append", default=[], help="kill:I@T, restart:I@T, stop:I@T1-T2")
    ap.add_argument("--late", action="append", default=[], metavar="K@T",
                    help="conversation K (from 1) starts T s after the others (repeat)")
    ap.add_argument("--storage-mbs", type=float, default=0)
    ap.add_argument("--netcopy-mbs", type=float, default=0)
    ap.add_argument("--timeout", type=float, default=600, help="seconds the clients have")
    ap.add_argument("--break-sum", type=int, default=0,
                    help="a broken run: 1 parts added in the reverse order (P > 2), 2 sums one ulp off")
    ap.add_argument("--emulate", default="", metavar="DEVICE",
                    help="every process on the emulator as DEVICE (sim/devices.py: duo256m; host: the network only)")
    ap.add_argument("--cpus", default=None, help=f"emulated: the hardware threads the processes share (default "
                    f"{DUO_CPUS})")
    ap.add_argument("--node-mem", type=int, default=0, metavar="MIB", help="emulated: a node's memory "
                    "(default the device's)")
    ap.add_argument("--loss", default=None, help="emulated: every link's loss, e.g. 1%%")
    ap.add_argument("--bin", type=Path, default=BUILD, help="the directory of swarm-node, swarm-client, swarm-check")
    ap.add_argument("--name", default="")
    ap.add_argument("--model", type=Path, default=MODEL)
    a = ap.parse_args(argv)
    if not a.prompt:
        a.prompt = ["p0"]
    try:
        a.late = {int(k) - 1: float(t) for k, _, t in (x.partition("@") for x in a.late)}
    except ValueError:
        sys.exit("lab.rt: --late K@T")
    if any(not 0 <= k < len(a.prompt) for k in a.late):
        sys.exit("lab.rt: --late: no such conversation")
    S = a.groups * a.P
    a.N = a.nodes or a.copies * S
    if any(s.split("=")[0] == "seg_len" for s in a.set):
        sys.exit("lab.rt: the segments' length is --seg (the reference is cut by it too)")
    if a.emulate and a.N + len(a.prompt) > MAX_EMULATED:
        sys.exit(f"lab.rt: {a.N} nodes and {len(a.prompt)} clients: more than {MAX_EMULATED} processes needs the "
                 f"owner's approval")
    if not a.emulate and a.N > MAX_NODES:
        sys.exit(f"lab.rt: {a.N} node processes: more than {MAX_NODES} needs the owner's approval")
    if a.N < S:
        sys.exit(f"lab.rt: {a.N} nodes for {S} seats")
    a.faults = faults(a.fault, a.N)
    if a.emulate:
        from sim.devices import DEVICES
        if a.emulate not in DEVICES:
            sys.exit(f"lab.rt: --emulate {a.emulate}: one of {', '.join(DEVICES)}")
        if DEVICES[a.emulate].dilation != 1 and a.emulate != "host":
            sys.exit(f"lab.rt: --emulate {a.emulate}: its nodes are emulated in dilated time; lab.rt runs in real "
                     f"time (duo256m, or host: the network only)")
        if os.geteuid() != 0:
            sys.exit("lab.rt: --emulate needs root: docker exec -u root swarm uv run -m lab.rt ...")
        a.cpus = a.cpus or DUO_CPUS
    elif a.node_mem or a.loss or a.cpus:
        sys.exit("lab.rt: --node-mem, --loss and --cpus are the emulator's (--emulate)")
    return a


def write_plan(a, d, place, log_t0):
    """the plan file; log_t0 (CLOCK_MONOTONIC ns): every process's log times are since then"""
    lines = [f"model {a.model}", f"dir {d}", f"layout {a.groups} {a.P} {a.N}", f"store {a.store}",
             f"threads {a.threads}", f"multicast {BASE_PORT - 1} {place.multicast}", f"storage_mbs {a.storage_mbs}",
             f"netcopy_mbs {a.netcopy_mbs}", f"set seg_len {a.seg}", f"log_t0 {log_t0}"]
    if place.pad:
        lines.append("pad " + " ".join(f"{x:g}" for x in place.pad))
    if a.break_sum:
        lines.append(f"break_sum {a.break_sum}")
    lines += [f"set {s.replace('=', ' ', 1)}" for s in a.set]
    lines += [f"node {i} {place.ip(i)} {BASE_PORT + i}" for i in range(a.N)]
    (d / "plan.txt").write_text("\n".join(lines) + "\n")
    return d / "plan.txt"


def faults(specs, N):
    """[(t, what, node)] in time order: what is kill, restart, stop or cont"""
    ev = []
    for f in specs:
        kind, _, rest = f.partition(":")
        node, _, when = rest.partition("@")
        try:
            i = int(node)
            if kind == "stop":
                t1, _, t2 = when.partition("-")
                ev += [(float(t1), "stop", i), (float(t2), "cont", i)]
            elif kind in ("kill", "restart"):
                ev.append((float(when), kind, i))
            else:
                sys.exit(f"lab.rt: unknown fault {f}")
        except ValueError:
            sys.exit(f"lab.rt: --fault {f}: kill:I@T, restart:I@T, stop:I@T1-T2")
        if not 0 <= i < N:
            sys.exit(f"lab.rt: --fault {f}: no node {i} of {N}")
    return sorted(ev)


# ---------------------------------------------------------------- where the processes run

class Local:
    """this host: every process at its address, one port each; multicast looped back to the others"""
    multicast = "0 1"
    pad = None

    def __init__(self):
        self.host = host_ip()

    def ip(self, i):
        return self.host

    def popen(self, i, cmd, out):
        return subprocess.Popen([str(c) for c in cmd], stdout=out, stderr=subprocess.STDOUT, preexec_fn=no_core)

    def cgroup(self, i):
        return None


class Emulated:
    """the emulator: process i in the namespace and cgroup of the emulator's node slot[i] (the clients
    after the nodes) and the resctrl group of that node's threads; multicast within the one switch"""
    multicast = "1 0"

    def __init__(self, st, pad, slot):
        from sim import cgroup
        self.st, self.topo, self.pad = st, st["topo"], pad
        self.slot = slot        # the emulator's node a process runs in (placement())
        self.cg = cgroup.SWARM

    def at(self, i):
        return self.topo["nodes"][self.slot[i] if i < len(self.slot) else i]

    def ip(self, i):
        return self.at(i)["ip"]

    def popen(self, i, cmd, out):
        from sim import launch
        return subprocess.Popen(launch.argv(self.topo, self.at(i), cmd), stdout=out,
                                stderr=subprocess.STDOUT, preexec_fn=no_core)

    def cgroup(self, i):
        return self.cg / self.at(i)["ns"]


class Shim:
    """what sim.harness's up and Noise use of an experiment (sim.harness.Test): its directory, its log"""

    def __init__(self, out):
        self.out, self.noise, self.data, self.lines, self.quiet = out, [], {}, [], False

    def log(self, s=""):
        if not self.quiet:      # the summary's lines are printed with the summary
            print(s, flush=True)
        self.lines.append(s)


def placement(topo, N, S, P):
    """Which of the emulator's nodes each node process runs in, when they share threads (placement
    interleave: the emulator's node s on thread s mod T of the spread order, so that consecutive ones
    are on different threads, and up to about T/2 of them on different cores). The nodes that compute
    at once are a split group's: every node whose seat at the start is one of the group's (node n's
    is n mod S). They must be on different threads, or they would take turns on one, as busy as the
    padding keeps them (run 1210-060831-e1: group 0's nodes 0-14 and 225-239 two to a thread, 360 ms
    a step against 150). So each group takes the next of the emulator's nodes, the groups in order
    (up to S nodes, node n in the emulator's node n); in a group with more nodes than seats, its first
    nodes (the ones that push) take the threads whose core has no other thread in the group, each
    alone on a core, and its other nodes the rest, two to a core where they must."""
    from sim.cpus import parse_list, topology
    cpu = [parse_list(topo["nodes"][s]["cpus"])[0] for s in range(N)]
    info = topology(sorted(set(cpu)))
    core = {c: info[c][:2] for c in cpu}
    slot, at, groups = [None] * N, 0, []
    for g in range(-(-min(N, S) // P)):
        first = list(range(g * P, min((g + 1) * P, S, N)))
        more = [n for n in range(S, N) if (n % S) // P == g]
        window = list(range(at, at + len(first) + len(more)))
        at += len(window)
        if more:                # alone on its core in the group first (a stable sort)
            on = {}
            for s in window:
                on[core[cpu[s]]] = on.get(core[cpu[s]], 0) + 1
            window.sort(key=lambda s: on[core[cpu[s]]] > 1)
        for n, s in zip(first + more, window, strict=False):
            slot[n] = s
        groups.append((g, first, more))
    shared = 0                  # first nodes on a core with another node of their group
    for g, first, more in groups:
        cs = [cpu[slot[n]] for n in first + more]
        if len(set(cs)) < len(cs) or len({core[c] for c in cs[:len(first)]}) < len(first):
            sys.exit(f"lab.rt: the nodes of group {g} share threads, or its first nodes cores: --cpus needs more "
                     f"cores, and a core's two threads at least {P} apart in the spread order (sim/cpus.py)")
        shared += sum(1 for c in cs[:len(first)] if sum(core[x] == core[c] for x in cs) > 1)
    return slot, shared


@contextmanager
def place_of(a, d):
    """Local(), or the emulator brought up for the run's nodes and clients (always brought down)"""
    if not a.emulate:
        yield Local(), None
        return
    from sim import harness as h
    from sim.cpus import parse_list
    from sim.devices import DEVICES, cpu_padding
    dev = DEVICES[a.emulate]
    n = a.N + len(a.prompt)
    threads = len(parse_list(a.cpus))
    share = Fraction(1, -(-n // threads)) if n > threads else Fraction(1)
    cfg = h.pi_nodes(f"rt{a.N}", n, f"{a.node_mem or dev.memory_mib}M", 1,
                     placement="interleave" if share < 1 else "spread",
                     cpus=a.cpus, device=a.emulate, loss=a.loss, rate=dev.link, rdt=a.emulate != "host", share=share)
    shim = Shim(d)
    with h.up(shim, cfg) as st:
        slot, shared = placement(st["topo"], a.N, a.groups * a.P, a.P) if share < 1 else (list(range(a.N)), 0)
        if a.N > a.groups * a.P:
            shim.log(f"placement: groups' first nodes on a core with another node of their group: {shared}")
        where = {s: i for i, s in enumerate(slot)}
        (d / "network.json").write_text(json.dumps(
            {"nodes": [{"process": where.get(s, s), **{k: x[k] for k in ("id", "ns", "ip", "cpus")}}
                       for s, x in enumerate(st["topo"]["nodes"])]}, indent=1))
        yield Emulated(st, cpu_padding(a.emulate, 1), slot), shim


# ---------------------------------------------------------------- measuring

def proc_status(pid):
    """VmHWM and VmRSS of a process, bytes (None if it is gone)"""
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    v = dict(re.findall(r"^(VmHWM|VmRSS):\s+(\d+) kB", text, re.M))
    return int(v.get("VmHWM", 0)) * 1024, int(v.get("VmRSS", 0)) * 1024


def memory_events(cg):
    """a cgroup's memory.events, {name: count} ({} if unreadable)"""
    try:
        return {k: int(v) for k, v in (line.split() for line in (cg / "memory.events").read_text().splitlines())}
    except (OSError, TypeError, ValueError):
        return {}


def memory_stat(cg):
    """anon, sock, kernel, file, file_dirty of a cgroup's memory.stat, bytes (None if unreadable)"""
    try:
        text = (cg / "memory.stat").read_text()
    except OSError:
        return None
    v = dict(line.split() for line in text.splitlines())
    return tuple(int(v.get(k, 0)) for k in ("anon", "sock", "kernel", "file", "file_dirty"))


class MemWatch:
    """Each node process's memory while the conversations run, every interval s: its peak resident
    memory (VmHWM; reset when every node is ready, with /proc/<pid>/clear_refs), what is resident now,
    and, emulated, its cgroup's anonymous, socket and kernel memory, and their sum at one look (what
    the device's memory has to hold; the model's pages are the host's ramdisk's, not the node's), and
    at the end the cgroup's own peak since it was made (its share's read included), how often it
    reached memory.max and how long its tasks stalled on memory (memory.events, memory.pressure's full
    total). A process started during the run (a restart) is not reset: its peak holds its share's read.
    Rows go to mem.tsv (with the cgroup's file pages, and the dirty among them) when something moved
    by a quarter MiB."""

    def __init__(self, run, interval=0.5):
        self.run, self.interval = run, interval
        self.most = {}          # (node, pid) -> [hwm, rss, anon, sock, kernel, their sum at one look, file, dirty]
        self.cg_peak = {}       # node -> its cgroup's memory.peak at the end
        self.cg_stall = {}      # node -> (memory.events max, memory.pressure full total in us) at the end
        self.first = {}         # (node, pid) -> rss at the first sample (once ready: the share loaded)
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
            cm = memory_stat(cg) if cg else None
            v = [ps[0], ps[1], *(cm[:3] if cm else (0, 0, 0))]
            v.append(sum(v[2:5]))
            v += cm[3:5] if cm else (0, 0)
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
            try:
                self.cg_peak[i] = int((cg / "memory.peak").read_text()) if cg else None
                if cg:
                    full = next(x for x in (cg / "memory.pressure").read_text().splitlines() if x.startswith("full"))
                    self.cg_stall[i] = (memory_events(cg).get("max", 0), int(full.split("total=")[1]))
            except (OSError, StopIteration, ValueError, IndexError):
                pass
        return False

    def lines(self, a):
        """the summary: the most of every node reset when all were ready, the group it is in, and the
        processes started during the run"""
        out = []
        ready = {k: v for k, v in self.most.items() if k[1] in self.reset_pids}
        if ready:
            names = ("process peak", "resident", "anonymous", "socket buffers", "kernel",
                     "anonymous + socket + kernel at one look")
            for k, name in enumerate(names):
                if k >= 2 and not any(v[k] for v in ready.values()):
                    continue
                (i, _), v = max(ready.items(), key=lambda e: e[1][k])
                xs = sorted(x[k] for x in ready.values())
                out.append(f"  memory, {name}: the most {v[k] / MIB:.1f} MiB (node {i}, group {group_of(a, i)}), "
                           f"median {xs[len(xs) // 2] / MIB:.1f}")
            loaded = sorted(self.first[k] for k in ready)
            out.append(f"  memory once loaded (resident at the first look): {loaded[0] / MIB:.1f}-"
                       f"{loaded[-1] / MIB:.1f} MiB")
        peaks = {i: v for i, v in self.cg_peak.items() if v}
        if peaks:
            i, v = max(peaks.items(), key=lambda e: e[1])
            out.append(f"  memory, the cgroup's peak since it was made (the share's read included): the most "
                       f"{v / MIB:.1f} MiB (node {i}, group {group_of(a, i)})")
        if self.cg_stall:
            i, v = max(self.cg_stall.items(), key=lambda e: e[1][1])
            at_max = sum(1 for x in self.cg_stall.values() if x[0])
            over = sum(1 for x in self.cg_stall.values() if x[1] >= 1000000)
            out.append(f"  memory, cgroups that reached memory.max: {at_max} of {len(self.cg_stall)} "
                       f"(the most {max(x[0] for x in self.cg_stall.values())} times); stalled on memory "
                       f"(memory.pressure, full, since made): the most {v[1] / 1e6:.1f} s (node {i}, group "
                       f"{group_of(a, i)}), {over} nodes 1 s or more")
        for (i, pid), v in sorted(self.most.items()):
            if pid not in self.reset_pids:
                cg = f", anonymous {v[2] / MIB:.1f}, socket {v[3] / MIB:.1f}" if self.run.place.cgroup(i) else ""
                out.append(f"  memory of node {i} started during the run (pid {pid}, its share's read included): "
                           f"peak {v[0] / MIB:.1f} MiB{cg}")
        return out


COUNT_RES = {
    "net": re.compile(r"messages in: (\d+) tcp, (\d+) udp, (\d+) multicast, (\d+) bytes; out: (\d+) tcp, (\d+) udp, "
                      r"(\d+) multicast, (\d+) bytes; dropped going out (\d+)"),
    "core": re.compile(r"values pushed (\d+) \((\d+) bytes\), by rule L (\d+) \((\d+) bytes\) in (\d+) times; answered "
                       r"(\d+) \((\d+) bytes\); saves pushed (\d+) \((\d+) bytes\), answered (\d+) \((\d+) bytes\); "
                       r"asks "
                       r"(\d+) \(at once (\d+) times; names: parts (\d+), inputs (\d+), tokens (\d+)\); said no (\d+); "
                       r"values kept at most (\d+) bytes"),
    "times": re.compile(r"steps: decode (\d+) \(computing ([\d.]+) s, at syncs ([\d.]+) s, for the CPU ([\d.]+) s\); "
                        r"prompt (\d+) of (\d+) tokens \(computing ([\d.]+) s, at syncs ([\d.]+) s, for the CPU "
                        r"([\d.]+) s\)"),
}
COUNT_NAMES = {
    "net": ("in_tcp", "in_udp", "in_mc", "in_bytes", "out_tcp", "out_udp", "out_mc", "out_bytes", "dropped"),
    "core": ("pushed", "pushed_bytes", "pushed_L", "pushed_L_bytes", "L_times", "answered", "answered_bytes",
             "saves_pushed", "saves_pushed_bytes", "saves_answered", "saves_answered_bytes", "asks", "asks_at_once",
             "asked_parts", "asked_inputs", "asked_tokens", "said_no", "values_kept_most"),
    "times": ("decode_steps", "decode_compute_s", "decode_sync_s", "decode_cpu_s", "prompt_steps", "prompt_tokens",
              "prompt_compute_s", "prompt_sync_s", "prompt_cpu_s"),
}


def counts_of(log):
    """a node's last counts lines (both kinds), {name: number}; a restarted node's are its last process's"""
    out = {}
    for kind, rx in COUNT_RES.items():
        last = None
        for m in rx.finditer(log):
            last = m
        if last:
            out.update(zip(COUNT_NAMES[kind], (float(x) if "." in x else int(x) for x in last.groups()), strict=True))
    return out


SHARE_RES = (     # groups: seat, from node, GiB, seconds (absent: -1, 0)
    ("copied", re.compile(r"copied seat (?P<seat>\d+)'s share from node (?P<src>\d+) \((?P<gib>[\d.]+) GiB.*?\) "
                          r"in (?P<s>[\d.]+) s")),
    ("copy failed", re.compile(r"could not copy seat (?P<seat>\d+)'s share from node (?P<src>\d+) "
                               r"\((?P<s>[\d.]+) s\)")),
    ("read", re.compile(r"read seat (?P<seat>\d+)'s share \(layers.*?, (?P<gib>[\d.]+) GiB.*?\) in (?P<s>[\d.]+) s")),
)


def shares_of(log):
    """the share copies and reads a node's log tells of, in order: [(what, seat, seconds, from node or
    -1, GiB or 0)]; a read's GiB are those read at load"""
    out = []
    for line in log.splitlines():
        for what, rx in SHARE_RES:
            m = rx.search(line)
            if m:
                d = m.groupdict()
                out.append((what, int(d["seat"]), float(d["s"]), int(d.get("src") or -1), float(d.get("gib") or 0)))
                break
    return out


# ---------------------------------------------------------------- the run

class Run:
    def __init__(self, a):
        self.a = a
        stamp = time.strftime("%m%d-%H%M%S")
        self.dir = RUNS / (stamp + (f"-{a.name}" if a.name else ""))
        self.dir.mkdir(parents=True)
        self.nodes = {}
        self.clients = {}       # conversation (from 0) -> its client's process
        self.started = {}       # node -> how many times its process was started
        self.killed = set()     # processes ended by the run, not by themselves
        self.log_t0 = 0         # the plan's log_t0
        self.place = None       # Local or Emulated, and the plan file: set once the place is up (main)
        self.plan = None

    def log_time(self):
        """now, as the processes' logs count it"""
        return (time.monotonic_ns() - self.log_t0) / 1e9

    def start_node(self, i):
        old = self.nodes.get(i)
        if old is not None and old.poll() is None:      # a restart of a node still running: it goes first
            self.signal(i, signal.SIGKILL)
            old.wait()
        log = open(self.dir / f"node{i}.log", "a")
        self.nodes[i] = self.place.popen(i, [self.a.bin / "swarm-node", "--plan", self.plan, "--id", i], log)
        self.started[i] = self.started.get(i, 0) + 1

    def signal(self, i, sig):
        p = self.nodes[i]
        if p.poll() is None:
            if sig == signal.SIGKILL:
                self.killed.add(p.pid)
            p.send_signal(sig)

    def ended_by_themselves(self):
        """the nodes whose process ended without the run killing it"""
        return sorted(i for i, p in self.nodes.items() if p.poll() is not None and p.pid not in self.killed)

    def node_log(self, i):
        p = self.dir / f"node{i}.log"
        return p.read_text(errors="replace") if p.exists() else ""

    def wait_ready(self, timeout=900):
        t0 = time.time()
        while True:
            ready = [i for i in range(self.a.N) if "ready on seat" in self.node_log(i)]
            dead = [i for i, p in self.nodes.items() if p.poll() is not None]
            if dead:
                sys.exit(f"lab.rt: node(s) {dead} ended before being ready (see {self.dir})\n" +
                         "\n".join(self.how_ended(i) for i in dead))
            if len(ready) == self.a.N:
                return time.time() - t0
            if time.time() - t0 > timeout:
                sys.exit(f"lab.rt: {self.a.N - len(ready)} node(s) not ready after {timeout} s (see {self.dir})")
            time.sleep(0.5)

    def ask_counts(self):
        """every node's counts now (SIGUSR1): its loop writes them within a tick"""
        for p in self.nodes.values():
            if p.poll() is None:
                try:
                    p.send_signal(signal.SIGUSR1)
                except ProcessLookupError:
                    pass
        time.sleep(0.5)

    def stop_all(self):
        """every node and client still running, killed (a stopped one continued first)"""
        ps = list(self.nodes.values()) + list(self.clients.values())
        for p in ps:
            if p.poll() is None:
                try:
                    p.send_signal(signal.SIGCONT)
                    self.killed.add(p.pid)
                    p.kill()
                except ProcessLookupError:
                    pass
        for p in ps:
            p.wait()

    def how_ended(self, i):
        """a node whose process ended: how, and, emulated, its cgroup's oom kills and most memory"""
        rc = self.nodes[i].returncode
        how = f"killed by signal {-rc}" if rc is not None and rc < 0 else f"exit status {rc}"
        cg = self.place.cgroup(i)
        try:
            peak = int((cg / "memory.peak").read_text()) if cg else None
        except (OSError, ValueError):
            peak = None
        if peak is None:
            return f"  node {i}: {how}"
        return (f"  node {i}: {how}; its cgroup: oom_kill {memory_events(cg).get('oom_kill', 0)}, at most "
                f"{peak / MIB:.1f} MiB")

    def oom_killed(self):
        """emulated: the nodes whose cgroup killed a process for memory"""
        cgs = {i: self.place.cgroup(i) for i in range(self.a.N)}
        return [i for i, cg in cgs.items() if cg and memory_events(cg).get("oom_kill")]


def summary_of(out_path, want):
    """a client's result: its tokens against the reference, when they came"""
    text = out_path.read_text() if out_path.exists() else ""
    lines = dict(line.split(" ", 1) for line in text.splitlines() if " " in line)
    toks = [int(x) for x in lines.get("tokens", "").split()]
    ms = [float(x) for x in lines.get("ms", "").split()]
    rest = lines.get("startovers", "0 assigns 0").split()
    same = toks == want
    first = next((k for k in range(min(len(toks), len(want))) if toks[k] != want[k]), None)
    gaps = [b - a for a, b in zip(ms, ms[1:], strict=False)]
    longest = max(range(len(gaps)), key=lambda k: gaps[k]) if gaps else None
    return {"same": same, "n": len(toks), "first_diff": first, "first_ms": ms[0] if ms else None,
            "rate": (len(ms) - 1) / ((ms[-1] - ms[0]) / 1000) if len(ms) > 1 and ms[-1] > ms[0] else 0,
            "pause_ms": max(gaps) if gaps else 0, "pause_at": longest + 1 if longest is not None else None,
            "startovers": int(rest[0]), "assigns": int(rest[2])}


def ended_by(sig, frame):
    """Ctrl-C, SIGTERM, SIGHUP: out through every finally (the processes killed, the emulator down); a
    second signal does not cut that short"""
    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, signal.SIG_IGN)
    os.write(2, f"lab.rt: {signal.Signals(sig).name}: stopping every process\n".encode())
    raise SystemExit(128 + sig)


def main(argv=None):
    a = options(argv)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, ended_by)
    prompts = [prompt_tokens(s, a.model) for s in a.prompt]
    want = references(a.model, a.P, a.seg, a.n_gen, prompts, a.threads, a.bin)
    r = Run(a)
    try:
        with place_of(a, r.dir) as (place, shim):
            r.place = place
            r.log_t0 = time.monotonic_ns()      # CLOCK_MONOTONIC, as the processes' now_ns
            r.plan = write_plan(a, r.dir, place, r.log_t0)
            ok, text = report(a, r, prompts, want, shim, run(a, r, prompts, shim))
        print(text, flush=True)
        (r.dir / "summary.txt").write_text(" ".join(sys.argv) + "\n" + text + "\n")
    finally:
        for i in range(a.N):        # the nodes' storage: saves can be large, however the run ended
            shutil.rmtree(r.dir / f"n{i}" / "saves", ignore_errors=True)
        if a.emulate:
            from sim import give_back
            give_back(r.dir, RT_REF)
    return 0 if ok else 1


def step_times(a, counts):
    """where a step's time goes (the nodes' times lines): each group's nodes averaged (by their home
    seat's group), summed over the groups, as the first stage's lab.analyze did; per token"""
    out = []
    for kind, steps, per in (("decode", "decode_steps", "decode_steps"), ("prompt", "prompt_steps", "prompt_tokens")):
        comp = sync = cpu = 0.0
        groups = 0
        for g in range(a.groups):
            ns = [c for i, c in counts.items() if group_of(a, i) == g and c.get(steps)]
            if ns:
                groups += 1
                comp += sum(c[f"{kind}_compute_s"] / c[per] for c in ns) / len(ns)
                sync += sum(c[f"{kind}_sync_s"] / c[per] for c in ns) / len(ns)
                cpu += sum(c[f"{kind}_cpu_s"] / c[per] for c in ns) / len(ns)
        if groups:
            out.append(f"  a {kind} token's time, each group's nodes averaged, summed over {groups} groups: computing "
                       f"{comp:.2f} s, at syncs {sync:.2f} s, then for the CPU (another conversation's step on it) "
                       f"{cpu:.2f} s (the rest of the token's time: between steps)")
    return out


def run(a, r, prompts, shim):
    """The run: the nodes started, the clients once every node is ready (the late ones later), the
    faults when due; every process killed at the end however it ends. What it saw, for report()."""
    where = f"emulated {a.emulate}" if a.emulate else "on this host"
    print(f"lab.rt: {a.groups} x {a.P} seats, {a.N} nodes {where}, {len(prompts)} conversation(s): {r.dir}", flush=True)
    for i in range(a.N):
        r.start_node(i)
    try:
        took = r.wait_ready()
        print(f"  every node ready after {took:.1f} s", flush=True)
        if shim is not None:
            from sim import harness as h
            noise = h.Noise(shim, r.place.st, "conversations")
        else:
            noise = nullcontext()
        with MemWatch(r) as mem, noise:
            def start_client(k):
                (r.dir / f"prompt{k}.txt").write_text(" ".join(map(str, prompts[k])) + "\n")
                cid = a.N + k
                cmd = [a.bin / "swarm-client", "--plan", r.plan, "--id", cid, "--ip", r.place.ip(cid),
                       "--port", BASE_PORT + cid, "--conv", k + 1, "--prompt", r.dir / f"prompt{k}.txt",
                       "--n-gen", a.n_gen, "--out", r.dir / f"client{k}.out", "--timeout", a.timeout]
                r.clients[k] = r.place.popen(cid, cmd, open(r.dir / f"client{k}.log", "w"))

            for k in range(len(prompts)):
                if k not in a.late:
                    start_client(k)
            t0 = time.time()
            print(f"  the clients start at {r.log_time():.1f} s in the logs (the times below are since then)",
                  flush=True)
            pending = list(a.faults)
            while len(r.clients) < len(prompts) or any(c.poll() is None for c in r.clients.values()):
                now = time.time() - t0
                for k, t in a.late.items():
                    if k not in r.clients and now >= t:
                        print(f"  at {now:.1f} s ({r.log_time():.1f} s in the logs): conversation {k + 1} starts",
                              flush=True)
                        start_client(k)
                while pending and pending[0][0] <= now:
                    t, what, i = pending.pop(0)
                    print(f"  at {now:.1f} s ({r.log_time():.1f} s in the logs): {what} node {i}", flush=True)
                    if what == "restart":
                        r.start_node(i)
                    else:
                        r.signal(i, {"kill": signal.SIGKILL, "stop": signal.SIGSTOP, "cont": signal.SIGCONT}[what])
                time.sleep(0.05)
            took = time.time() - t0
        r.ask_counts()
        crashed = r.ended_by_themselves()
        oom = r.oom_killed() if a.emulate else []
    finally:
        r.stop_all()
    return {"took": took, "pending": pending, "crashed": crashed, "oom": oom, "mem": mem}


def report(a, r, prompts, want, shim, seen):
    """the summary's lines and the verdict: every conversation's tokens against the reference, no node
    WRONG, none ended by itself, every fault happened; then the memory, what the nodes sent and asked,
    a token's time, the shares copied and read"""
    wrong = [line for i in range(a.N) for line in r.node_log(i).splitlines() if "WRONG" in line]
    crashed, pending = seen["crashed"], seen["pending"]
    ok = not wrong and not crashed
    lines = []
    for k in range(len(prompts)):
        s = summary_of(r.dir / f"client{k}.out", want[k])
        ok = ok and s["same"]
        verdict = "same" if s["same"] else (f"DIFFERENT from token {s['first_diff']}" if s["first_diff"] is not None
                                            else f"{s['n']} of {len(want[k])} tokens")
        per = f"{1 / s['rate']:.2f} s a token" if s["rate"] else "-"
        lines.append(f"  conversation {k + 1} ({len(prompts[k])} prompt tokens, {a.prompt[k]}): {verdict}; first token "
                     f"after {s['first_ms'] or 0:.0f} ms, then {per}, longest pause {s['pause_ms']:.0f} ms (before "
                     f"token {s['pause_at']}); start-overs {s['startovers']}, seats filled {s['assigns']}")
    lines.append(f"  nodes' WRONG lines: {len(wrong)}" + (f" (first: {wrong[0]})" if wrong else ""))
    if crashed:
        lines.append(f"  nodes that ended by themselves: {crashed} (see their logs)")
    if seen["oom"]:
        lines.append(f"  nodes killed for memory (their cgroup's oom_kill): {seen['oom']}")
    lines += seen["mem"].lines(a)
    # what the nodes sent and asked (their last counts lines), and the shares copied and read during the run
    counts = {i: counts_of(r.node_log(i)) for i in range(a.N)}
    with open(r.dir / "counts.tsv", "w") as f:
        names = [n for kind in ("net", "core", "times") for n in COUNT_NAMES[kind]]
        f.write("node\t" + "\t".join(names) + "\n")
        for i, c in counts.items():
            f.write(f"{i}\t" + "\t".join(str(c.get(n, "")) for n in names) + "\n")
    tot = {n: sum(c.get(n, 0) for c in counts.values()) for n in names}
    lines.append(f"  sent, all nodes: {tot['out_bytes'] / 1e6:.1f} MB ({tot['out_tcp']} tcp, {tot['out_udp']} udp, "
                 f"{tot['out_mc']} multicast), dropped going out {tot['dropped']}")
    lines.append(f"  values pushed {tot['pushed']} ({tot['pushed_bytes'] / 1e6:.1f} MB), by rule L {tot['pushed_L']} "
                 f"({tot['pushed_L_bytes'] / 1e6:.2f} MB, {tot['L_times']} times); answered {tot['answered']} "
                 f"({tot['answered_bytes'] / 1e6:.1f} MB); saves pushed {tot['saves_pushed']} "
                 f"({tot['saves_pushed_bytes'] / 1e6:.1f} MB), answered {tot['saves_answered']}")
    kept = max((c.get("values_kept_most", 0) for c in counts.values()), default=0)
    lines.append(f"  asks {tot['asks']} (at once {tot['asks_at_once']} times; names: parts {tot['asked_parts']}, "
                 f"inputs {tot['asked_inputs']}, tokens {tot['asked_tokens']}); said no {tot['said_no']}; values kept "
                 f"at most {kept / 1e6:.2f} MB a node")
    lines += step_times(a, counts)
    # the shares read after the first (each node reads its home seat's at the start), and those copied
    for i in range(a.N):
        evs = shares_of(r.node_log(i))
        if len(evs) > 1 or r.started.get(i, 1) > 1:
            lines.append(f"  node {i}: " + "; ".join(
                f"{w} seat {q}" + (f" from node {f}" if f >= 0 else "") + f" in {sec:.1f} s" +
                (f" ({gib:.2f} GiB, {gib * 1073.741824 / sec:.0f} MB/s)" if gib and sec else "")
                for w, q, sec, f, gib in evs))
    if pending:     # the run ended first: it did not test what it was asked to
        ok = False
        lines.append("  faults that never happened (the conversations ended first): " +
                     ", ".join(f"{what}:{i}@{t:g}" for t, what, i in pending))
    if shim is not None:
        shim.lines, shim.quiet = [], True
        from sim import harness as h
        h.log_noise(shim)
        lines += ["  " + line for line in shim.lines]
    lines.append(f"{'PASS' if ok else 'FAIL'}: {r.dir} ({seen['took']:.1f} s of conversation)")
    return ok, "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
