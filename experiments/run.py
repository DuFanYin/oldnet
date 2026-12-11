"""A run of real node processes (runtime/), checked against one process.

  docker exec oldnet python3 -m experiments.run --stages 2 --P 2 --replicas 2 --prompt p0 --prompt long0:150 --n-gen 32
  docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 14 --P 16 --nodes 240 --storage-mbs 20

Writes the plan (runtime/plan.h) to runs/runtime/<stamp>-<name>/, starts the N = replicas * G * P
nodes (compute-node, each logging to node<i>.log, its storage in n<i>/), waits until every node
says it is ready, then starts one client (client) per prompt, all at once. Faults are
given in seconds after the clients start, of a node I or a set of them (0-3,7, as the simulation's):
  kill:I@T      node I killed (SIGKILL)
  restart:I@T   node I started again: its storage is kept (a new incarnation, memory empty)
  stop:I@T1-T2  node I stopped (SIGSTOP) from T1, continued (SIGCONT) at T2
When the clients end, every node is asked for its counts (SIGUSR1) and killed. A run passes when
every request got the tokens of the same model split over P ranks of one process (model-check
--gen: every layer split as the nodes split it, the prompt cut into the same steps, each rank with a
node's threads, runs/ref/runtime/), no node logged WRONG and none ended by itself. A rank's thread count
is part of the bits: ggml's attention for one token over 512 positions or more splits the work by
threads, and adds the pieces in an order that depends on how many there are. With --stops the
faults leave a shard no node can serve (analysis.survival_odds --draw ... --want infeasible): the
run passes when every request ends at the clients' --timeout with fewer tokens than asked for, each
of them the reference's.

Where the processes run: on this host as they are (every node at this host's address), or with
--emulate DEVICE on the emulator (emulator/, docs/emulator.md; needs root): every node and client in a
network namespace and cgroup of its own with the device's memory (--node-mem), on one switch with the
device's link (100 Mbit for duo256m; --loss), its memory bandwidth capped by resctrl (one group a
set of threads: the nodes on them take turns) and its CPU padded to the device's (the plan's pad
line), the hardware threads of --cpus shared in turn
(placement interleave: node i on the i-th thread, so that a stage's P nodes are on P different cores;
with more nodes than shards, the nodes that compute at once on different threads, but for two nodes
of one shard that do not push where a stage has more nodes than threads, see placement();
checked before the nodes start, and network.json says which process runs in which of the emulator's
nodes). The default --cpus are CCD 0-2's 45 threads, the first phase's.
At most 32 node processes on this host without the owner's approval; at most 516 processes emulated,
nodes and clients (the owner approved 512 nodes on 2026-12-11, and up to 4 clients).
--emulate takes a device emulated in real time (dilation 1: duo256m), or host (the network only).
The run cleans up after itself however it ends: Ctrl-C, SIGTERM, SIGHUP.

Measured besides the tokens (summary.txt; mem.tsv, counts.tsv): each node's memory from when every
node is ready (its process's peak resident memory, reset then; emulated, its cgroup's anonymous and
socket memory too, and whether it was killed for memory), what it sent and how it pulled values
(its counts lines), each shard fetched and loaded and how long it took, and, emulated, the CPU others
used on the run's threads meanwhile.

Prompts: p0-p3 (experiments.model_check's PROMPTS, as tokenized for their llama.cpp references), long0:M (the
first M tokens of the first long one), or a file of token ids. --break-sum 1|2: every node adds the
partial sums of an all-reduce in the reverse order, or makes each sum one unit in the last place off (a broken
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

from experiments import BUILD, MODEL, ROOT, model_tag
from experiments.model_check import ref_dir, ref_dir_long

REF = ROOT / "runs" / "ref"
RUN_REF = REF / "runtime"
RUNS = ROOT / "runs" / "runtime"
BASE_PORT = 7100
MAX_NODES = 32
MAX_EMULATED = 516       # processes: nodes and clients
DUO_CPUS = "0-23,32-38,40-46,48-54"     # CCD 0-2, 15 threads each (docs/results/fewest-nodes.md)
MIB = 1 << 20
EXTRA_ROWS = 2          # the emulator's nodes beyond the processes, rows of the threads (placement())


def stage_of(a, i):
    """the stage of node i's home shard (node i's is shard i mod S)"""
    return (i % (a.stages * a.P)) // a.P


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


def references(model, P, chunk_len, n_gen, prompts, threads, bin_dir):
    """the tokens each prompt must give (made once per model, P, chunk_len, n_gen, a node's threads and prompt)"""
    RUN_REF.mkdir(parents=True, exist_ok=True)
    paths, missing = [], []
    for p in prompts:
        h = hashlib.sha1(" ".join(map(str, p)).encode()).hexdigest()[:12]
        path = RUN_REF / f"{model_tag(model)}-P{P}-C{chunk_len}-n{n_gen}-t{threads}-{h}.txt"
        paths.append(path)
        if not path.exists():
            missing.append((p, path))
    if missing:
        tmp = RUN_REF / f"tmp-{os.getpid()}"
        tmp.mkdir(exist_ok=True)
        cmd = [bin_dir / "model-check", "--gen", tmp / "gen", "--model", model, "--split", P, "--chunk-len", chunk_len,
               "--n-gen", n_gen, "-t", threads * P]       # each rank a node's threads
        for i, (p, _) in enumerate(missing):
            (tmp / f"prompt{i}.txt").write_text(" ".join(map(str, p)) + "\n")
            cmd += ["--prompt", tmp / f"prompt{i}.txt"]
        print(f"making {len(missing)} reference(s) in one process: {' '.join(map(str, cmd))}", flush=True)
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, preexec_fn=no_core)
        if r.returncode:
            sys.exit(f"experiments.run: the reference failed\n{(r.stdout + r.stderr)[-3000:]}")
        for i, (_, path) in enumerate(missing):
            src = tmp / ("gen" if len(missing) == 1 else f"gen.{i}")
            shutil.move(src, path)
        shutil.rmtree(tmp)
    return [[int(x) for x in path.read_text().splitlines()[1:]] for path in paths]


def options(argv=None):
    ap = argparse.ArgumentParser(prog="experiments.run", description=__doc__.split("\n")[0])
    ap.add_argument("--stages", "-G", type=int, default=1)
    ap.add_argument("--P", type=int, default=1, help="shards a stage")
    ap.add_argument("--replicas", type=int, default=1, help="replicas of each shard (N = replicas * G * P)")
    ap.add_argument("--nodes", type=int, default=0, help="N, instead of replicas")
    ap.add_argument("--store", type=int, default=1, help="shards a node stores at first")
    ap.add_argument("--chunk-len", type=int, default=8, help="a prompt's chunks, tokens at most")
    ap.add_argument("--prompt", action="append", default=[], help="a request's prompt (repeat)")
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1, help="compute threads a node")
    ap.add_argument("--set", action="append", default=[], help="a protocol setting: name=value (repeat)")
    ap.add_argument("--fault", action="append", default=[], help="kill:I@T, restart:I@T, stop:I@T1-T2 (I: a node "
                    "or a set, 0-3,7)")
    ap.add_argument("--stops", action="store_true", help="the faults leave a shard no node can serve: every "
                    "request must end at --timeout with the reference's first tokens")
    ap.add_argument("--start", action="append", default=[], metavar="K@T",
                    help="request K (from 1) starts at T s, the others at 0 (repeat)")
    ap.add_argument("--storage-mbs", type=float, default=0)
    ap.add_argument("--fetch-mbs", type=float, default=0)
    ap.add_argument("--timeout", type=float, default=600, help="seconds the clients have")
    ap.add_argument("--break-sum", type=int, default=0,
                    help="a broken run: 1 partial sums added in the reverse order (P > 2), 2 sums one ulp off")
    ap.add_argument("--emulate", default="", metavar="DEVICE",
                    help="every process on the emulator as DEVICE (emulator/devices.py: duo256m; "
                         "host: the network only)")
    ap.add_argument("--cpus", default=None, help=f"emulated: the hardware threads the processes share (default "
                    f"{DUO_CPUS})")
    ap.add_argument("--node-mem", type=int, default=0, metavar="MIB", help="emulated: a node's memory "
                    "(default the device's)")
    ap.add_argument("--loss", default=None, help="emulated: every link's loss, e.g. 1%%")
    ap.add_argument("--pad-sleep", action="store_true", help="emulated: the CPU's padding slept rather than spun "
                    "(model/pad.h): no bandwidth cap, a burner on each thread, a stage's nodes spread evenly "
                    "over the threads")
    ap.add_argument("--bin", type=Path, default=BUILD, help="the directory of compute-node, client, model-check")
    ap.add_argument("--name", default="")
    ap.add_argument("--model", type=Path, default=MODEL)
    a = ap.parse_args(argv)
    if not a.prompt:
        a.prompt = ["p0"]
    try:
        a.start = {int(k) - 1: float(t) for k, _, t in (x.partition("@") for x in a.start)}
    except ValueError:
        sys.exit("experiments.run: --start K@T")
    if any(not 0 <= k < len(a.prompt) for k in a.start):
        sys.exit("experiments.run: --start: no such request")
    S = a.stages * a.P
    a.N = a.nodes or a.replicas * S
    if any(s.split("=")[0] == "chunk_len" for s in a.set):
        sys.exit("experiments.run: the chunks' length is --chunk-len (the reference is cut by it too)")
    if a.emulate and a.N + len(a.prompt) > MAX_EMULATED:
        sys.exit(f"experiments.run: {a.N} nodes and {len(a.prompt)} clients: more than {MAX_EMULATED} processes "
                 f"needs the owner's approval")
    if not a.emulate and a.N > MAX_NODES:
        sys.exit(f"experiments.run: {a.N} node processes: more than {MAX_NODES} needs the owner's approval")
    if a.N < S:
        sys.exit(f"experiments.run: {a.N} nodes for {S} shards")
    a.faults = faults(a.fault, a.N)
    if a.emulate:
        from emulator.devices import DEVICES
        if a.emulate not in DEVICES:
            sys.exit(f"experiments.run: --emulate {a.emulate}: one of {', '.join(DEVICES)}")
        if DEVICES[a.emulate].dilation != 1 and a.emulate != "host":
            sys.exit(f"experiments.run: --emulate {a.emulate}: its nodes are emulated in dilated time; "
                     f"experiments.run runs in real time (duo256m, or host: the network only)")
        if os.geteuid() != 0:
            sys.exit("experiments.run: --emulate needs root: docker exec -u root oldnet uv run -m experiments.run ...")
        a.cpus = a.cpus or DUO_CPUS
    elif a.node_mem or a.loss or a.cpus or a.pad_sleep:
        sys.exit("experiments.run: --node-mem, --loss, --cpus and --pad-sleep are the emulator's (--emulate)")
    if a.pad_sleep and a.emulate == "host":
        sys.exit("experiments.run: --pad-sleep: the host's CPU is not padded (--emulate duo256m)")
    return a


def write_plan(a, d, place, log_t0):
    """the plan file; log_t0 (CLOCK_MONOTONIC ns): every process's log times are since then"""
    lines = [f"model {a.model}", f"dir {d}", f"layout {a.stages} {a.P} {a.N}", f"store {a.store}",
             f"threads {a.threads}", f"multicast {BASE_PORT - 1} {place.multicast}", f"storage_mbs {a.storage_mbs}",
             f"fetch_mbs {a.fetch_mbs}", f"set chunk_len {a.chunk_len}", f"log_t0 {log_t0}"]
    if place.pad:
        lines.append("pad " + " ".join(f"{x:g}" for x in place.pad) + (" sleep" if a.pad_sleep else ""))
    if a.break_sum:
        lines.append(f"break_sum {a.break_sum}")
    lines += [f"set {s.replace('=', ' ', 1)}" for s in a.set]
    lines += [f"node {i} {place.ip(i)} {BASE_PORT + i}" for i in range(a.N)]
    (d / "plan.txt").write_text("\n".join(lines) + "\n")
    return d / "plan.txt"


def node_set(text):
    """0-3,7 -> [0, 1, 2, 3, 7] (ValueError if it is not one)"""
    out = []
    for part in text.split(","):
        lo, dash, hi = part.partition("-")
        out += range(int(lo), int(hi) + 1) if dash else [int(lo)]
    return out


def set_text(nodes):
    """[0, 1, 2, 3, 7] -> 0-3,7"""
    out, nodes = [], sorted(nodes)
    i = 0
    while i < len(nodes):
        j = i
        while j + 1 < len(nodes) and nodes[j + 1] == nodes[j] + 1:
            j += 1
        out.append(f"{nodes[i]}" if i == j else f"{nodes[i]}-{nodes[j]}")
        i = j + 1
    return ",".join(out)


def faults(specs, N):
    """[(t, what, node)] in time order: what is kill, restart, stop or cont"""
    ev = []
    for f in specs:
        kind, _, rest = f.partition(":")
        nodes, _, when = rest.partition("@")
        try:
            ids = node_set(nodes)
            if kind == "stop":
                t1, _, t2 = when.partition("-")
                ev += [(float(t1), "stop", i) for i in ids] + [(float(t2), "cont", i) for i in ids]
            elif kind in ("kill", "restart"):
                ev += [(float(when), kind, i) for i in ids]
            else:
                sys.exit(f"experiments.run: unknown fault {f}")
        except ValueError:
            sys.exit(f"experiments.run: --fault {f}: kill:I@T, restart:I@T, stop:I@T1-T2 (I: a node or a set, 0-3,7)")
        bad = [i for i in ids if not 0 <= i < N]
        if bad:
            sys.exit(f"experiments.run: --fault {f}: no node {bad[0]} of {N}")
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
        from emulator import cgroup
        self.st, self.topo, self.pad = st, st["topo"], pad
        self.slot = slot        # the emulator's node a process runs in (placement())
        self.cg = cgroup.NODES

    def at(self, i):
        return self.topo["nodes"][self.slot[i] if i < len(self.slot) else i]

    def ip(self, i):
        return self.at(i)["ip"]

    def popen(self, i, cmd, out):
        from emulator import launch
        return subprocess.Popen(launch.argv(self.topo, self.at(i), cmd), stdout=out,
                                stderr=subprocess.STDOUT, preexec_fn=no_core)

    def cgroup(self, i):
        return self.cg / self.at(i)["ns"]


class Shim:
    """what emulator.harness's up and Noise use of an experiment (emulator.harness.Test): its directory, its log"""

    def __init__(self, out):
        self.out, self.noise, self.data, self.lines, self.quiet = out, [], {}, [], False

    def log(self, s=""):
        if not self.quiet:      # the summary's lines are printed with the summary
            print(s, flush=True)
        self.lines.append(s)


def placement(topo, N, S, P, clients):
    """Which of the emulator's nodes each node process runs in, when they share threads (placement
    interleave: the emulator's node s on thread s mod T of the spread order). The emulator has more
    nodes than there are processes (place_of(): whole rows of T, two more than needed), so that every
    thread has as many and each stage can take the threads it needs; the clients' are theirs (client k,
    process N + k, in the emulator's node N + k). The nodes that compute at once are a stage's: every
    node whose shard at the start is one of the stage's (node n's is n mod S), its first nodes (the
    ones that push) and the others, which compute the same steps and send nothing unless they take
    over. Two of them on one thread take turns, as busy as the padding keeps them (run 1210-060831-e1:
    stage 0's nodes 0-14 and 225-239 two to a thread, 360 ms a step against 150), and one whose core's
    other thread is busy too has about 57% of the core (docs/emulator.md; the padding spins). So in
    each stage, the largest first, the first nodes are each on a core no other node of the stage is on,
    the cores with one thread first (those whose other thread is the host's), and the other nodes on
    the threads of whole cores, those whose threads have the most of the emulator's nodes left (so that
    they run out evenly): one a thread, or, with too few, two a thread, two nodes of one shard first.
    A step of those two is a token's only once the shard's first node is gone and one of them pushes;
    then, and for a node that took over on a core whose other thread has a node of the stage, that
    stage's step takes up to twice as long (the pairs are in the log). Returns the slots, how many
    first nodes are on a core with another node of their stage (none), and the pairs of nodes on one
    thread."""
    from emulator.cpus import parse_list, topology
    total = len(topo["nodes"])
    cpu = {s: parse_list(topo["nodes"][s]["cpus"])[0] for s in range(total)}
    info = topology(sorted(set(cpu.values())))
    core = {c: info[c][:2] for c in set(cpu.values())}
    free = {}                   # thread -> the emulator's nodes on it that no process has, lowest last
    for s in reversed(range(total)):
        if not N <= s < N + clients:
            free.setdefault(cpu[s], []).append(s)
    threads = {}                # core -> its threads
    for t in sorted(free):
        threads.setdefault(core[t], []).append(t)
    stages = {}
    for n in range(N):
        stages.setdefault((n % S) // P, []).append(n)
    slot, pairs = [None] * N, []
    for g in sorted(stages, key=lambda g: (-len(stages[g]), g)):
        first = [n for n in stages[g] if n < S]
        more = [n for n in stages[g] if n >= S]
        left = {t: len(v) for t, v in free.items()}
        lone = sorted((c for c, ts in threads.items() if len(ts) == 1 and left[ts[0]]),
                      key=lambda c: (-left[threads[c][0]], c))
        whole = [c for c, ts in threads.items() if len(ts) > 1 and any(left[t] for t in ts)]
        # the other nodes' cores: whole ones with room on both threads, a thread for each node if there are
        # cores enough besides those the first nodes need
        theirs = sorted((c for c in whole if all(left[t] for t in threads[c])),
                        key=lambda c: (-min(left[t] for t in threads[c]), c))
        theirs = theirs[:max(0, min(len(whole) - max(0, len(first) - len(lone)), -(-len(more) // 2)))]
        mine = (lone + sorted((c for c in whole if c not in theirs),
                              key=lambda c: (-max(left[t] for t in threads[c]), c)))[:len(first)]
        if len(mine) < len(first):
            sys.exit(f"experiments.run: stage {g}: {len(first)} first nodes, {len(mine)} cores with room (--cpus)")
        for n, c in zip(first, mine, strict=True):
            t = max(threads[c], key=lambda t: (left[t], -t))
            slot[n] = free[t].pop()
        room = sorted((t for c in theirs for t in threads[c]), key=lambda t: (-len(free[t]), t))
        twice = max(0, len(more) - len(room))
        if twice > len(room) or any(len(free[t]) < 2 for t in room[:twice]):
            sys.exit(f"experiments.run: stage {g}: {len(stages[g])} nodes, too few threads with room (--cpus)")
        by_shard = {}
        for n in more:
            by_shard.setdefault(n % S, []).append(n)
        two = [ns[-2:] for ns in by_shard.values() if len(ns) > 1][:twice]
        rest = [n for n in more if not any(n in p for p in two)]
        while len(two) < twice:             # two nodes of different shards
            two.append([rest.pop(), rest.pop()])
        for (n1, n2), t in zip(two, room[:twice], strict=True):
            slot[n1], slot[n2] = free[t].pop(), free[t].pop()
        for n, t in zip(rest, room[twice:], strict=False):
            slot[n] = free[t].pop()
        pairs += two
    # the check, apart from the above: every node placed, once; on every thread at most two of a stage's
    # nodes, neither a first one; how many first nodes are on a core with another node of their stage
    shared = 0
    if None in slot or len(set(slot)) < N:
        sys.exit("experiments.run: placement: a node without a place, or two in one")
    for g in range(-(-min(N, S) // P)):
        nodes = [n for n in range(N) if (n % S) // P == g]
        on_thread = {}
        for n in nodes:
            on_thread.setdefault(cpu[slot[n]], []).append(n)
        if any(len(ns) > 2 or (len(ns) == 2 and min(ns) < S) for ns in on_thread.values()):
            sys.exit(f"experiments.run: placement: stage {g} has a first node on a thread with another node, or "
                     f"three on one")
        cores = [core[cpu[slot[n]]] for n in nodes]
        shared += sum(1 for n, c in zip(nodes, cores, strict=True) if n < S and cores.count(c) > 1)
    return slot, shared, pairs


def placement_slept(topo, N, S, P, clients):
    """Which of the emulator's nodes each node process runs in, with the padding slept (--pad-sleep): a
    node's thread is busy only a few percent of a step (the design notes: about 2% of a decode
    step), so the nodes of a stage, which compute at once, need not have a thread or a core each; they
    are spread evenly over the threads, so that no thread has many more of them than another. In each
    stage, the largest first, each node goes on the thread with the fewest of the stage's nodes, of
    those the one with the most of the emulator's nodes left. The clients' nodes are theirs, as in
    placement(). Returns the slots and the most nodes of one stage on a thread."""
    from emulator.cpus import parse_list
    total = len(topo["nodes"])
    cpu = {s: parse_list(topo["nodes"][s]["cpus"])[0] for s in range(total)}
    free = {}
    for s in reversed(range(total)):
        if not N <= s < N + clients:
            free.setdefault(cpu[s], []).append(s)
    stages = {}
    for n in range(N):
        stages.setdefault((n % S) // P, []).append(n)
    slot, most = [None] * N, 0
    for g in sorted(stages, key=lambda g: (-len(stages[g]), g)):
        on = {t: 0 for t in free}
        for n in stages[g]:
            room = [t for t in free if free[t]]
            if not room:
                sys.exit("experiments.run: placement: no room left on the threads (--cpus)")
            t = min(room, key=lambda t: (on[t], -len(free[t]), t))
            slot[n] = free[t].pop()
            on[t] += 1
        most = max(most, max(on.values()))
    if None in slot or len(set(slot)) < N:
        sys.exit("experiments.run: placement: a node without a place, or two in one")
    return slot, most


def emulated_nodes(n, threads):
    """the emulator's nodes for n processes on that many threads, and the share of a thread each: as many
    as there are, or with more processes than threads whole rows of the threads, two more than needed
    (placement(): with one, 448 nodes and a client did not fit; with two, 512 nodes have the fewest pairs)"""
    if n <= threads:
        return n, Fraction(1)
    rows = -(-n // threads) + EXTRA_ROWS
    return rows * threads, Fraction(1, rows)


@contextmanager
def place_of(a, d):
    """Local(), or the emulator brought up for the run's nodes and clients (always brought down)"""
    if not a.emulate:
        yield Local(), None
        return
    from emulator import harness as h
    from emulator.cpus import parse_list
    from emulator.devices import DEVICES, cpu_padding
    dev = DEVICES[a.emulate]
    n = a.N + len(a.prompt)
    count, share = emulated_nodes(n, len(parse_list(a.cpus)))
    cfg = h.pi_nodes(f"run{a.N}", count, f"{a.node_mem or dev.memory_mib}M", 1,
                     placement="interleave" if share < 1 else "spread",
                     cpus=a.cpus, device=a.emulate, loss=a.loss, rate=dev.link,
                     rdt=a.emulate != "host" and not a.pad_sleep, share=share)
    if a.pad_sleep:
        cfg["emulation"]["burn"] = True
    shim = Shim(d)
    with h.up(shim, cfg) as st:
        if a.pad_sleep:
            slot, most = (placement_slept(st["topo"], a.N, a.stages * a.P, a.P, len(a.prompt)) if share < 1
                          else (list(range(a.N)), 1))
            shared, pairs = 0, []
            shim.log(f"placement (padding slept): a stage's nodes spread over the threads, at most {most} on one; "
                     f"a burner on each of {len(st['topo']['burn'])} threads")
        else:
            slot, shared, pairs = (placement(st["topo"], a.N, a.stages * a.P, a.P, len(a.prompt)) if share < 1
                                   else (list(range(a.N)), 0, []))
        if a.N > a.stages * a.P and not a.pad_sleep:
            shim.log(f"placement: stages' first nodes on a core with another node of their stage: {shared}")
        if pairs:
            shim.log(f"placement: two nodes of a stage, neither a first one, on one thread: {len(pairs)} threads ("
                     + ", ".join(f"{n1}+{n2}" for n1, n2 in pairs) + ")")
        where = {s: i for i, s in enumerate(slot)} | {c: c for c in range(a.N, n)}     # the clients'
        (d / "network.json").write_text(json.dumps(
            {"nodes": [{"process": where.get(s), **{k: x[k] for k in ("id", "ns", "ip", "cpus")}}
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
    """Each node process's memory while the requests run, every interval s: its peak resident
    memory (VmHWM; reset when every node is ready, with /proc/<pid>/clear_refs), what is resident now,
    and, emulated, its cgroup's anonymous, socket and kernel memory, and their sum at one look (what
    the device's memory has to hold; the model's pages are the host's ramdisk's, not the node's), and
    at the end the cgroup's own peak since it was made (its shard's read included), how often it
    reached memory.max and how long its tasks stalled on memory (memory.events, memory.pressure's full
    total). A process started during the run (a restart) is not reset: its peak holds its shard's read.
    Rows go to mem.tsv (with the cgroup's file pages, and the dirty among them) when something moved
    by a quarter MiB."""

    def __init__(self, run, interval=0.5):
        self.run, self.interval = run, interval
        self.most = {}          # (node, pid) -> [hwm, rss, anon, sock, kernel, their sum at one look, file, dirty]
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
        """the summary: the most of every node reset when all were ready, the stage it is in, and the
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
                out.append(f"  memory, {name}: the most {v[k] / MIB:.1f} MiB (node {i}, stage {stage_of(a, i)}), "
                           f"median {xs[len(xs) // 2] / MIB:.1f}")
            loaded = sorted(self.first[k] for k in ready)
            out.append(f"  memory once loaded (resident at the first look): {loaded[0] / MIB:.1f}-"
                       f"{loaded[-1] / MIB:.1f} MiB")
        peaks = {i: v for i, v in self.cg_peak.items() if v}
        if peaks:
            i, v = max(peaks.items(), key=lambda e: e[1])
            out.append(f"  memory, the cgroup's peak since it was made (the shard's read included): the most "
                       f"{v / MIB:.1f} MiB (node {i}, stage {stage_of(a, i)})")
        if self.cg_stall:
            i, v = max(self.cg_stall.items(), key=lambda e: e[1][1])
            at_max = sum(1 for x in self.cg_stall.values() if x[0])
            over = sum(1 for x in self.cg_stall.values() if x[1] >= 1000000)
            out.append(f"  memory, cgroups that reached memory.max: {at_max} of {len(self.cg_stall)} "
                       f"(the most {max(x[0] for x in self.cg_stall.values())} times); stalled on memory "
                       f"(memory.pressure, full, since made): the most {v[1] / 1e6:.1f} s (node {i}, stage "
                       f"{stage_of(a, i)}), {over} nodes 1 s or more")
        for (i, pid), v in sorted(self.most.items()):
            if pid not in self.reset_pids:
                cg = f", anonymous {v[2] / MIB:.1f}, socket {v[3] / MIB:.1f}" if self.run.place.cgroup(i) else ""
                out.append(f"  memory of node {i} started during the run (pid {pid}, its shard's read included): "
                           f"peak {v[0] / MIB:.1f} MiB{cg}")
        return out


COUNT_RES = {
    "net": re.compile(r"messages in: (\d+) tcp, (\d+) udp, (\d+) multicast, (\d+) bytes; out: (\d+) tcp, (\d+) udp, "
                      r"(\d+) multicast, (\d+) bytes; dropped going out (\d+)"),
    "protocol": re.compile(r"values pushed (\d+) \((\d+) bytes\), by rule L (\d+) \((\d+) bytes\) in (\d+) times; "
                           r"answered (\d+) \((\d+) bytes\); checkpoints pushed (\d+) \((\d+) bytes\), answered (\d+) "
                           r"\((\d+) bytes\); pulls (\d+) \(at once (\d+) times; names: partial sums (\d+), "
                           r"inputs (\d+), tokens (\d+)\); said no (\d+); "
                           r"values kept at most (\d+) bytes"),
    "times": re.compile(r"steps: decode (\d+) \(computing ([\d.]+) s, at all-reduces ([\d.]+) s, for the CPU "
                        r"([\d.]+) s\); "
                        r"prompt (\d+) of (\d+) tokens \(computing ([\d.]+) s, at all-reduces ([\d.]+) s, for the CPU "
                        r"([\d.]+) s\)(?:; late ([\d.]+) s)?"),
}
COUNT_NAMES = {
    "net": ("in_tcp", "in_udp", "in_mc", "in_bytes", "out_tcp", "out_udp", "out_mc", "out_bytes", "dropped"),
    "protocol": ("pushed", "pushed_bytes", "pushed_rule_l", "pushed_rule_l_bytes", "rule_l_times",
             "answered", "answered_bytes",
             "checkpoints_pushed", "checkpoints_pushed_bytes", "checkpoints_answered", "checkpoints_answered_bytes",
             "pulls", "pulls_at_once",
             "pulled_partials", "pulled_inputs", "pulled_tokens", "said_no", "values_kept_most"),
    "times": ("decode_steps", "decode_compute_s", "decode_allreduce_s", "decode_cpu_s", "prompt_steps", "prompt_tokens",
              "prompt_compute_s", "prompt_allreduce_s", "prompt_cpu_s", "late_s"),
}


def counts_of(log):
    """a node's last counts lines (both kinds), {name: number}; a restarted node's are its last process's"""
    out = {}
    for kind, rx in COUNT_RES.items():
        last = None
        for m in rx.finditer(log):
            last = m
        if last:
            out.update(zip(COUNT_NAMES[kind], (0.0 if x is None else float(x) if "." in x else int(x)
                                               for x in last.groups()), strict=True))
    return out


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


# ---------------------------------------------------------------- the run

class Run:
    def __init__(self, a):
        self.a = a
        stamp = time.strftime("%m%d-%H%M%S")
        self.dir = RUNS / (stamp + (f"-{a.name}" if a.name else ""))
        self.dir.mkdir(parents=True)
        self.nodes = {}
        self.clients = {}       # request (from 0) -> its client's process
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
        self.nodes[i] = self.place.popen(i, [self.a.bin / "compute-node", "--plan", self.plan, "--id", i], log)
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
            ready = [i for i in range(self.a.N) if "ready on shard" in self.node_log(i)]
            dead = [i for i, p in self.nodes.items() if p.poll() is not None]
            if dead:
                sys.exit(f"experiments.run: node(s) {dead} ended before being ready (see {self.dir})\n" +
                         "\n".join(self.how_ended(i) for i in dead))
            if len(ready) == self.a.N:
                return time.time() - t0
            if time.time() - t0 > timeout:
                sys.exit(f"experiments.run: {self.a.N - len(ready)} node(s) not ready after {timeout} s "
                         f"(see {self.dir})")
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
    rest = lines.get("recomputations", "0 assigns 0").split()
    same = toks == want
    first = next((k for k in range(min(len(toks), len(want))) if toks[k] != want[k]), None)
    gaps = [b - a for a, b in zip(ms, ms[1:], strict=False)]
    longest = max(range(len(gaps)), key=lambda k: gaps[k]) if gaps else None
    return {"same": same, "n": len(toks), "first_diff": first, "first_ms": ms[0] if ms else None,
            "rate": (len(ms) - 1) / ((ms[-1] - ms[0]) / 1000) if len(ms) > 1 and ms[-1] > ms[0] else 0,
            "pause_ms": max(gaps) if gaps else 0, "pause_at": longest + 1 if longest is not None else None,
            "recomputations": int(rest[0]), "assigns": int(rest[2])}


def ended_by(sig, frame):
    """Ctrl-C, SIGTERM, SIGHUP: out through every finally (the processes killed, the emulator down); a
    second signal does not cut that short"""
    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, signal.SIG_IGN)
    os.write(2, f"experiments.run: {signal.Signals(sig).name}: stopping every process\n".encode())
    raise SystemExit(128 + sig)


def main(argv=None):
    a = options(argv)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, ended_by)
    prompts = [prompt_tokens(s, a.model) for s in a.prompt]
    want = references(a.model, a.P, a.chunk_len, a.n_gen, prompts, a.threads, a.bin)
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
        for i in range(a.N):        # the nodes' storage: checkpoints can be large, however the run ended
            shutil.rmtree(r.dir / f"n{i}" / "checkpoints", ignore_errors=True)
        if a.emulate:
            from emulator import give_back
            give_back(r.dir, RUN_REF)
    return 0 if ok else 1


def step_times(a, counts):
    """where a step's time goes (the nodes' times lines): each stage's nodes averaged (by their home
    shard's stage), summed over the stages, as the first phase's analysis.analyze did; per token"""
    out = []
    for kind, steps, per in (("decode", "decode_steps", "decode_steps"), ("prompt", "prompt_steps", "prompt_tokens")):
        comp = allreduce = cpu = 0.0
        stages = 0
        for g in range(a.stages):
            ns = [c for i, c in counts.items() if stage_of(a, i) == g and c.get(steps)]
            if ns:
                stages += 1
                comp += sum(c[f"{kind}_compute_s"] / c[per] for c in ns) / len(ns)
                allreduce += sum(c[f"{kind}_allreduce_s"] / c[per] for c in ns) / len(ns)
                cpu += sum(c[f"{kind}_cpu_s"] / c[per] for c in ns) / len(ns)
        if stages:
            out.append(f"  a {kind} token's time, each stage's nodes averaged, summed over {stages} stages: computing "
                       f"{comp:.2f} s, at all-reduces {allreduce:.2f} s, then for the CPU (another request's step on "
                       f"it) {cpu:.2f} s (the rest of the token's time: between steps)")
    late = {i: c["late_s"] / (c["decode_compute_s"] + c["prompt_compute_s"]) for i, c in counts.items()
            if c.get("late_s") is not None and c.get("decode_compute_s", 0) + c.get("prompt_compute_s", 0) > 0}
    if a.pad_sleep and late:
        comp = sum(c["decode_compute_s"] + c["prompt_compute_s"] for c in counts.values() if "late_s" in c)
        worst = max(late, key=late.get)
        out.append(f"  padding slept, woken after the work was due: {sum(c.get('late_s', 0) for c in counts.values()):.2f}"
                   f" s of {comp:.1f} s computing ({sum(c.get('late_s', 0) for c in counts.values()) / comp:.2%}); "
                   f"the most a node {late[worst]:.2%} (node {worst}); nodes over 1%: "
                   f"{sum(1 for v in late.values() if v > 0.01)}")
    return out


def run(a, r, prompts, shim):
    """The run: the nodes started, the clients once every node is ready (those of --start at their time), the
    faults when due; every process killed at the end however it ends. What it saw, for report()."""
    where = f"emulated {a.emulate}" if a.emulate else "on this host"
    print(f"experiments.run: {a.stages} x {a.P} shards, {a.N} nodes {where}, {len(prompts)} request(s): "
          f"{r.dir}", flush=True)
    for i in range(a.N):
        r.start_node(i)
    try:
        took = r.wait_ready()
        print(f"  every node ready after {took:.1f} s", flush=True)
        if shim is not None:
            from emulator import harness as h
            noise = h.Noise(shim, r.place.st, "requests")
        else:
            noise = nullcontext()
        with MemWatch(r) as mem, noise:
            def start_client(k):
                (r.dir / f"prompt{k}.txt").write_text(" ".join(map(str, prompts[k])) + "\n")
                cid = a.N + k
                cmd = [a.bin / "client", "--plan", r.plan, "--id", cid, "--ip", r.place.ip(cid),
                       "--port", BASE_PORT + cid, "--req-id", k + 1, "--prompt", r.dir / f"prompt{k}.txt",
                       "--n-gen", a.n_gen, "--out", r.dir / f"client{k}.out", "--timeout", a.timeout]
                r.clients[k] = r.place.popen(cid, cmd, open(r.dir / f"client{k}.log", "w"))

            for k in range(len(prompts)):
                if k not in a.start:
                    start_client(k)
            t0 = time.time()
            print(f"  the clients start at {r.log_time():.1f} s in the logs (the times below are since then)",
                  flush=True)
            pending = list(a.faults)
            while len(r.clients) < len(prompts) or any(c.poll() is None for c in r.clients.values()):
                now = time.time() - t0
                for k, t in a.start.items():
                    if k not in r.clients and now >= t:
                        print(f"  at {now:.1f} s ({r.log_time():.1f} s in the logs): request {k + 1} starts",
                              flush=True)
                        start_client(k)
                due = []
                while pending and pending[0][0] <= now:
                    due.append(pending.pop(0))
                for what in dict.fromkeys(w for _, w, _ in due):
                    ids = [i for _, w, i in due if w == what]
                    print(f"  at {now:.1f} s ({r.log_time():.1f} s in the logs): {what} node{'s' * (len(ids) > 1)} "
                          f"{set_text(ids)}", flush=True)
                for _, what, i in due:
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
    """the summary's lines and the verdict: every request's tokens against the reference, no node
    WRONG, none ended by itself, every fault happened; then the memory, what the nodes sent and pulled,
    a token's time, the shards fetched and loaded"""
    wrong = [line for i in range(a.N) for line in r.node_log(i).splitlines() if "WRONG" in line]
    crashed, pending = seen["crashed"], seen["pending"]
    ok = not wrong and not crashed
    lines = []
    for k in range(len(prompts)):
        s = summary_of(r.dir / f"client{k}.out", want[k])
        if a.stops:             # it must stop: fewer tokens than asked for, each the reference's
            good = s["first_diff"] is None and s["n"] < len(want[k])
        else:
            good = s["same"]
        ok = ok and good
        verdict = ("same" if s["same"] else f"DIFFERENT from token {s['first_diff']}" if s["first_diff"] is not None
                   else f"{s['n']} of {len(want[k])} tokens, the reference's")
        if a.stops:
            verdict += " (stopped, as it must)" if good else " (it must stop)"
        per = f"{1 / s['rate']:.2f} s a token" if s["rate"] else "-"
        lines.append(f"  request {k + 1} ({len(prompts[k])} prompt tokens, {a.prompt[k]}): {verdict}; first token "
                     f"after {s['first_ms'] or 0:.0f} ms, then {per}, longest pause {s['pause_ms']:.0f} ms (before "
                     f"token {s['pause_at']}); recomputations {s['recomputations']}, shards assigned {s['assigns']}")
    lines.append(f"  nodes' WRONG lines: {len(wrong)}" + (f" (first: {wrong[0]})" if wrong else ""))
    if crashed:
        lines.append(f"  nodes that ended by themselves: {crashed} (see their logs)")
    if seen["oom"]:
        lines.append(f"  nodes killed for memory (their cgroup's oom_kill): {seen['oom']}")
    lines += seen["mem"].lines(a)
    # what the nodes sent and pulled (their last counts lines), and the shards fetched and loaded during the run
    counts = {i: counts_of(r.node_log(i)) for i in range(a.N)}
    with open(r.dir / "counts.tsv", "w") as f:
        names = [n for kind in ("net", "protocol", "times") for n in COUNT_NAMES[kind]]
        f.write("node\t" + "\t".join(names) + "\n")
        for i, c in counts.items():
            f.write(f"{i}\t" + "\t".join(str(c.get(n, "")) for n in names) + "\n")
    tot = {n: sum(c.get(n, 0) for c in counts.values()) for n in names}
    lines.append(f"  sent, all nodes: {tot['out_bytes'] / 1e6:.1f} MB ({tot['out_tcp']} tcp, {tot['out_udp']} udp, "
                 f"{tot['out_mc']} multicast), dropped going out {tot['dropped']}")
    lines.append(f"  values pushed {tot['pushed']} ({tot['pushed_bytes'] / 1e6:.1f} MB), "
                 f"by rule L {tot['pushed_rule_l']} ({tot['pushed_rule_l_bytes'] / 1e6:.2f} MB, "
                 f"{tot['rule_l_times']} times); answered {tot['answered']} "
                 f"({tot['answered_bytes'] / 1e6:.1f} MB); checkpoints pushed {tot['checkpoints_pushed']} "
                 f"({tot['checkpoints_pushed_bytes'] / 1e6:.1f} MB), answered {tot['checkpoints_answered']}")
    kept = max((c.get("values_kept_most", 0) for c in counts.values()), default=0)
    lines.append(f"  pulls {tot['pulls']} (at once {tot['pulls_at_once']} times; names: partial sums "
                 f"{tot['pulled_partials']}, inputs {tot['pulled_inputs']}, tokens {tot['pulled_tokens']}); said no "
                 f"{tot['said_no']}; values kept at most {kept / 1e6:.2f} MB a node")
    lines += step_times(a, counts)
    # the shards loaded after the first (each node loads its home shard at the start), and those fetched
    for i in range(a.N):
        evs = shard_events(r.node_log(i))
        if len(evs) > 1 or r.started.get(i, 1) > 1:
            lines.append(f"  node {i}: " + "; ".join(
                f"{w} shard {q}" + (f" from node {f}" if f >= 0 else "") + f" in {sec:.1f} s" +
                (f" ({gib:.2f} GiB, {gib * 1073.741824 / sec:.0f} MB/s)" if gib and sec else "")
                for w, q, sec, f, gib in evs))
    if pending:     # the run ended first: it did not test what it was asked to
        ok = False
        lines.append("  faults that never happened (the requests ended first): " +
                     ", ".join(f"{what}:{i}@{t:g}" for t, what, i in pending))
    if shim is not None:
        shim.lines, shim.quiet = [], True
        from emulator import harness as h
        h.log_noise(shim)
        lines += ["  " + line for line in shim.lines]
    lines.append(f"{'PASS' if ok else 'FAIL'}: {r.dir} ({seen['took']:.1f} s of requests)")
    return ok, "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
