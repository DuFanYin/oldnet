"""Run the engine on nodes and a client (in the swarm container).

  docker exec swarm uv run -m engine.run --local 2 --check              # processes in the container
  docker exec -u root swarm uv run -m engine.run --nodes 8 --check      # emulated nodes

--local N: N node processes in the container itself, on 127.0.0.1 (fast to try, no emulation).
--nodes N: N emulated nodes as in the baseline (sim.harness.pi_nodes: one thread each, resctrl caps
at the device's bandwidth / its time dilation, 2 MB of L3, the memory a node gets on the device, one
switch with links of the device's rate and 0.2 ms; sim/devices.py);
nothing may be up before. The client runs in node 0. Request i gets engine.check's prompt i mod 4;
--check compares every request's tokens with llama.cpp's for its prompt
(runs/ref/<model>-<llama.cpp commit>[-p<k>]/tokens.txt, made by engine.check); the exit code says
whether they match bit for bit. Output: runs/engine/<name>-<time>/ (plan, results, traces), which
engine.analyze reads.

--device pi5 (the default with --nodes), pi4: the nodes' memory bandwidth is the device's and they
pad their CPU work to its speed (sim/devices.py, the design notes); host: the CPU stays
at the host's (a Pi 5's bandwidth).
--split-layers P: groups of P nodes, every layer split over the nodes of its group
(the design notes). Emulated nodes send their partial results to their group by
multicast (--sync multicast, the default; the design notes), local ones over TCP.
Summing in another order than llama.cpp, the tokens are not llama.cpp's: --check then compares
with the same split in one process (engine.check.split_ref), bit for bit, and reports how far the
tokens follow llama.cpp's.
--copies R: every seat (a split group's rank) held by R nodes: the first does its work, the others
follow it and take over when it goes (the design notes); the layout is that of N / R
nodes. --store C: every node also stores the shares of the next C - 1 seats, and loads one when a
seat loses all its nodes; --storage-mbs, --netcopy-mbs: reading a share from storage, copying one to
another node (emulated MB/s; default as fast as the host); --target: nodes a seat should have.
--faults FILE (or --fault "at 2 kill 3", repeatable): what goes wrong while it generates
(engine/faults.py); --check then also checks the seats' states, one primary per seat and
generation, and that a node cut off and back stops.
--topology tree, leaf-spine, ring (emulated nodes; default star): access switches of --leaf-size nodes
joined as sim/network.py builds them, a split group under one switch (its multicast is not routed).
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from engine import BUILD, LLAMA, MODEL, analyze, faults
from engine import plan as planmod
from engine.check import LONG_PROMPTS, PROMPTS, no_core, ref_dir, ref_dir_long, ref_tokens, split_ref
from sim import cgroup, network
from sim import harness as h
from sim.devices import DEVICES, cpu_padding

PORT = 7100
MULTICAST_PORT = 7200
BEAT_MS = 100               # heartbeats between a seat's nodes, emulated ms (the design notes)
CLIENT_PORT = 7300
STALL_BEATS = 30            # the client asks who the owner is after this long without a word
NODE_OVERHEAD = 128 << 20   # a node's memory beyond the plan's weights and cache: the process, its
                            # graphs (at most about 90 MiB measured; the design notes, 0.3)


def options():
    ap = argparse.ArgumentParser(prog="engine.run", description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--local", type=int, metavar="N", help="N node processes in the container")
    g.add_argument("--nodes", type=int, metavar="N", help="N emulated nodes")
    ap.add_argument("--split", choices=("bytes", "layers"), default="bytes")
    ap.add_argument("--heads", type=int, default=None,
                    help="nodes holding rows of the output head (0: the last node with layers holds it; "
                         "default: the fastest layout)")
    ap.add_argument("--threads", type=int, default=0, help="per node (default: 1 emulated, 4 local)")
    ap.add_argument("--n-gen", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--requests", type=int, default=1, help="requests, given the reference prompts in turn")
    ap.add_argument("--context", type=int, default=0, metavar="N",
                    help="speed only: one request of N prompt tokens, the first long prompt's tokens repeated "
                         "(no --check)")
    ap.add_argument("--prompts", choices=("short", "long"), default="short",
                    help="engine.check's short prompts, or its long ones (contexts over 2048; their references "
                         "use one thread, so --threads 1)")
    ap.add_argument("--check", action="store_true", help="tokens must equal llama.cpp's")
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--split-layers", type=int, default=0, metavar="P",
                    help="every layer split over P nodes (groups of P nodes; default: not split)")
    ap.add_argument("--copies", type=int, default=1, metavar="R",
                    help="split layers: nodes holding each position (the layout of N / R nodes; default 1)")
    ap.add_argument("--store", type=int, default=1, metavar="C",
                    help="with copies: shares a node stores, its seat's and the next C - 1 (default 1)")
    ap.add_argument("--storage-mbs", type=float, default=0, metavar="MB/S",
                    help="reading a share from storage, emulated (default: the host's)")
    ap.add_argument("--netcopy-mbs", type=float, default=0, metavar="MB/S",
                    help="copying a share to another node's storage, emulated (default: at once)")
    ap.add_argument("--target", type=int, default=0, help="nodes a seat should have (default: --copies)")
    ap.add_argument("--faults", type=Path, default=None, metavar="FILE", help="a fault scenario (engine/faults.py)")
    ap.add_argument("--fake-leaves", action="store_true",
                    help="local, with copies: tell the nodes copy k hangs off access switch k mod 2 (to test what "
                         "they decide by switch; the processes share one network)")
    ap.add_argument("--fault", action="append", default=[], metavar="LINE",
                    help='a scenario line, e.g. "at 2 kill 3" (repeatable)')
    ap.add_argument("--placement", choices=("ccd", "spread"), default=None,
                    help="emulated nodes: both threads of a core in turn (ccd), or one thread of every core first "
                         "(default: spread with split layers, whose nodes compute at once, else ccd)")
    ap.add_argument("--device", choices=tuple(DEVICES), default=None,
                    help="what the nodes are: memory bandwidth, CPU speed, network port, memory, time dilation "
                         "(sim/devices.py; default: pi5 with --nodes, host with --local)")
    ap.add_argument("--dilation", type=float, default=None, metavar="F",
                    help="emulated nodes: time dilation instead of the device's (1: the host's speed; for testing "
                         "what the nodes do, not how fast a device would do it)")
    ap.add_argument("--no-rdt", action="store_true",
                    help="emulated nodes: no memory bandwidth cap (resctrl gives 15 groups a CCD: more nodes a CCD "
                         "need this; for testing what the nodes do, not how fast)")
    ap.add_argument("--cpu-ratio", default=None, metavar="OPS,SW",
                    help="instead of the device's: how much slower than a host thread a node does graph ops and "
                         "the rest")
    ap.add_argument("--node-mem", type=float, default=None, metavar="GIB",
                    help="emulated nodes: memory limit per node (default the device's: what a node gets on it)")
    ap.add_argument("--cpus", default=h.CCD0,
                    help=f"emulated nodes: the host CPUs they may use (default {h.CCD0}, CCD 0; the host is "
                         "shared, so more is a deliberate choice)")
    ap.add_argument("--initcwnd", type=int, default=0,
                    help="emulated nodes: TCP's initial congestion and receive window (default Linux's)")
    ap.add_argument("--sync", choices=("multicast", "tcp"), default=None,
                    help="split layers: partial results to the group by multicast (default with --nodes) or to "
                         "each node over TCP (the only way with --local)")
    ap.add_argument("--link", default=None, metavar="RATE,DELAY",
                    help="emulated nodes: every access link's rate and delay, e.g. 10gbit,0.05ms (default 1gbit,0.2ms)")
    ap.add_argument("--topology", choices=network.TOPOLOGIES, default="star",
                    help="emulated nodes: how the access switches connect (sim/network.py; default one switch)")
    ap.add_argument("--leaf-size", type=int, default=0, metavar="N",
                    help="emulated nodes, not a star: nodes per access switch (a split group's must fit in one)")
    ap.add_argument("--spines", type=int, default=2, metavar="K", help="leaf-spine: spine switches (default 2)")
    ap.add_argument("--fabric", default=None, metavar="RATE,DELAY",
                    help="emulated nodes, not a star: links between switches (default 10gbit,0.3ms)")
    ap.add_argument("--loss", default=None, metavar="PCT",
                    help="emulated nodes: packets lost on every access link, e.g. 1%% (default none)")
    a = ap.parse_args()

    a.n = a.local or a.nodes
    a.R = a.copies
    if a.R < 1 or a.n % a.R or (a.R > 1 and not a.split_layers):
        ap.error("--copies R: R >= 1 dividing the nodes, with --split-layers")
    a.S = a.n // a.R            # positions: what the layout spreads over
    text = (a.faults.read_text() + "\n" if a.faults else "") + "\n".join(a.fault)
    try:
        sc = faults.parse_scenario(text)
    except ValueError as e:
        ap.error(str(e))
    a.scenario, a.client_node, a.converge, a.chaos = sc.faults, sc.client, sc.converge, sc.chaos
    if a.chaos is not None and a.client_node is None:
        a.client_node = 0           # the faults at random leave the client's node alone
    if (a.scenario or a.chaos) and a.R < 2 and a.store < 2:
        ap.error("--faults: with --copies 2 or more (or --store 2 or more)")
    if any(f.action in ("kill", "cut", "heal", "stop") and f.args[0] >= a.n for f in a.scenario):
        ap.error("--faults: a node beyond the plan")
    if a.local and sc.switches():
        ap.error("--faults: switches and links are an emulated network's (not --local)")
    a.threads = a.threads or (4 if a.local else 1)
    a.P = a.split_layers
    a.placement = a.placement or ("spread" if a.P else "ccd")
    a.device = a.device or ("pi5" if a.nodes else "host")
    a.cpu = DEVICES[a.device].cpu
    a.node_mem = a.node_mem or DEVICES[a.device].memory_mib / 1024
    if a.cpu_ratio:
        if not a.cpu:
            ap.error("--cpu-ratio needs a device whose CPU is emulated")
        try:
            a.cpu = tuple(float(x) for x in a.cpu_ratio.split(","))
        except ValueError:
            a.cpu = ()
        if len(a.cpu) != 2 or min(a.cpu) < 1:
            ap.error("--cpu-ratio OPS,SW: two factors of 1 or more")
    if a.P and (a.P < 2 or a.S % a.P or a.heads is not None or (a.check and a.prompts == "long")):
        ap.error("--split-layers P: P >= 2 dividing the nodes, no --heads (the last group holds the head), "
                 "and --check with the short prompts")
    if a.context:
        if a.check or a.requests != 1:
            ap.error("--context makes one request and checks nothing")
        a.prompts = "long"
    a.sync = a.sync or ("multicast" if a.nodes and a.P else "tcp")
    if a.sync == "multicast" and not (a.nodes and a.P):
        ap.error("--sync multicast: split layers on emulated nodes")
    if a.loss and not a.nodes:
        ap.error("--loss: emulated nodes")
    a.rate, a.delay = DEVICES[a.device].link, None      # the device's port; the delay of tree32's links
    if a.link:
        if not a.nodes or a.link.count(",") != 1:
            ap.error("--link RATE,DELAY: emulated nodes, e.g. 10gbit,0.05ms")
        a.rate, a.delay = a.link.split(",")
    if a.topology != "star":
        if not a.nodes or a.leaf_size < 1 or a.n % a.leaf_size or (a.P and a.leaf_size % a.P):
            ap.error("--topology: emulated nodes, --leaf-size dividing them and divided by --split-layers "
                     "(a split group under one access switch: its multicast is not routed)")
    elif a.leaf_size or a.fabric:
        ap.error("--leaf-size, --fabric: a topology other than star")
    a.fabric_link = None
    if a.fabric:
        if a.fabric.count(",") != 1:
            ap.error("--fabric RATE,DELAY, e.g. 10gbit,0.3ms")
        a.fabric_link = dict(zip(("rate", "delay"), a.fabric.split(","), strict=True))
    if a.prompts == "long" and a.check and a.threads != 1:
        ap.error("the long prompts' references use one thread (attention splits the cache over the threads "
                 "from 512 positions on): --threads 1")
    return a


def references(a):
    """[(prompt, llama.cpp's greedy tokens)], request i getting the (i mod n)-th, and the context the
    nodes hold"""
    dirs = ([ref_dir(a.model, k) for k in range(len(PROMPTS))] if a.prompts == "short" else
            [ref_dir_long(a.model, k) for k in range(len(LONG_PROMPTS))])
    for d in dirs:
        if not (d / "tokens.txt").exists():
            sys.exit(f"engine.run: no {d}/tokens.txt: run engine.check{' --long' if a.prompts == 'long' else ''} first")
    refs = [ref_tokens(d) for d in dirs]
    if a.context:
        base = refs[0][0]
        refs = [((base * (a.context // len(base) + 1))[:a.context], [])]
    if a.check and a.n_gen > min(len(g) for _, g in refs):
        sys.exit(f"engine.run: --check: llama.cpp's references have only {min(len(g) for _, g in refs)} tokens")
    used = refs[:min(a.requests, len(refs))]
    return refs, max(2048, (max(len(p) for p, _ in used) + a.n_gen + 255) // 256 * 256)


def run_name(a, rows):
    name = f"{'local' if a.local else 'emu'}{a.n}-{a.split}"
    name += f"-s{a.P}" if a.P else f"-h{len(rows)}" if rows else ""
    name += f"-c{a.R}" if a.R > 1 else ""
    name += f"-store{a.store}" if a.store > 1 else ""
    name += "".join(f"-{f.action}{f.args[0]}" for f in a.scenario[:4]) + ("-more" if len(a.scenario) > 4 else "")
    if a.chaos:
        name += f"-chaos{a.chaos['seed']}"
    name += f"-cwnd{a.initcwnd}" if a.initcwnd else ""
    name += "-mcast" if a.sync == "multicast" else ""
    name += f"-loss{a.loss.rstrip('%')}" if a.loss else ""
    name += f"-link{a.rate}-{a.delay}" if a.link else ""
    if a.topology != "star":
        name += f"-{a.topology}{a.leaf_size}" + (f"x{a.spines}" if a.topology == "leaf-spine" else "")
        name += f"-fabric{a.fabric_link['rate']}-{a.fabric_link['delay']}" if a.fabric_link else ""
    name += "-spread" if a.placement == "spread" else ""
    name += f"-ctx{a.context}" if a.context else "-long" if a.prompts == "long" else ""
    if a.device != "host":
        name += f"-{a.device}" + (f"r{a.cpu[0]:g}-{a.cpu[1]:g}" if a.cpu_ratio else "")
    return name


class Run:
    """One run: the layout, the requests and what they must give, the nodes and the client."""

    def __init__(self, a):
        self.a = a
        self.refs, self.ctx = references(a)
        if a.nodes:
            h.needs_root_and_nothing_up("engine.run")
        self.c = planmod.costs(a.model)
        if a.P:
            self.ranges, self.rows = planmod.split_layout(self.c, a.S, a.P)
        else:
            self.ranges, self.rows = planmod.layout(self.c, a.n, a.split, a.heads)
        self.t = h.Test(run_name(a, self.rows), "engine")
        self.procs, self.outs, self.inj = {}, {}, None

    def record(self):
        """log and record the run's settings and plan; returns the most a node stores (bytes)"""
        a, t, c = self.a, self.t, self.c
        t.log(f"### engine {t.name}: {time.strftime('%Y-%m-%d %H:%M:%S')}; {a.requests} request(s), {a.n_gen} tokens, "
              f"concurrency {a.concurrency}, {a.threads} thread(s) per node")
        t.data.update({"llama.cpp": h.git_version(LLAMA), "nodes": a.n, "copies": a.R,
                       "split": a.split, "prompts": a.prompts, "ctx": self.ctx, "context": a.context or None,
                       "split_layers": a.P or None, "concurrency": a.concurrency, "requests": a.requests,
                       "n_gen": a.n_gen, "placement": a.placement if a.nodes else None,
                       "cpus": a.cpus if a.nodes else None, "node_mem_gib": a.node_mem if a.nodes else None,
                       "device": a.device, "cpu_ratio": list(a.cpu) if a.cpu else None,
                       "mem_bw": DEVICES[a.device].mem_bw, "sync": a.sync if a.P else None,
                       "loss": a.loss, "link": a.link})
        ranges, rows = self.ranges, self.rows
        if a.P:
            reads = planmod.split_nodes(c, ranges, rows, a.P)
            stored = planmod.split_nodes(c, ranges, rows, a.P, "stored", self.ctx)
            copies = f", {a.R} copies of each" if a.R > 1 else ""
            t.log(f"plan: {len(ranges)} group(s) of {a.P} nodes{copies}, layers " +
                  ", ".join(f"{x}-{y}" for x, y in ranges) +
                  "; head rows of the last group's nodes " + ", ".join(f"{lo}-{hi}" for lo, hi in rows))
        else:
            reads = planmod.node_reads(c, ranges, rows)
            stored = planmod.node_stored(c, ranges, rows, self.ctx)
            t.log("plan: layers " + ", ".join(f"{x}-{y}" for x, y in ranges) +
                  ("; head rows " + ", ".join(f"{lo}-{hi}" for lo, hi in rows) if rows else "; head on the last"))
        t.log(f"per-token read per node: {' '.join(f'{x / 2**20:.0f}' for x in reads)} MiB; weights and the cache "
              f"of {self.ctx} tokens up to {max(stored) / 2**30:.2f} GiB")
        t.data["plan"] = {"ranges": ranges, "head_rows": rows, "read_mib": [round(x / 2**20, 1) for x in reads]}
        return max(stored)

    def requests(self):
        """write the requests; what they must give with --check: llama.cpp's tokens, or with split layers
        the same split's in one process"""
        a = self.a
        self.want = self.refs
        if a.P and a.check:
            self.want = [split_ref(ref_dir(a.model, k), a.model, a.P) for k in range(min(a.requests, len(self.refs)))]
        self.reqfile = self.t.out / "requests.txt"
        self.reqfile.write_text("".join(" ".join(map(str, self.want[i % len(self.want)][0])) + "\n"
                                        for i in range(a.requests)))
        (self.t.out / "trace").mkdir()

    def client_args(self, plan, entry, listen, dilation):
        a = self.a
        return ["--plan", plan, "--node", entry, "--listen", listen, "--requests", self.reqfile, "--n-gen", a.n_gen,
                "--concurrency", a.concurrency, "--stall-ms", int(STALL_BEATS * BEAT_MS * dilation),
                "--out", self.t.out / "results.txt"]

    def draw_chaos(self, leaves):
        """a "chaos" line's faults, drawn now that the nodes' switches are known (engine/faults.py)"""
        a = self.a
        if a.chaos:
            a.scenario = faults.chaos(a.chaos, a.n, a.S, leaves, avoid={a.client_node})
            self.t.log(f"chaos: {len(a.scenario)} fault events drawn (seed {a.chaos['seed']}, about every "
                       f"{a.chaos['every']:g} s until {a.chaos['until']:g} s, kinds {','.join(a.chaos['kinds'])})")

    def client_node(self, leaves):
        """the node the client runs in (emulated) and sends its requests to: the scenario's, else the
        first it leaves alone"""
        a = self.a
        if a.client_node is not None:
            return a.client_node
        hit = faults.nodes_hit(a.scenario, leaves)
        return next(n for n in range(a.n) if n not in hit)

    def write_plan(self, addrs, dilation, leaves=None):
        a, path = self.a, self.t.out / "plan.txt"
        planmod.write(path, a.model, self.c, self.ranges, self.rows, addrs, ctx=self.ctx, threads=a.threads,
                      trace=self.t.out / "trace", P=a.P, pad=cpu_padding(a.device, dilation, a.cpu),
                      multicast=MULTICAST_PORT if a.sync == "multicast" else 0, leaves=leaves,
                      survival={"copies": a.R, "beat_ms": BEAT_MS * dilation, "store": a.store,
                                "storage_mbs": a.storage_mbs / dilation, "netcopy_mbs": a.netcopy_mbs / dilation,
                                "target": a.target} if a.R > 1 or a.store > 1 else None)
        return path

    def local(self):
        """the nodes as processes in the container, on 127.0.0.1; the client a process of its own"""
        t, n = self.t, self.a.n
        leaves = [(i // self.a.S) % 2 for i in range(n)] if self.a.fake_leaves else [0] * n
        plan = self.write_plan([("127.0.0.1", PORT + i) for i in range(n)], 1, leaves)
        outs = {}
        for i in range(n):
            outs[i] = t.out / f"node{i}.out"
            with open(outs[i], "w") as fh:
                self.procs[i] = subprocess.Popen([str(BUILD / "swarm-node"), "--plan", str(plan), "--id", str(i)],
                                                 stdout=fh, stderr=subprocess.STDOUT, preexec_fn=no_core)
        wait_ready(outs, self.procs)
        self.outs = outs
        entry = self.client_node(leaves)
        self.draw_chaos(leaves)
        self.inj = faults.Injector(self.a.scenario, faults.Local(self.procs), leaves, t.log)
        t0 = time.monotonic()
        cl = subprocess.Popen([str(BUILD / "swarm-client"),
                               *map(str, self.client_args(plan, entry, f"127.0.0.1:{CLIENT_PORT}", 1))],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, preexec_fn=no_core)
        self.inj.start(t0)
        out = cl.communicate()[0]
        self.finish(cl.returncode, out, time.monotonic() - t0, 1)

    def emulated(self):
        """the nodes on the emulator, the client in node 0"""
        t, a = self.t, self.a
        cfg = h.pi_nodes(f"eng{a.n}", a.n, f"{int(a.node_mem * 1024)}M", a.dilation or DEVICES[a.device].dilation,
                         initcwnd=a.initcwnd or None,
                         placement=a.placement, cpus=a.cpus, device=a.device, loss=a.loss, rate=a.rate,
                         delay=a.delay, topology=a.topology, leaf_size=a.leaf_size, spines=a.spines,
                         fabric=a.fabric_link, rdt=not a.no_rdt)
        with h.up(t, cfg) as st:
            topo = st["topo"]
            t.data["initcwnd"] = topo["initcwnd"]
            # the network, for the analysis and the logical view: switches, links, routes, nodes' places
            (t.out / "network.json").write_text(json.dumps(
                {k: topo[k] for k in ("topology", "leaf_size", "leaves", "prefixlen", "switches", "links", "routes")}
                | {"nodes": [{k: n[k] for k in ("id", "ns", "ip", "leaf")} for n in topo["nodes"]]}, indent=1))
            nodes = topo["nodes"]
            leaves = [nd.get("leaf", 0) for nd in nodes]
            plan = self.write_plan([(nd["ip"], PORT) for nd in nodes], topo["dilation"], leaves)
            outs = {}
            for i in range(a.n):
                self.procs[i] = h.spawn(t, st, i, [BUILD / "swarm-node", "--plan", plan, "--id", i], f"node{i}")
                outs[i] = self.procs[i].out_path
            wait_ready(outs, self.procs)
            self.outs = outs
            mbm0 = h.mbm_bytes(topo)
            t0 = time.monotonic()
            entry = self.client_node(leaves)
            self.draw_chaos(leaves)
            self.inj = faults.Injector(a.scenario, faults.Emulated(self.procs, cgroup.SWARM, topo, a.converge, t.log),
                                       leaves, t.log)
            with h.Noise(t, st, "client"), h.AnonPeak(topo) as mem:
                cp = h.spawn(t, st, entry, [BUILD / "swarm-client",
                                            *self.client_args(plan, entry, f"{nodes[entry]['ip']}:{CLIENT_PORT}",
                                                              topo["dilation"])], "client")
                self.inj.start(t0)
                cp.wait()
            t.data["anon_mib"] = [round(x / 2**20) for x in mem.peak]
            t.log("memory per node (anonymous, most while running): "
                  f"{' '.join(str(x) for x in t.data['anon_mib'])} MiB")
            mbm1 = h.mbm_bytes(topo)
            self.finish(cp.returncode, cp.out_path.read_text(), time.monotonic() - t0, topo["dilation"])
            analyze.memory_bandwidth(t, mbm0, mbm1, topo["dilation"])
            h.log_noise(t)

    def check_redundancy(self):
        """after faults at random: every seat back to min(target, alive nodes / seats) members, and
        stored on at least `store` nodes alive (section 10: the repairs in the background)"""
        a, t = self.a, self.t
        down = {n for _, act, n in self.inj.done if act == "kill"} | (self.inj.hit - self.inj.healed)
        alive = set(range(a.n)) - down
        ok, short = check_redundancy_of(self.outs, a.S, alive, a.target or a.R, a.store)
        t.data["redundancy"] = {"ok": ok, "short": short, "alive": len(alive)}
        t.log(f"redundancy: {len(alive)} of {a.n} nodes alive at the end; every seat back to its copies and "
              f"stored shares" + (": PASS" if ok else f": FAIL {short[:8]}"))
        return ok

    def check_survival(self):
        hit = self.inj.hit if self.inj else set()
        healed = self.inj.healed if self.inj else set()
        return check_survival_of(self.t, self.outs, self.a.S, self.a.R > 1 or self.a.store > 1, hit, healed)

    def finish(self, rc, out, wall, f):
        """Log the client, wait for the nodes to exit, record the rates; with --check every request's
        tokens must be those for its prompt (request i: prompt i mod n): llama.cpp's, or with split
        layers the same split's in one process, whose agreement with llama.cpp's is reported."""
        t, a = self.t, self.a
        for line in out.strip().splitlines():
            t.log(f"client: {line}")
        if self.inj:                # cut off: it never hears the shutdown
            self.inj.finish()
        for i, p in self.procs.items():
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                t.log(f"node {i} did not exit after the shutdown")
        t.data.update({"wall_s": round(wall, 2), "dilation": f})
        if rc != 0:
            t.log(f"client exited {rc}")
            t.data["pass"] = False
            return
        copies_ok = self.check_survival()
        reqs = analyze.results(t.out)
        q = analyze.rates(reqs, f)
        if q:
            t.log(f"decode {q['decode_tok_s']:.2f} tok/s emulated per request ({q['decode_wall_tok_s']:.2f} wall), "
                  f"first token {q['ttft_s'] * 1000:.0f} ms emulated (dilation {f:g})")
            t.log(f"all requests: {q['tokens']} tokens, {q['total_tok_s']:.2f} tok/s emulated in total")
            t.data.update(q)
        if self.inj:
            t.data["faults"] = self.inj.done
            t.data["recoveries"] = recoveries(self.outs)
            t.log("recoveries: " + ", ".join(f"{k} {v}" for k, v in t.data["recoveries"].items()))
            if ph := phases(self.outs):
                t.data["phases"] = ph
                t.log("recovery phases (wall): " + "; ".join(
                    f"{k}: silent {s} ms, vote {v} ms" + (f", load {ld} ms" if k == "L2" else "") for k, s, v, ld in ph))
        red_ok = self.check_redundancy() if a.chaos else True
        if a.scenario and (g := analyze.gaps(reqs, f)):
            t.data["gaps"] = g
            t.log(f"between tokens: median {g['median_ms']} ms, longest {g['longest_ms']} ms (emulated; before token "
                  f"{g['longest_after']['token']} of request {g['longest_after']['seq']})")
        if not a.check:
            return
        want, n_gen = self.want, a.n_gen
        bad = [r["seq"] for r in reqs
               if len(r["tokens"]) != n_gen or r["tokens"] != want[(r["seq"] - 1) % len(want)][1][:n_gen]]
        t.data["pass"] = len(reqs) == a.requests and not bad and copies_ok and red_ok
        whose = "the split's in one process" if a.P else "llama.cpp's"
        verdict = ": PASS, bit for bit" if t.data["pass"] else f": FAIL (requests {bad})"
        t.log(f"check: {len(reqs) - len(bad)} of {len(reqs)} requests ({min(len(reqs), len(want))} prompts) have "
              f"{whose} {n_gen} greedy tokens{verdict}")
        if a.P:
            same = []
            for r in reqs:
                ref = self.refs[(r["seq"] - 1) % len(self.refs)][1]
                diff = (i for i, (x, y) in enumerate(zip(r["tokens"], ref, strict=False)) if x != y)
                same.append(next(diff, min(len(ref), n_gen)))
            t.data["llama_prefix"] = same
            t.log(f"  tokens equal to llama.cpp's before the first difference, per request: {same} of {n_gen}")


STATE_RE = re.compile(r"node (\d+): seat (\d+): sequence (\d+) round (\d+) ends at (\d+), state ([0-9a-f]+)")
PRIMARY_RE = re.compile(r"node (\d+): primary of seat (\d+) gen (\d+)")


RECOVERY = {"took over (L1)": "takes over seat", "claimed (L2)": "claims seat", "computed again": "computed again "
            "from its start as round", "copies dropped": "drops copy", "moved back": "moves to node",
            "fenced": "fenced:", "joined": "joins seat", "stored again": "stores seat", "watchdog": "no progress for",
            "changes not passed": ", no change"}


PHASE_RE = re.compile(r"node \d+: (takes over seat|drops copy|claims seat)[^:]*: (?:silent (\d+) ms, )?vote (\d+) ms"
                      r"(?:, load (\d+) ms)?")


def recoveries(outs):
    """what the nodes did about the faults, counted from their logs"""
    texts = [Path(o).read_text() for o in outs.values()]
    return {k: sum(t.count(pat) for t in texts) for k, pat in RECOVERY.items()}


def phases(outs):
    """the phases of each recovery (the design notes, section 14), from the nodes'
    logs: [(kind, silent ms, vote ms, load ms)], wall clock"""
    out = []
    for o in outs.values():
        for m in PHASE_RE.finditer(Path(o).read_text()):
            kind = {"takes over seat": "L1", "drops copy": "copy", "claims seat": "L2"}[m[1]]
            out.append((kind, int(m[2] or 0), int(m[3]), int(m[4] or 0)))
    return out


ENTRY_RE = re.compile(r"node \d+: seat (\d+) gen (\d+)(?: loading)? \[([^\]]*)\]")
STORES_RE = re.compile(r"node (\d+): stores seat (\d+)'s share now")


def check_redundancy_of(outs, S, alive, target, store):
    """(ok, [(seat, what, have, want)]): each seat's newest entry in any node's log has at least
    min(target, alive / S) members alive; with store > 1, at least min(target x store, alive) nodes
    alive store each seat, as at the start (the plan's storers and those that logged a copy made)"""
    newest, storers = {}, {q: set() for q in range(S)}
    n_nodes = len(outs)
    for i in range(n_nodes):
        for j in range(store):
            storers[(i % S + j) % S].add(i)
    for o in outs.values():
        txt = Path(o).read_text()
        for m in ENTRY_RE.finditer(txt):
            q, g = int(m[1]), int(m[2])
            if q not in newest or g > newest[q][0]:
                newest[q] = (g, [int(x.rstrip("x")) for x in m[3].split()])
        for m in STORES_RE.finditer(txt):
            storers[int(m[2])].add(int(m[1]))
    want_m = min(target, len(alive) // S)
    short = []
    for q in range(S):
        mem = newest.get(q, (1, [i for i in range(n_nodes) if i % S == q]))[1]
        have = len([x for x in mem if x in alive])
        if have < want_m:
            short.append((q, "members", have, want_m))
        st = len(storers[q] & alive)
        want_s = min(target * store, len(alive)) if store > 1 else 0
        if st < want_s:
            short.append((q, "storers", st, want_s))
    return not short, short


def check_survival_of(t, outs, S, on, hit=(), healed=()):
    """With copies or stored shares (the design notes, section 2): every seat's nodes
    still there at the end of each sequence have the same state (the hash each logs), and every seat
    has one; one node was primary of each (seat, generation); a node cut off and back stopped
    (fenced) if its seat went on without it. True if so, or without copies."""
    if not on:
        return True
    ends, prim = {}, {}         # (seat, seq) -> {node: (round, n_past, hash)}; (seat, gen) -> {nodes}
    texts = {i: Path(o).read_text() for i, o in outs.items()}
    for i, txt in texts.items():
        for m in PRIMARY_RE.finditer(txt):
            prim.setdefault((int(m[2]), int(m[3])), set()).add(int(m[1]))
        if i in hit and i not in healed:
            continue
        for m in STATE_RE.finditer(txt):
            ends.setdefault((int(m[2]), int(m[3])), {})[int(m[1])] = (int(m[4]), int(m[5]), m[6])
    seqs = sorted({q for _, q in ends})
    bad = [(s, q) for s in range(S) for q in seqs if len(set(ends.get((s, q), {}).values())) != 1]
    two = {k: v for k, v in prim.items() if len(v) > 1}
    unfenced = [n for n in healed if "fenced" not in texts[n]
                and any(n not in v and k[1] > 1 for k, v in prim.items() if k[0] == n % S)]
    ok = bool(seqs) and not bad and not two and not unfenced
    t.data["survival_checks"] = {"states": not bad, "one_primary": not two, "fenced": not unfenced}
    t.log(f"survival: {len(seqs)} sequence(s), {S} seats: the nodes left of each seat end with the same state"
          + ("" if not bad else f" FAIL {bad[:8]}") + "; one primary per seat and generation"
          + ("" if not two else f" FAIL {sorted(two.items())[:4]}") + "; nodes back from a cut stopped"
          + ("" if not unfenced else f" FAIL {unfenced}") + (": PASS" if ok else ""))
    return ok


def wait_ready(outs, procs, timeout=900):
    """Wait until every node printed 'ready' (loaded and listening)."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        for i, p in procs.items():
            if p.poll() is not None:
                raise RuntimeError(f"node {i} exited {p.returncode}:\n{Path(outs[i]).read_text()[-3000:]}")
        if all("ready" in Path(o).read_text() for o in outs.values()):
            return
        time.sleep(0.5)
    raise RuntimeError("nodes did not get ready")


def main():
    a = options()
    r = Run(a)
    try:
        most = r.record()
        r.requests()
        if a.local:
            r.local()
        elif most + NODE_OVERHEAD > a.node_mem * 2**30:
            raise RuntimeError(f"a node needs {most / 2**20:.0f} MiB of weights and cache and about "
                               f"{NODE_OVERHEAD >> 20} MiB more, more than the {a.node_mem * 1024:.0f} MiB "
                               f"a {a.device} node gets")
        else:
            r.emulated()
    finally:
        for p in r.procs.values():
            if p.poll() is None:
                p.kill()
        r.t.save()
        print(f"output in {r.t.out}", flush=True)
    sys.exit(0 if r.t.data.get("pass", not a.check) else 1)


if __name__ == "__main__":
    main()
