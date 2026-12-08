"""Run the engine on nodes and a client (in the swarm container).

  docker exec swarm uv run -m engine.run --local 2 --check              # processes in the container
  docker exec -u root swarm uv run -m engine.run --nodes 8 --check      # emulated nodes

--local N: N node processes in the container itself, on 127.0.0.1 (fast to try, no emulation).
--nodes N: N emulated nodes as in the baseline (sim.harness.pi_nodes: one thread each, resctrl caps
at the device's bandwidth / 4, 2 MB of L3, one switch with 1 Gbit, 0.2 ms links, time dilation 4);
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
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from engine import BUILD, LLAMA, MODEL, analyze
from engine import plan as planmod
from engine.check import LONG_PROMPTS, PROMPTS, no_core, ref_dir, ref_dir_long, ref_tokens, split_ref
from sim import harness as h
from sim.devices import DEVICES, cpu_padding

PORT = 7100
MULTICAST_PORT = 7200
NODE_MEM_GIB = 4        # a Raspberry Pi-class node; checked against the plan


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
    ap.add_argument("--placement", choices=("ccd", "spread"), default=None,
                    help="emulated nodes: both threads of a core in turn (ccd), or one thread of every core first "
                         "(default: spread with split layers, whose nodes compute at once, else ccd)")
    ap.add_argument("--device", choices=tuple(DEVICES), default=None,
                    help="what the nodes are: their memory bandwidth and CPU speed (default: pi5 with --nodes, "
                         "host with --local)")
    ap.add_argument("--cpu-ratio", default=None, metavar="OPS,SW",
                    help="instead of the device's: how much slower than a host thread a node does graph ops and "
                         "the rest")
    ap.add_argument("--node-mem", type=float, default=NODE_MEM_GIB, metavar="GIB",
                    help=f"emulated nodes: memory limit per node (default {NODE_MEM_GIB}; lower only to fit many "
                         "nodes in the container, above what the plan needs)")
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
    ap.add_argument("--loss", default=None, metavar="PCT",
                    help="emulated nodes: packets lost on every access link, e.g. 1%% (default none)")
    a = ap.parse_args()

    a.n = a.local or a.nodes
    a.threads = a.threads or (4 if a.local else 1)
    a.P = a.split_layers
    a.placement = a.placement or ("spread" if a.P else "ccd")
    a.device = a.device or ("pi5" if a.nodes else "host")
    a.cpu = DEVICES[a.device].cpu
    if a.cpu_ratio:
        if not a.cpu:
            ap.error("--cpu-ratio needs a device whose CPU is emulated")
        try:
            a.cpu = tuple(float(x) for x in a.cpu_ratio.split(","))
        except ValueError:
            a.cpu = ()
        if len(a.cpu) != 2 or min(a.cpu) < 1:
            ap.error("--cpu-ratio OPS,SW: two factors of 1 or more")
    if a.P and (a.P < 2 or a.n % a.P or a.heads is not None or (a.check and a.prompts == "long")):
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
    a.rate = a.delay = None
    if a.link:
        if not a.nodes or a.link.count(",") != 1:
            ap.error("--link RATE,DELAY: emulated nodes, e.g. 10gbit,0.05ms")
        a.rate, a.delay = a.link.split(",")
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
    name += f"-cwnd{a.initcwnd}" if a.initcwnd else ""
    name += "-mcast" if a.sync == "multicast" else ""
    name += f"-loss{a.loss.rstrip('%')}" if a.loss else ""
    name += f"-link{a.rate}-{a.delay}" if a.link else ""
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
            self.ranges, self.rows = planmod.split_layout(self.c, a.n, a.P)
        else:
            self.ranges, self.rows = planmod.layout(self.c, a.n, a.split, a.heads)
        self.t = h.Test(run_name(a, self.rows), "engine")
        self.procs = {}

    def record(self):
        """log and record the run's settings and plan; returns the most a node stores (bytes)"""
        a, t, c = self.a, self.t, self.c
        t.log(f"### engine {t.name}: {time.strftime('%Y-%m-%d %H:%M:%S')}; {a.requests} request(s), {a.n_gen} tokens, "
              f"concurrency {a.concurrency}, {a.threads} thread(s) per node")
        t.data.update({"llama.cpp": h.git_version(LLAMA), "nodes": a.n,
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
            t.log(f"plan: {len(ranges)} group(s) of {a.P} nodes, layers " + ", ".join(f"{x}-{y}" for x, y in ranges) +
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

    def client_args(self):
        a = self.a
        return ["--requests", self.reqfile, "--n-gen", a.n_gen, "--concurrency", a.concurrency,
                "--out", self.t.out / "results.txt"]

    def write_plan(self, addrs, dilation):
        a, path = self.a, self.t.out / "plan.txt"
        planmod.write(path, a.model, self.c, self.ranges, self.rows, addrs, ctx=self.ctx, threads=a.threads,
                      trace=self.t.out / "trace", P=a.P, pad=cpu_padding(a.device, dilation, a.cpu),
                      multicast=MULTICAST_PORT if a.sync == "multicast" else 0)
        return path

    def local(self):
        """the nodes as processes in the container, on 127.0.0.1"""
        t, n = self.t, self.a.n
        plan = self.write_plan([("127.0.0.1", PORT + i) for i in range(n)], 1)
        outs = {}
        for i in range(n):
            outs[i] = t.out / f"node{i}.out"
            with open(outs[i], "w") as fh:
                self.procs[i] = subprocess.Popen([str(BUILD / "swarm-node"), "--plan", str(plan), "--id", str(i)],
                                                 stdout=fh, stderr=subprocess.STDOUT, preexec_fn=no_core)
        wait_ready(outs, self.procs)
        t0 = time.monotonic()
        cl = subprocess.run([str(BUILD / "swarm-client"), "--node", f"127.0.0.1:{PORT}", *map(str, self.client_args())],
                            capture_output=True, text=True, preexec_fn=no_core)
        self.finish(cl.returncode, cl.stdout + cl.stderr, time.monotonic() - t0, 1)

    def emulated(self):
        """the nodes on the emulator, the client in node 0"""
        t, a = self.t, self.a
        cfg = h.pi_nodes(f"eng{a.n}", a.n, f"{int(a.node_mem * 1024)}M", initcwnd=a.initcwnd or None,
                         placement=a.placement, cpus=a.cpus, device=a.device, loss=a.loss, rate=a.rate,
                         delay=a.delay)
        with h.up(t, cfg) as st:
            topo = st["topo"]
            t.data["initcwnd"] = topo["initcwnd"]
            nodes = topo["nodes"]
            plan = self.write_plan([(nd["ip"], PORT) for nd in nodes], topo["dilation"])
            outs = {}
            for i in range(a.n):
                self.procs[i] = h.spawn(t, st, i, [BUILD / "swarm-node", "--plan", plan, "--id", i], f"node{i}")
                outs[i] = self.procs[i].out_path
            wait_ready(outs, self.procs)
            mbm0 = h.mbm_bytes(topo)
            t0 = time.monotonic()
            with h.Noise(t, st, "client"):
                cp = h.spawn(t, st, 0, [BUILD / "swarm-client", "--node", f"{nodes[0]['ip']}:{PORT}",
                                        *self.client_args()], "client")
                cp.wait()
            mbm1 = h.mbm_bytes(topo)
            self.finish(cp.returncode, cp.out_path.read_text(), time.monotonic() - t0, topo["dilation"])
            analyze.memory_bandwidth(t, mbm0, mbm1, topo["dilation"])
            h.log_noise(t)

    def finish(self, rc, out, wall, f):
        """Log the client, wait for the nodes to exit, record the rates; with --check every request's
        tokens must be those for its prompt (request i: prompt i mod n): llama.cpp's, or with split
        layers the same split's in one process, whose agreement with llama.cpp's is reported."""
        t, a = self.t, self.a
        for line in out.strip().splitlines():
            t.log(f"client: {line}")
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
        reqs = analyze.results(t.out)
        q = analyze.rates(reqs, f)
        if q:
            t.log(f"decode {q['decode_tok_s']:.2f} tok/s emulated per request ({q['decode_wall_tok_s']:.2f} wall), "
                  f"first token {q['ttft_s'] * 1000:.0f} ms emulated (dilation {f:g})")
            t.log(f"all requests: {q['tokens']} tokens, {q['total_tok_s']:.2f} tok/s emulated in total")
            t.data.update(q)
        if not a.check:
            return
        want, n_gen = self.want, a.n_gen
        bad = [r["seq"] for r in reqs
               if len(r["tokens"]) != n_gen or r["tokens"] != want[(r["seq"] - 1) % len(want)][1][:n_gen]]
        t.data["pass"] = len(reqs) == a.requests and not bad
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
        elif most > a.node_mem * 2**30 - 512 * 2**20:
            raise RuntimeError(f"a node needs {most / 2**30:.2f} GiB of weights and cache, "
                               f"more than {a.node_mem:g} GiB")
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
