#!/usr/bin/env python3
"""Run the engine as a pipeline of nodes and a client (in the swarm container).

  docker exec swarm uv run engine/run.py --local 2 --check              # processes in the container
  docker exec -u root swarm uv run engine/run.py --nodes 8 --check      # emulated nodes

--local N: N node processes in the container itself, on 127.0.0.1 (fast to try, no emulation).
--nodes N: N emulated pi5-class nodes as in the baseline (bench/harness.py pi_nodes: one thread
each, resctrl caps at 10 GB/s / 4, 2 MB of L3, one switch with 1 Gbit, 0.2 ms links, time
dilation 4); nothing may be up before. The client runs in node 0. Request i gets engine/check.py's
prompt i mod 4; --check compares every request's tokens with llama.cpp's for its prompt
(runs/ref/<model>-<llama.cpp commit>[-p<k>]/tokens.txt, made by engine/check.py); the exit code
says whether they match bit for bit. Output:
runs/engine/<name>-<time>/ (plan, results, traces); engine/analyze.py reads it.

--device pi5 (the default with --nodes), pi4: the nodes' memory bandwidth is the device's, and they
pad their CPU work to its speed (the design notes); host: the CPU stays at the host's
(a Pi 5's bandwidth).
--split-layers P: groups of P nodes, every layer split over the nodes of its group
(the design notes). Summing in another order than llama.cpp, the tokens are not
llama.cpp's: --check then compares with the same split in one process (swarm-node --ref
--split P --gen-out, made here once per prompt as runs/ref/<...>/split<P>.txt), bit for bit, and
reports how far the tokens follow llama.cpp's.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.dont_write_bytecode = True
import analyze  # noqa: E402
import harness as h  # noqa: E402
import plan as planmod  # noqa: E402
from check import BUILD, LONG_PROMPTS, MODEL, PROMPTS, no_core, ref_dir, ref_dir_long, ref_tokens  # noqa: E402

PORT = 7100
NODE_MEM_GIB = 4		# a pi5-class node; checked against the plan below
# The devices the nodes can be (the design notes): how much slower than one of the host's
# threads they do graph ops (on their 4 cores) and the rest (one core), and their memory bandwidth.
# Raspberry Pi 5: Geekbench 6 multi-core 1600 and single-core 770 against the host's single-core 3350;
# reads at 10 GB/s (Arm measured 11.8-13.8). Raspberry Pi 4: 2.2 and 2.4 times slower than a Pi 5
# (the Raspberry Pi blog); 4 GB/s (STREAM 3.4-3.8, RAMspeed 4.2-4.4; a 1.2 GB model decodes 2.5 times
# slower than on a Pi 5). host: the host's CPU, a Pi 5's bandwidth (the runs before 12-08).
DEVICES = {"pi5": {"ratio": (2.1, 4.35), "mem_bw": 10}, "pi4": {"ratio": (4.62, 10.44), "mem_bw": 4},
           "host": {"ratio": None, "mem_bw": 10}}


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
    ap = argparse.ArgumentParser(prog="run", description=__doc__.split("\n")[0])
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
                    help="speed only: one request of N prompt tokens, the first long prompt's tokens repeated (no --check)")
    ap.add_argument("--prompts", choices=("short", "long"), default="short",
                    help="engine/check.py's short prompts, or its long ones (contexts over 2048; their references "
                         "use one thread, so --threads 1)")
    ap.add_argument("--check", action="store_true", help="tokens must equal llama.cpp's")
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--split-layers", type=int, default=0, metavar="P",
                    help="every layer split over P nodes (groups of P nodes; default: not split)")
    ap.add_argument("--placement", choices=("ccd", "spread"), default=None,
                    help="emulated nodes: both threads of a core in turn (ccd), or one thread of every core first "
                         "(default: spread with split layers, whose nodes compute at once, else ccd)")
    ap.add_argument("--device", choices=tuple(DEVICES), default=None,
                    help="what the nodes are: their memory bandwidth and CPU speed (default: pi5 with --nodes, host "
                         "with --local)")
    ap.add_argument("--cpu-ratio", default=None, metavar="OPS,SW",
                    help="instead of the device's: how much slower than a host thread a node does graph ops and the rest")
    ap.add_argument("--node-mem", type=float, default=NODE_MEM_GIB, metavar="GIB",
                    help=f"emulated nodes: memory limit per node (default {NODE_MEM_GIB}, a pi5-class node; lower only "
                         "to fit many nodes in the container, above what the plan needs)")
    ap.add_argument("--cpus", default=h.CCD0,
                    help=f"emulated nodes: the host CPUs they may use (default {h.CCD0}, CCD 0; the host is shared, "
                         "so more is a deliberate choice)")
    ap.add_argument("--initcwnd", type=int, default=0,
                    help="emulated nodes: TCP's initial congestion and receive window (default Linux's)")
    a = ap.parse_args()

    n = a.local or a.nodes
    threads = a.threads or (4 if a.local else 1)
    P = a.split_layers
    a.placement = a.placement or ("spread" if P else "ccd")
    a.device = a.device or ("pi5" if a.nodes else "host")
    dev = DEVICES[a.device]
    ratio = tuple(float(x) for x in a.cpu_ratio.split(",")) if a.cpu_ratio else dev["ratio"]
    if a.device == "host" and a.cpu_ratio:
        sys.exit("run: --cpu-ratio needs a device")
    if P and (P < 2 or n % P or a.heads is not None or (a.check and a.prompts == "long")):
        sys.exit("run: --split-layers P: P >= 2 dividing the nodes, no --heads (the last group holds the head), "
                 "and --check with the short prompts")
    if a.context:
        if a.check or a.requests != 1:
            sys.exit("run: --context makes one request and checks nothing")
        a.prompts = "long"
    if a.prompts == "long" and a.check and threads != 1:
        sys.exit("run: the long prompts' references use one thread (attention splits the cache over the threads "
                 "from 512 positions on): --threads 1")
    refs = ([ref_dir(a.model, k) for k in range(len(PROMPTS))] if a.prompts == "short" else
            [ref_dir_long(a.model, k) for k in range(len(LONG_PROMPTS))])
    for ref in refs:
        if not (ref / "tokens.txt").exists():
            sys.exit(f"run: no {ref}/tokens.txt: run engine/check.py{' --long' if a.prompts == 'long' else ''} first")
    refs = [ref_tokens(ref) for ref in refs]		# request i gets prompt i mod len(refs)
    if a.context:
        base = refs[0][0]
        refs = [((base * (a.context // len(base) + 1))[:a.context], [])]
    if a.check and a.n_gen > min(len(g) for _, g in refs):
        sys.exit(f"run: --check: llama.cpp's references have only {min(len(g) for _, g in refs)} tokens")
    used = refs[:min(a.requests, len(refs))]
    ctx = max(2048, (max(len(p) for p, _ in used) + a.n_gen + 255) // 256 * 256)	# context the nodes hold
    if a.nodes:
        h.needs_root_and_nothing_up("run")
    c = planmod.costs(a.model)
    if P:
        ranges, rows = planmod.split_layout(c, n, P)
    else:
        ranges, rows = planmod.layout(c, n, a.split, a.heads)
    name = (f"{'local' if a.local else 'emu'}{n}-{a.split}" + (f"-s{P}" if P else f"-h{len(rows)}" if rows else "") +
            (f"-cwnd{a.initcwnd}" if a.initcwnd else "") + ("-spread" if a.placement == "spread" else "") +
            (f"-ctx{a.context}" if a.context else "-long" if a.prompts == "long" else "") +
            ((f"-{a.device}" + (f"r{ratio[0]:g}-{ratio[1]:g}" if a.cpu_ratio else "")) if a.device != "host" else ""))
    t = h.Test(name, "engine")
    t.log(f"### engine {name}: {time.strftime('%Y-%m-%d %H:%M:%S')}; {a.requests} request(s), {a.n_gen} tokens, "
          f"concurrency {a.concurrency}, {threads} thread(s) per node")
    t.data.update({"llama.cpp": h.git_version(ROOT / "third_party" / "llama.cpp"), "nodes": n, "split": a.split,
                   "prompts": a.prompts, "ctx": ctx, "context": a.context or None,
                   "split_layers": P or None, "concurrency": a.concurrency, "requests": a.requests, "n_gen": a.n_gen,
                   "placement": a.placement if a.nodes else None, "cpus": a.cpus if a.nodes else None,
                   "node_mem_gib": a.node_mem if a.nodes else None, "device": a.device,
                   "cpu_ratio": list(ratio) if ratio else None, "mem_bw": dev["mem_bw"]})

    if P:
        nc = planmod.split_nodes(c, ranges, rows, P)
        mem = planmod.split_nodes(c, ranges, rows, P, "stored", ctx)
        t.log(f"plan: {len(ranges)} group(s) of {P} nodes, layers " + ", ".join(f"{x}-{y}" for x, y in ranges) +
              "; head rows of the last group's nodes " + ", ".join(f"{lo}-{hi}" for lo, hi in rows))
    else:
        nc = planmod.node_reads(c, ranges, rows)
        mem = planmod.node_stored(c, ranges, rows, ctx)
        t.log("plan: layers " + ", ".join(f"{x}-{y}" for x, y in ranges) +
              ("; head rows " + ", ".join(f"{lo}-{hi}" for lo, hi in rows) if rows else "; head on the last"))
    t.log(f"per-token read per node: {' '.join(f'{x / 2**20:.0f}' for x in nc)} MiB; weights and the cache of "
          f"{ctx} tokens up to {max(mem) / 2**30:.2f} GiB")
    t.data["plan"] = {"ranges": ranges, "head_rows": rows, "read_mib": [round(x / 2**20, 1) for x in nc]}
    llama = refs
    if P and a.check:		# the same split in one process: what the nodes must give, bit for bit
        refs = [split_ref(ref_dir(a.model, k), a.model, P) for k in range(len(used))]
    reqfile = t.out / "requests.txt"
    reqfile.write_text("".join(" ".join(map(str, refs[i % len(refs)][0])) + "\n" for i in range(a.requests)))
    trace_dir = t.out / "trace"
    trace_dir.mkdir()
    planfile = t.out / "plan.txt"
    client_args = ["--requests", reqfile, "--n-gen", a.n_gen, "--concurrency", a.concurrency,
                   "--out", t.out / "results.txt"]

    procs, outs = {}, {}
    try:
        if a.local:
            addrs = [("127.0.0.1", PORT + i) for i in range(n)]
            planmod.write(planfile, a.model, c, ranges, rows, addrs, ctx=ctx, threads=threads, trace=trace_dir,
                              split=P, pad=pad_of(a, ratio, 1))
            for i in range(n):
                outs[i] = t.out / f"node{i}.out"
                with open(outs[i], "w") as fh:
                    procs[i] = subprocess.Popen([str(BUILD / "swarm-node"), "--plan", str(planfile), "--id", str(i)],
                                                stdout=fh, stderr=subprocess.STDOUT, preexec_fn=no_core)
            wait_ready(outs, procs)
            t0 = time.monotonic()
            cl = subprocess.run([str(BUILD / "swarm-client"), "--node", f"127.0.0.1:{PORT}", *map(str, client_args)],
                                capture_output=True, text=True, preexec_fn=no_core)
            finish(t, cl.returncode, cl.stdout + cl.stderr, procs, time.monotonic() - t0, 1, refs if a.check else None,
                   llama if P else None)
        else:
            if max(mem) > a.node_mem * 2**30 - 512 * 2**20:
                raise RuntimeError(f"a node needs {max(mem) / 2**30:.2f} GiB of weights and cache, more than {a.node_mem:g} GiB")
            cfg = h.pi_nodes(f"eng{n}", n, f"{int(a.node_mem * 1024)}M", initcwnd=a.initcwnd or None,
                             placement=a.placement, cpus=a.cpus, mem_bw=dev["mem_bw"])
            with h.up(t, cfg) as st:
                topo = st["topo"]
                t.data["initcwnd"] = topo["initcwnd"]
                nodes = topo["nodes"]
                addrs = [(nd["ip"], PORT) for nd in nodes]
                planmod.write(planfile, a.model, c, ranges, rows, addrs, ctx=ctx, threads=threads, trace=trace_dir,
                              split=P, pad=pad_of(a, ratio, topo["dilation"]))
                for i in range(n):
                    p = h.spawn(t, st, i, [BUILD / "swarm-node", "--plan", planfile, "--id", i], f"node{i}")
                    procs[i], outs[i] = p, p.out_path
                wait_ready(outs, procs)
                mbm0 = h.mbm_bytes(topo)
                t0 = time.monotonic()
                with h.Noise(t, st, "client"):
                    cp = h.spawn(t, st, 0, [BUILD / "swarm-client", "--node", f"{nodes[0]['ip']}:{PORT}", *client_args],
                                 "client")
                    cp.wait()
                mbm1 = h.mbm_bytes(topo)
                finish(t, cp.returncode, cp.out_path.read_text(), procs, time.monotonic() - t0, topo["dilation"],
                       refs if a.check else None, llama if P else None)
                memory_bandwidth(t, mbm0, mbm1, topo["dilation"])
                h.log_noise(t)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()
        t.save()
        print(f"output in {t.out}", flush=True)
    sys.exit(0 if t.data.get("pass", not a.check) else 1)


def pad_of(a, ratio, f):
    """(ops, sw) padding per ns of CPU so that CPU work takes ratio times a host thread's time in
    emulated time (wall / f): ratio * f - 1; and the node's bandwidth in wall-clock GB/s (the
    device's / f), for ops on data beyond the cache. None for the host's CPU."""
    if not ratio:
        return None
    return (*(max(0.0, r * f - 1) for r in ratio), DEVICES[a.device]["mem_bw"] / f)


def memory_bandwidth(t, before, after, f):
    """Each node's memory bandwidth while computing: the bytes its resctrl group read (MBM) over the
    time its steps computed (the trace; with the CPU padded, the time of the products reading
    weights), in emulated GB/s (times the dilation), and the bytes per step. Checks the bytes the
    plan assumes and the bandwidth the caps give."""
    if None in before or None in after:
        t.log("memory bandwidth: no MBM counters")
        return
    comp, mem, steps = {}, {}, {}
    for ev in analyze.load(t.out):
        if ev[5] == analyze.EV_COMPUTE:
            comp[ev[6]] = comp.get(ev[6], 0) + ev[1]
            steps[ev[6]] = steps.get(ev[6], 0) + 1
        elif ev[5] == analyze.EV_CPU:		# padded: the time of the memory-bound products alone
            mem[ev[6]] = mem.get(ev[6], 0) + ev[1]
    if mem:
        comp = mem
    gbs = [round((b - a) / (comp.get(i, 0) / 1e9) * f / 1e9, 2) if comp.get(i) else None
           for i, (a, b) in enumerate(zip(before, after))]
    per = [round((b - a) / steps[i] / 2**20, 1) if steps.get(i) else None for i, (a, b) in enumerate(zip(before, after))]
    t.data["mbm"] = {"gb_s": gbs, "mib_per_step": per}
    t.log(f"memory bandwidth while computing (MBM), emulated GB/s per node: {' '.join(str(x) for x in gbs)}")
    t.log(f"  MiB read per step (prefill included): {' '.join(str(x) for x in per)}")


def split_ref(ref, model, P):
    """(prompt, greedy tokens) of llama.cpp's prompt in ref with every layer split over P nodes in one
    process, a thread each as a node (made once)"""
    path = Path(ref) / f"split{P}.txt"
    if not path.exists():
        print(f"making the {P}-way split's tokens in one process: {path}", flush=True)
        p = subprocess.run([str(BUILD / "swarm-node"), "--ref", str(ref), "--model", str(model), "--split", str(P),
                            "-t", str(P), "--gen-out", str(path)], capture_output=True, text=True, preexec_fn=no_core)
        if p.returncode or not path.exists():
            sys.exit(f"run: the split in one process failed\n{(p.stdout + p.stderr)[-3000:]}")
    lines = path.read_text().splitlines()
    return [int(x) for x in lines[0].split()[1:]], [int(x) for x in lines[1:]]


def finish(t, rc, out, procs, wall, f, refs, llama=None):
    """Log the client, wait for the nodes to exit, record the rates; with refs [(prompt, greedy
    tokens)], every request's tokens must be those for its prompt (request i: prompt i mod
    len(refs)): llama.cpp's, or with split layers the same split's in one process, whose agreement
    with llama.cpp's (llama) is reported."""
    for line in out.strip().splitlines():
        t.log(f"client: {line}")
    for i, p in procs.items():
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
    if refs is not None:
        n_gen = t.data["n_gen"]
        bad = [r["seq"] for r in reqs
               if len(r["tokens"]) != n_gen or r["tokens"] != refs[(r["seq"] - 1) % len(refs)][1][:n_gen]]
        t.data["pass"] = len(reqs) == t.data["requests"] and not bad
        whose = "the split's in one process" if llama else "llama.cpp's"
        t.log(f"check: {len(reqs) - len(bad)} of {len(reqs)} requests ({min(len(reqs), len(refs))} prompts) have "
              f"{whose} {n_gen} greedy tokens"
              + (": PASS, bit for bit" if t.data["pass"] else f": FAIL (requests {bad})"))
        if llama:
            same = []
            for r in reqs:
                want = llama[(r["seq"] - 1) % len(llama)][1]
                same.append(next((i for i, (x, y) in enumerate(zip(r["tokens"], want)) if x != y), min(len(want), n_gen)))
            t.data["llama_prefix"] = same
            t.log(f"  tokens equal to llama.cpp's before the first difference, per request: {same} of {n_gen}")


if __name__ == "__main__":
    main()
