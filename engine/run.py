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
    ap.add_argument("--placement", choices=("ccd", "spread"), default="ccd",
                    help="emulated nodes: both threads of a core in turn (ccd), or one thread of every core first")
    ap.add_argument("--initcwnd", type=int, default=0,
                    help="emulated nodes: TCP's initial congestion and receive window (default Linux's)")
    a = ap.parse_args()

    n = a.local or a.nodes
    threads = a.threads or (4 if a.local else 1)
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
    ranges, rows = planmod.layout(c, n, a.split, a.heads)
    name = (f"{'local' if a.local else 'emu'}{n}-{a.split}" + (f"-h{len(rows)}" if rows else "") +
            (f"-cwnd{a.initcwnd}" if a.initcwnd else "") + ("-spread" if a.placement == "spread" else "") +
            (f"-ctx{a.context}" if a.context else "-long" if a.prompts == "long" else ""))
    t = h.Test(name, "engine")
    t.log(f"### engine {name}: {time.strftime('%Y-%m-%d %H:%M:%S')}; {a.requests} request(s), {a.n_gen} tokens, "
          f"concurrency {a.concurrency}, {threads} thread(s) per node")
    t.data.update({"llama.cpp": h.git_version(ROOT / "third_party" / "llama.cpp"), "nodes": n, "split": a.split,
                   "prompts": a.prompts, "ctx": ctx, "context": a.context or None,
                   "concurrency": a.concurrency, "requests": a.requests, "n_gen": a.n_gen,
                   "placement": a.placement if a.nodes else None})

    nc = planmod.node_reads(c, ranges, rows)
    mem = planmod.node_stored(c, ranges, rows, ctx)
    t.log("plan: layers " + ", ".join(f"{x}-{y}" for x, y in ranges) +
          ("; head rows " + ", ".join(f"{lo}-{hi}" for lo, hi in rows) if rows else "; head on the last"))
    t.log(f"per-token read per node: {' '.join(f'{x / 2**20:.0f}' for x in nc)} MiB; weights and the cache of "
          f"{ctx} tokens up to {max(mem) / 2**30:.2f} GiB")
    t.data["plan"] = {"ranges": ranges, "head_rows": rows, "read_mib": [round(x / 2**20, 1) for x in nc]}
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
            planmod.write(planfile, a.model, c, ranges, rows, addrs, ctx=ctx, threads=threads, trace=trace_dir)
            for i in range(n):
                outs[i] = t.out / f"node{i}.out"
                with open(outs[i], "w") as fh:
                    procs[i] = subprocess.Popen([str(BUILD / "swarm-node"), "--plan", str(planfile), "--id", str(i)],
                                                stdout=fh, stderr=subprocess.STDOUT, preexec_fn=no_core)
            wait_ready(outs, procs)
            t0 = time.monotonic()
            cl = subprocess.run([str(BUILD / "swarm-client"), "--node", f"127.0.0.1:{PORT}", *map(str, client_args)],
                                capture_output=True, text=True, preexec_fn=no_core)
            finish(t, cl.returncode, cl.stdout + cl.stderr, procs, time.monotonic() - t0, 1, refs if a.check else None)
        else:
            if max(mem) > NODE_MEM_GIB * 2**30 - 512 * 2**20:
                raise RuntimeError(f"a node needs {max(mem) / 2**30:.2f} GiB of weights and cache, more than {NODE_MEM_GIB} GiB")
            cfg = h.pi_nodes(f"eng{n}", n, f"{NODE_MEM_GIB}G", initcwnd=a.initcwnd or None, placement=a.placement)
            with h.up(t, cfg) as st:
                topo = st["topo"]
                t.data["initcwnd"] = topo["initcwnd"]
                nodes = topo["nodes"]
                addrs = [(nd["ip"], PORT) for nd in nodes]
                planmod.write(planfile, a.model, c, ranges, rows, addrs, ctx=ctx, threads=threads, trace=trace_dir)
                for i in range(n):
                    p = h.spawn(t, st, i, [BUILD / "swarm-node", "--plan", planfile, "--id", i], f"node{i}")
                    procs[i], outs[i] = p, p.out_path
                wait_ready(outs, procs)
                t0 = time.monotonic()
                with h.Noise(t, st, "client"):
                    cp = h.spawn(t, st, 0, [BUILD / "swarm-client", "--node", f"{nodes[0]['ip']}:{PORT}", *client_args],
                                 "client")
                    cp.wait()
                finish(t, cp.returncode, cp.out_path.read_text(), procs, time.monotonic() - t0, topo["dilation"],
                       refs if a.check else None)
                h.log_noise(t)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()
        t.save()
        print(f"output in {t.out}", flush=True)
    sys.exit(0 if t.data.get("pass", not a.check) else 1)


def finish(t, rc, out, procs, wall, f, refs):
    """Log the client, wait for the nodes to exit, record the rates; with refs [(prompt, greedy
    tokens)], every request's tokens must be llama.cpp's for its prompt (request i: prompt i mod
    len(refs))."""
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
        t.log(f"check: {len(reqs) - len(bad)} of {len(reqs)} requests ({min(len(reqs), len(refs))} prompts) have "
              f"llama.cpp's {n_gen} greedy tokens"
              + (": PASS, bit for bit" if t.data["pass"] else f": FAIL (requests {bad})"))


if __name__ == "__main__":
    main()
