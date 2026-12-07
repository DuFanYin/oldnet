#!/usr/bin/env python3
"""llama.cpp RPC baseline: one model split over emulated nodes (run as root in the swarm container).

  docker exec -u root swarm uv run bench/baseline_rpc.py --nodes 8 [--warm] [--split layer] [-p 128 -n 32 -r 2]
  docker exec -u root swarm uv run bench/baseline_rpc.py --single    # whole model on one 16-CPU node

Every node is pi5-class: one hardware thread of its own, its memory bandwidth capped by resctrl
at 10 GB/s / dilation and 2 MB of L3, so its speed does not depend on what other nodes do. Node 0
also coordinates: it runs llama-bench, holds the
model file and the input-side tensors (the n-gram table stays on disk, read on demand), computes
its own share of the layers on its CPU, and drives an ggml-rpc-server in every other node, which
hold the rest of the layers and the output layer in equal shares. llama.cpp relays every
activation through node 0. All nodes hang off one switch (star) with configs/tree32.toml's access
links, slowed by the dilation; llama-bench's wall-clock rates are multiplied by the dilation to
give emulated tokens per second. rpc-servers share one tensor
cache (models/rpc-cache), so only the first load sends the weights over the emulated network.
Nothing may be up before. Output goes to runs/baseline/<name>-<time>/.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "bench"))
sys.dont_write_bytecode = True
import stage0  # noqa: E402  (shared plumbing: up(), spawn(), noise accounting)

BIN = ROOT / "third_party" / "llama.cpp" / "build" / "bin"
MODEL = ROOT / "models" / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
CACHE = ROOT / "models" / "rpc-cache"
PORT = 50052
N_LAYER = 40
LAYER_GIB = 0.46        # weights of one layer: routed and shared experts, attention or DeltaNet
BUFFER_GIB = 0.75       # compute buffers, KV and state per node (first guess; the 8-node run measures it)
DILATION = 4            # 15 nodes x 10 GB/s / 4 = 37.5 GB/s, under what CCD 0 can supply at once


def layout(nodes):
    """Layers kept on node 0 (k) and the most layers any node holds."""
    k = max(1, round(N_LAYER / nodes))
    return k, max(k, math.ceil((N_LAYER - k) / (nodes - 1)))


def config(nodes, delay_zero=False):
    with open(ROOT / "configs" / "tree32.toml", "rb") as f:
        base = tomllib.load(f)
    k, most = layout(nodes)
    mem_gib = math.ceil((most * LAYER_GIB + BUFFER_GIB + 0.5) * 2) / 2   # +0.5: token_embd on node 0
    net = dict(base["network"])
    if delay_zero:
        net["access"] = dict(net["access"], delay="0ms")
    return {
        "name": f"rpc{nodes}" + ("-nodelay" if delay_zero else ""),
        "nodes": {"count": nodes, "profile": "node", "placement": "ccd"},
        "profiles": {"node": {"cpu": 1, "memory": f"{int(mem_gib * 1024)}M", "mem_bw": 10}},
        "network": {"impl": net["impl"], "topology": "star", "access": net["access"]},
        "cpu": {"mode": "share"},
        "emulation": {"dilation": DILATION, "rdt": True},
    }


def wait_port(ns, ip, port, timeout=60):
    """Wait until ip:port accepts connections, connecting from inside netns ns."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = subprocess.run(["ip", "netns", "exec", ns, "python3", "-c",
                            f"import socket; socket.create_connection(('{ip}', {port}), 1).close()"],
                           capture_output=True)
        if r.returncode == 0:
            return
        time.sleep(0.5)
    raise RuntimeError(f"rpc-server at {ip}:{port} did not come up")


def link_bytes(dev):
    s = Path(f"/sys/class/net/{dev}/statistics")
    return int((s / "tx_bytes").read_text()), int((s / "rx_bytes").read_text())


def bench_args(a):
    return ["-m", MODEL, "-p", a.p, "-n", a.n, "-r", a.r, "-o", "json"]   # single-node run


def rpc_session(t, cfg, a, bench, tag):
    """Bring up cfg, start an ggml-rpc-server in every node but node 0, run llama-bench with the
    given test arguments on node 0. Returns (llama-bench output, wall seconds, bytes to/from node 0, dilation)."""
    with stage0.up(t, cfg) as st:
        topo = st["topo"]
        f = topo["dilation"]
        head, workers = topo["nodes"][0], topo["nodes"][1:]
        k, most = layout(len(topo["nodes"]))
        t.log(f"== {topo['name']}: {len(topo['nodes'])} nodes, {k} layers on node 0, up to {most} per node, "
              f"memory {topo['profile']['memory'] >> 20} MiB each, "
              f"split {a.split}, dilation {f:g}, star, access {topo['access']}")
        CACHE.mkdir(exist_ok=True)
        env = dict(os.environ, LLAMA_CACHE=str(CACHE))
        servers = {}
        for w in workers:
            out = t.out / f"{tag}.rpc-server.{w['ns']}.out"
            with open(out, "w") as fh:
                servers[w["id"]] = subprocess.Popen(
                    stage0.run.launch_argv(topo, w, [BIN / "ggml-rpc-server", "-H", w["ip"], "-p", PORT, "-c", "-t", 1]),
                    stdout=fh, stderr=subprocess.STDOUT, env=env)
        try:
            for w in workers:
                wait_port(head["ns"], w["ip"], PORT)
            rpc = ",".join(f"{w['ip']}:{PORT}" for w in workers)
            # -ngl 41-k: the first k layers stay on node 0's CPU, the rest and the output layer go to RPC
            cmd = [BIN / "llama-bench", "-m", MODEL, *bench, "-o", "json", "-t", 1, "-ngl", N_LAYER + 1 - k,
                   "-sm", a.split, "--rpc", rpc, "-ts", "/".join("1" for _ in workers)]
            tx0, rx0 = link_bytes(head["veth"])
            t0 = time.monotonic()
            res = stage0.run_nodes(t, st, {head["id"]: cmd}, tag, parse=False)[head["id"]]
            wall = time.monotonic() - t0
            tx1, rx1 = link_bytes(head["veth"])
            peaks = [int((stage0.cgroup.SWARM / n["ns"] / "memory.peak").read_text()) for n in topo["nodes"]]
            t.log(f"{tag}: memory peak node 0 {peaks[0] / 2**30:.2f} GiB, other nodes up to "
                  f"{max(peaks[1:]) / 2**30:.2f} GiB")
            t.data.setdefault("memory_peak_gib", {})[tag] = [round(p / 2**30, 3) for p in peaks]
        finally:
            for p in servers.values():
                p.terminate()
            for p in servers.values():
                p.wait()
    return res, wall, {"to_node0_bytes": tx1 - tx0, "from_node0_bytes": rx1 - rx0}, f


def run_rpc(t, a):
    cfg = config(a.nodes, a.delay_zero)
    if a.warm:
        # Fill the rpc-servers' tensor cache over undilated links: loading is not what is measured.
        warm = dict(cfg, name=cfg["name"] + "-warm", emulation={"dilation": 1})   # no caps, real-speed links
        _, wall, b, _ = rpc_session(t, warm, a, ["-p", 0, "-n", 1, "-r", 1, "--no-warmup"], "warm")
        t.log(f"warm-up load: {wall:.0f} s wall, {b['from_node0_bytes'] / 2**30:.2f} GiB sent from node 0")
        t.data["warm"] = {"wall_s": round(wall, 1), **b}
    res, wall, b, f = rpc_session(t, cfg, a, ["-p", a.p, "-n", a.n, "-r", a.r], "llama-bench")
    report(t, res, f, wall, b)


def run_single_pi(t, a):
    """One pi5-class node (one thread, 10 GB/s / dilation, 2 MB L3) with memory for the whole model:
    what a single big-enough Pi would do, with no network."""
    cfg = {"name": "rpc-single-pi", "nodes": {"count": 1, "profile": "bigpi", "placement": "ccd"},
           "profiles": {"bigpi": {"cpu": 1, "memory": "40G", "mem_bw": 10}}, "cpu": {"mode": "share"},
           "emulation": {"dilation": DILATION, "rdt": True}}
    with stage0.up(t, cfg) as st:
        t.log(f"== single pi5-class node with the whole model, dilation {DILATION}, no network")
        t0 = time.monotonic()
        res = stage0.run_nodes(t, st, {0: [BIN / "llama-bench", *bench_args(a), "-t", 1]}, "llama-bench",
                               parse=False)[0]
        wall = time.monotonic() - t0
    report(t, res, DILATION, wall, {})


def run_single(t, a):
    cfg = {"name": "rpc-single", "nodes": {"count": 1, "profile": "big", "placement": "ccd"},
           "profiles": {"big": {"cpu": 16, "memory": "48G", "mem_bw": 55}}, "cpu": {"mode": "share"}}
    with stage0.up(t, cfg) as st:
        t.log("== single node: whole model, 16 CPUs (CCD 0), no network")
        t0 = time.monotonic()
        res = stage0.run_nodes(t, st, {0: [BIN / "llama-bench", *bench_args(a), "-t", 16]}, "llama-bench",
                               parse=False)[0]
        wall = time.monotonic() - t0
    report(t, res, 1, wall, {})


def report(t, res, f, wall, extra):
    tests = json.loads(res[res.index("["):res.rindex("]") + 1])
    rows = []
    for x in tests:
        kind = "prefill" if x["n_prompt"] else "decode"
        n = x["n_prompt"] or x["n_gen"]
        row = {"kind": kind, "tokens": n, "wall_tok_s": round(x["avg_ts"], 3), "wall_tok_s_sd": round(x["stddev_ts"], 3),
               "emulated_tok_s": round(x["avg_ts"] * f, 3)}
        rows.append(row)
        t.log(f"{kind:7} {n:4} tokens: {row['emulated_tok_s']:.2f} tok/s emulated "
              f"({row['wall_tok_s']:.3f} ± {row['wall_tok_s_sd']:.3f} wall)")
    t.log(f"llama-bench took {wall:.0f} s wall" + "".join(f"; {k} {v / 2**20:.1f} MiB" for k, v in extra.items()))
    gen = next((r for r in rows if r["kind"] == "decode"), None)
    if gen and extra.get("from_node0_bytes"):
        t.log("(node 0 link bytes cover the whole llama-bench run: load, warm-up, all tests)")
    t.data.update({"dilation": f, "results": rows, "wall_s": round(wall, 1), **extra})


def main():
    ap = argparse.ArgumentParser(prog="baseline_rpc", description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--nodes", type=int, choices=(8, 15), help="node 0 plus nodes running ggml-rpc-server")
    g.add_argument("--single", action="store_true", help="whole model on one 16-CPU node")
    g.add_argument("--single-pi", action="store_true", help="whole model on one pi5-class node (no network)")
    ap.add_argument("--split", choices=("layer", "tensor"), default="layer")
    ap.add_argument("--delay-zero", action="store_true", help="links keep their rates, delays set to 0")
    ap.add_argument("-p", type=int, default=128, help="prompt tokens (prefill test)")
    ap.add_argument("-n", type=int, default=32, help="generated tokens (decode test)")
    ap.add_argument("-r", type=int, default=2, help="repetitions")
    ap.add_argument("--warm", action="store_true", help="load once over undilated links first to fill the tensor cache")
    a = ap.parse_args()
    if os.geteuid() != 0:
        sys.exit("baseline_rpc: needs root (docker exec -u root swarm ...)")
    if stage0.ACTIVE.exists():
        sys.exit("baseline_rpc: something is up: run sim/swarm down first")
    if not MODEL.exists():
        sys.exit(f"baseline_rpc: no model at {MODEL}")
    name = ("single" if a.single else "single-pi" if a.single_pi else
            f"rpc{a.nodes}-{a.split}" + ("-nodelay" if a.delay_zero else ""))
    t = stage0.Test(name, quick=False, base="baseline")
    t.data.update({"llama.cpp": stage0.git_version(ROOT / "third_party" / "llama.cpp"),
                   "model": MODEL.name.split("-0000")[0]})
    t.log(f"### baseline {name}: {time.strftime('%Y-%m-%d %H:%M:%S')}; -p {a.p} -n {a.n} -r {a.r}")
    try:
        (run_single if a.single else run_single_pi if a.single_pi else run_rpc)(t, a)
        stage0.log_noise(t)
    finally:
        t.save()
        print(f"output in {t.out}", flush=True)


if __name__ == "__main__":
    main()
