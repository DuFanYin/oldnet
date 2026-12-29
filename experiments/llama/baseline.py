"""llama.cpp's RPC backend: one model split over emulated nodes, as a baseline (run as root in the container,
nothing up before).

  docker exec -u root oldnet uv run -m experiments.llama.baseline --nodes 8 [--warm] [--split layer] [-p 128 -n 32 -r 2]
  docker exec -u root oldnet uv run -m experiments.llama.baseline --single    # whole model on one 16-CPU node

Every node is pi5-class (pi5()); node 0 runs llama-bench and drives a ggml-rpc-server in every
other node. llama-bench's wall-clock rates are multiplied by the dilation to give emulated tokens per second. Output
goes to runs/baseline/<name>-<time>/.
"""

import argparse
import functools
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from common.budget import stage_bytes_of
from common.record import ExperimentTest, git_version
from common.signals import deferred_signals, end_on
from emulator import lifecycle
from emulator.cluster.cluster import Node
from emulator.cluster.config import DILATION, PROFILES, Config, Emulation, Nodes, Profile, nodes_config
from emulator.host.this_host import CCD0
from emulator.kernel import cgroup, launch, netns
from emulator.measure.noise import log_noise
from experiments import BUILD, LLAMA, MODEL, model_tag

PROG = "experiments.llama.baseline"
BIN = LLAMA / "build" / "bin"
CACHE = MODEL.parent / "rpc-cache"
PORT = 50052
BUFFER_GIB = 0.75  # llama.cpp's compute buffers, KV and state per node (an 8-node run's peaks are within it)


@dataclass(frozen=True)
class ModelFacts:
    """How many layers the model has; the weights of its heaviest layer, and its token embedding's, GiB"""

    layers: int
    max_layer_gib: float
    embedding_gib: float


@functools.cache
def model_facts() -> ModelFacts:
    """Of the model's files' headers (model-info): the budget of the layout of a stage a layer, whose first stage has
    the embedding among its tables"""

    def said(*args: object) -> str:
        return subprocess.run(
            [BUILD / "model-info", *map(str, args)], capture_output=True, text=True, check=True
        ).stdout

    layers = int(re.findall(r"^\S+\.block_count = (\d+)$", said("--info", MODEL), re.M)[0])
    stages = stage_bytes_of(said("--layout", MODEL, layers, 1))
    return ModelFacts(layers, max(s["weights"] for s in stages) / 2**30, stages[0]["tables"] / 2**30)


def layout(nodes: int) -> tuple[int, int]:
    """Layers kept on node 0 (k) and the most layers any node holds."""
    layers = model_facts().layers
    k = max(1, round(layers / nodes))
    return k, max(k, math.ceil((layers - k) / (nodes - 1)))


def pi5(memory: str) -> Profile:
    """a pi5-class node of a whole thread and that much memory (the emulator's pi5 profile otherwise)"""
    return {**PROFILES["pi5"], "cpu": 1, "memory": memory}


def config(nodes: int, delay_zero: bool = False) -> Config:
    _, max_layers = layout(nodes)
    model = model_facts()
    # (the embedding is node 0's), up to the next half
    mem_gib = math.ceil((max_layers * model.max_layer_gib + BUFFER_GIB + model.embedding_gib) * 2) / 2
    return nodes_config(
        f"rpc{nodes}" + ("-nodelay" if delay_zero else ""),
        Nodes(nodes, pi5(f"{int(mem_gib * 1024)}M")),
        emulation=Emulation(DILATION, rdt=True),
        network={"delay": "0ms", "jitter": "0ms"} if delay_zero else None,
    )


def wait_port(ns: str, ip: str, port: int, timeout: float = 60) -> None:
    """Wait until ip:port accepts connections, connecting from inside netns ns."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = subprocess.run(
            [
                "ip",
                "netns",
                "exec",
                ns,
                "python3",
                "-c",
                f"import socket; socket.create_connection(('{ip}', {port}), 1).close()",
            ],
            capture_output=True,
        )
        if r.returncode == 0:
            return
        time.sleep(0.5)
    raise RuntimeError(f"rpc-server at {ip}:{port} did not come up")


def link_bytes(node: Node) -> tuple[int, int]:
    """bytes to the node and from it so far (its eth0's received and sent)"""
    st = netns.link_stats(node.ns)["eth0"]
    return st["rx"]["bytes"], st["tx"]["bytes"]


def bench_args(a: argparse.Namespace) -> list[object]:
    return ["-m", MODEL, "-p", a.p, "-n", a.n, "-r", a.r, "-o", "json"]  # single-node run


def rpc_session(
    t: ExperimentTest, cfg: Config, a: argparse.Namespace, bench: Sequence[object], tag: str
) -> tuple[str, float, dict[str, int], float]:
    """Bring up cfg, start a ggml-rpc-server in every node but node 0, and run llama-bench with the test arguments
    `bench` on node 0. Returns (llama-bench output, wall seconds, bytes to and from node 0, dilation)."""
    with lifecycle.emulated(t, cfg) as emu:
        cluster = emu.cluster
        f = cluster.dilation
        head, workers = cluster.nodes[0], cluster.nodes[1:]
        k, max_layers = layout(len(cluster.nodes))
        t.log(
            f"== {cluster.name}: {len(cluster.nodes)} nodes, {k} layers on node 0, up to {max_layers} per "
            f"node, memory {cluster.profiles[0].memory >> 20} MiB each, "
            f"split {a.split}, dilation {f:g}, each node's link {asdict(cluster.link)}"
        )
        CACHE.mkdir(exist_ok=True)
        env = dict(os.environ, LLAMA_CACHE=str(CACHE))
        servers = {}
        for w in workers:
            out = t.out / f"{tag}.rpc-server.{w.ns}.out"
            with open(out, "w") as fh:
                servers[w.id] = subprocess.Popen(
                    launch.argv(cluster, w, [BIN / "ggml-rpc-server", "-H", w.ip, "-p", PORT, "-c", "-t", 1]),
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
        try:
            for w in workers:
                wait_port(head.ns, w.ip, PORT)
            rpc = ",".join(f"{w.ip}:{PORT}" for w in workers)
            # -ngl: the first k layers stay on node 0's CPU, the rest and the output layer go to RPC
            cmd = [
                BIN / "llama-bench",
                "-m",
                MODEL,
                *bench,
                "-o",
                "json",
                "-t",
                1,
                "-ngl",
                model_facts().layers + 1 - k,
                "-sm",
                a.split,
                "--rpc",
                rpc,
                "-ts",
                "/".join("1" for _ in workers),
            ]
            tx0, rx0 = link_bytes(head)
            t0 = time.monotonic()
            res = emu.run_nodes(t, {head.id: cmd}, tag, parse=False)[head.id]
            wall = time.monotonic() - t0
            tx1, rx1 = link_bytes(head)
            peaks = [int((cgroup.NODES / n.ns / "memory.peak").read_text()) for n in cluster.nodes]
            t.log(
                f"{tag}: memory peak node 0 {peaks[0] / 2**30:.2f} GiB, other nodes up to "
                f"{max(peaks[1:]) / 2**30:.2f} GiB"
            )
            t.data.setdefault("memory_peak_gib", {})[tag] = [round(p / 2**30, 3) for p in peaks]
        finally:
            with deferred_signals():
                for p in servers.values():
                    p.terminate()
                for p in servers.values():
                    p.wait()
    return res, wall, {"to_node0_bytes": tx1 - tx0, "from_node0_bytes": rx1 - rx0}, f


def run_rpc(t: ExperimentTest, a: argparse.Namespace) -> None:
    """llama-bench over the nodes that a.nodes says, after a load over undilated links if a.warm"""
    cfg = config(a.nodes, a.delay_zero)
    if a.warm:
        # Fill the rpc-servers' tensor cache over undilated links: loading is not what is measured.
        warm = dict(cfg, name=cfg["name"] + "-warm", emulation={"dilation": 1})  # no caps, real-speed links
        _, wall, b, _ = rpc_session(t, warm, a, ["-p", 0, "-n", 1, "-r", 1, "--no-warmup"], "warm")
        t.log(f"warm-up load: {wall:.0f} s wall, {b['from_node0_bytes'] / 2**30:.2f} GiB sent from node 0")
        t.data["warm"] = {"wall_s": round(wall, 1), **b}
    res, wall, b, f = rpc_session(t, cfg, a, ["-p", a.p, "-n", a.n, "-r", a.r], "llama-bench")
    report(t, res, f, wall, b)


def run_single_pi(t: ExperimentTest, a: argparse.Namespace) -> None:
    """llama-bench on one pi5-class node with memory for the whole model: what a single big-enough Pi would do"""
    cfg = nodes_config("rpc-single-pi", Nodes(1, pi5("40G")), emulation=Emulation(DILATION, rdt=True))
    with lifecycle.emulated(t, cfg) as emu:
        t.log(f"== single pi5-class node with the whole model, dilation {DILATION}, no network")
        t0 = time.monotonic()
        res = emu.run_nodes(t, {0: [BIN / "llama-bench", *bench_args(a), "-t", 1]}, "llama-bench", parse=False)[0]
        wall = time.monotonic() - t0
    report(t, res, DILATION, wall, {})


def run_single(t: ExperimentTest, a: argparse.Namespace) -> None:
    """llama-bench with the whole model on one node of 16 CPUs"""
    cfg = {
        "name": "rpc-single",
        "nodes": {"count": 1, "profile": "big", "placement": "ccd", "cpus": CCD0},
        "profiles": {"big": {"cpu": 16, "memory": "48G", "mem_bw": 55}},
        "cpu": {"mode": "pin"},
    }
    with lifecycle.emulated(t, cfg) as emu:
        t.log("== single node: whole model, 16 CPUs (CCD 0), no network")
        t0 = time.monotonic()
        res = emu.run_nodes(t, {0: [BIN / "llama-bench", *bench_args(a), "-t", 16]}, "llama-bench", parse=False)[0]
        wall = time.monotonic() - t0
    report(t, res, 1, wall, {})


def report(t: ExperimentTest, res: str, f: float, wall: float, extra: dict[str, int]) -> None:
    tests = json.loads(res[res.index("[") : res.rindex("]") + 1])
    rows = []
    for x in tests:
        kind = "prefill" if x["n_prompt"] else "decode"
        n = x["n_prompt"] or x["n_gen"]
        row = {
            "kind": kind,
            "tokens": n,
            "wall_tok_s": round(x["avg_ts"], 3),
            "wall_tok_s_sd": round(x["stddev_ts"], 3),
            "emulated_tok_s": round(x["avg_ts"] * f, 3),
        }
        rows.append(row)
        t.log(
            f"{kind:7} {n:4} tokens: {row['emulated_tok_s']:.2f} tok/s emulated "
            f"({row['wall_tok_s']:.3f} ± {row['wall_tok_s_sd']:.3f} wall)"
        )
    t.log(f"llama-bench took {wall:.0f} s wall" + "".join(f"; {k} {v / 2**20:.1f} MiB" for k, v in extra.items()))
    gen = next((r for r in rows if r["kind"] == "decode"), None)
    if gen and extra.get("from_node0_bytes"):
        t.log("(node 0 link bytes cover the whole llama-bench run: load, warm-up, all tests)")
    t.data.update({"dilation": f, "results": rows, "wall_s": round(wall, 1), **extra})


def main() -> None:
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n")[0])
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
    lifecycle.needs_root_and_nothing_up(PROG)
    end_on(PROG)
    if not MODEL.exists():
        sys.exit(f"{PROG}: no model at {MODEL}")
    name = (
        "single"
        if a.single
        else "single-pi"
        if a.single_pi
        else f"rpc{a.nodes}-{a.split}" + ("-nodelay" if a.delay_zero else "")
    )
    t = ExperimentTest(name, "baseline")
    t.data.update({"llama.cpp": git_version(LLAMA), "model": model_tag(MODEL)})
    t.log(f"### baseline {name}: {time.strftime('%Y-%m-%d %H:%M:%S')}; -p {a.p} -n {a.n} -r {a.r}")
    try:
        (run_single if a.single else run_single_pi if a.single_pi else run_rpc)(t, a)
        log_noise(t)
    finally:
        t.save()
        print(f"output in {t.out}", flush=True)


if __name__ == "__main__":
    main()
