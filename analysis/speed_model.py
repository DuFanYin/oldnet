"""Performance model of decoding on many small nodes: the formulas, the fit to measured runs,
and the bounds they give. Writes docs/figures/model_*.svg and prints the numbers.

  docker exec oldnet uv run --group plots -m analysis.speed_model

Decode is memory bound: a node's time for a step is the bytes it reads over its effective
bandwidth. Bytes per layer come from `model-info --costs`; the effective bandwidths, hop time
and per-node overhead are fitted on the newest 8-node single-request engine run.
"""
import copy
import functools
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from analysis import figures as fg
from analysis import layouts as layoutmod
from analysis.analyze import PIPE_GBS
from emulator import network
from emulator.devices import DEVICES
from emulator.topo import rate_bps, time_us
from experiments import MODEL, ROOT

MIB = 2**20
E, NU = 256, 8                  # routed experts per layer, used per token
DELTA, RATE = 0.2e-3, 1e9 / 8   # one link: delay (s), rate (B/s): the emulated access links
FAST = (0.05e-3, 10e9 / 8)      # a faster network, for comparison
M_VEC = 2048 * 4                # one hidden vector (f32): what a split layer exchanges
ALLREDUCES = 2                  # exchanges per layer when a whole layer is split (mixer, MoE)
HIDDEN = 2048 * 4 * 4           # the hidden state a stage passes to the next ([n_embd, hc] f32)
FABRIC_DELAY = 0.3e-3           # a fabric link's delay (s), as emulator/topologies/tree32.toml's
FIXED_MIB, GRAPH_MIB = 31, 1.1  # a node's memory beyond what it stores: loaded and idle; kept graphs per
                                # layer it holds (P = 8; measured)
SPLIT_P = (2, 4, 8, 16)         # nodes per layer the engine can split over (QSA has 16 query heads)
# QSA, for the reads that grow with the context (from the GGUF; costs()["cache"] marks the layers)
Q_HEADS, KV_HEADS = 16, 2       # query heads, KV heads: 8 query heads share one KV head
BUDGET, KPOOL, IDX_DIM = 2048, 4, 128   # positions the indexer keeps, positions per block, indexer key size


# ---------------------------------------------------------------- inputs

def layer_bytes(c=None):
    """per layer: bytes read per token but the routed experts, one routed expert; the head (of MODEL, or
    of the costs c of another model)"""
    c = c or layoutmod.costs(MODEL)
    e_, nu = c["arch"]["experts"], c["arch"]["used"]
    read, head, stored = c["read"], c["head"], c["stored"]
    exp = [(s - r) / (e_ - nu) for s, r in zip(stored, read, strict=False)]   # one routed expert, per layer
    dense = [r - nu * e for r, e in zip(read, exp, strict=False)]
    return dense, exp, head


@functools.cache
def max_experts(P, n_exp=E, used=NU, trials=200000):
    """expected experts of a token on the node holding the most of them, its `used` experts uniform
    over P nodes of n_exp / P each (a split layer waits for that node)"""
    import random
    rng = random.Random(1)
    tot = 0
    for _ in range(trials):
        cnt = [0] * P
        for e in rng.sample(range(n_exp), used):
            cnt[e * P // n_exp] += 1
        tot += max(cnt)
    return tot / trials


def qsa_layers():
    return [i for i, c in enumerate(layoutmod.costs(MODEL)["cache"]) if c > 0], layoutmod.costs(MODEL)["cache"]


def fit_run():
    runs = sorted(d for d in (ROOT / "runs" / "engine").glob("emu8-bytes-2*") if (d / "breakdown.json").exists())
    d = runs[0]                 # the first 8-node runs are single requests
    b = json.loads((d / "breakdown.json").read_text())
    s = json.loads((d / "summary.json").read_text())
    return d, b, s


def fit(dense, exp, head):
    d, b, s = fit_run()
    read = [x + NU * e for x, e in zip(dense, exp, strict=False)]
    ranges = s["plan"]["ranges"]
    t = [ms / 1e3 for ms in b["per_node_compute_ms"]]
    by = [sum(read[x:y + 1]) for x, y in ranges]
    bl = sum(by[:-1]) / sum(t[:-1])                           # layers
    bh = head / (t[-1] - by[-1] / bl)                          # the output head, on the last node
    n = b["nodes"]
    hop = b["hop_ms"] / 1e3
    eps = (b["ms"]["total"] / 1e3 - sum(t) - n * hop) / n      # graph build, threads, sampling
    return {"run": d.name, "git": s.get("git"), "bl": bl, "bh": bh, "hop": hop, "eps": eps}


# ---------------------------------------------------------------- model

def u(k):
    """Distinct experts a layer reads for k tokens, routing uniform: E (1 - (1 - n/E)^k)."""
    return E * (1 - (1 - NU / E) ** k)


class Model:
    def __init__(self, dense, exp, head, p):
        self.dense, self.exp, self.head, self.p = dense, exp, head, p
        self.L = len(dense)
        self.tc = (sum(dense) + NU * sum(exp)) / p["bl"] + head / p["bh"]   # compute per token, one request
        self.tl = [(x + NU * e) / p["bl"] for x, e in zip(dense, exp, strict=False)]
        self.th = head / p["bh"]
        self._seg = {}

    def qsa_bytes(self, ctx, kv_per_pos):
        """Bytes one QSA layer reads per decode token at context ctx beyond its weights. ggml's CPU
        attention scans the cache once per query head, so each KV head's keys and values are read by
        its 8 query heads; with 2 MB of L3 a node reads them from memory each time. It skips the
        positions the mask hides (at most BUDGET + KPOOL - 1 stay), but reads every mask entry; the
        indexer reads every pooled key."""
        n_kv = max(256, -(-ctx // 256) * 256)
        n_pool = max(64, -(-(ctx // KPOOL + 1) // 64) * 64)
        seen = min(ctx, BUDGET + KPOOL - 1)
        return Q_HEADS * seen * kv_per_pos / KV_HEADS + Q_HEADS * n_kv * 2 + n_pool * IDX_DIM * 2

    def single(self, n, hop=None):
        """One request over a layer pipeline of n nodes (s per token)."""
        return self.tc + n * ((self.p["hop"] if hop is None else hop) + self.p["eps"])

    def seg(self, costs, m, head=0.0):
        """Slowest node when costs (+ head on the last) are split over m nodes as evenly as possible."""
        key = (tuple(costs), min(m, len(costs)), head)
        if key not in self._seg:
            r = layoutmod.split(list(costs), head, key[1])
            self._seg[key] = max(layoutmod.node_costs(list(costs), head, r))
        return self._seg[key]

    def split_measured(self, c, ranges, P, delta=DELTA, rate=RATE, x=None):
        """One request over stages of P nodes, each a range of layers split over its nodes
        (docs/compute.md): a node reads what every node holds whole, its KV
        head's K and V projections, 1/P of the rest of the dense part and the experts of the token on
        the busiest node; an all-reduce per layer after the mixer and after the experts, each one way to
        every other node (P - 1 hidden vectors on the link); a hop between stages."""
        mp = max_experts(P)
        x = 4 * delta if x is None else x
        t = 0.0
        for il in range(self.L):
            rep_, kv = c["rep_read"][il], c["kv"][il]
            other = c["read"][il] - rep_ - kv - NU * self.exp[il]
            t += (rep_ + kv / layoutmod.KV_HEADS + other / P + mp * self.exp[il]) / self.p["bl"]
        rows = layoutmod.head_rows(c["vocab"], P)
        t += max(layoutmod.shard_bytes(c, lo, hi) for lo, hi in rows) / self.p["bh"]
        allreduce = 2 * delta + (P - 1) * M_VEC / rate + x + self.p["eps"]
        return t + self.L * ALLREDUCES * allreduce + len(ranges) * (self.p["hop"] + self.p["eps"])

    def experts_only(self, P, delta=DELTA, rate=RATE):
        """One request, the routed experts of every layer on P expert nodes: the stage sends the
        hidden vector to the k nodes holding a chosen expert and gets the n outputs back."""
        k = P * (1 - (1 - 1 / P) ** NU)
        own = sum(NU * e for e in self.exp) / self.p["bl"]
        far = sum(math.ceil(NU / P) * e for e in self.exp) / self.p["bl"]
        return self.tc - own + far + self.L * (4 * delta + (k + NU) * M_VEC / rate)

    def thr_pipeline(self, n):
        return 1 / self.seg(self.tl, n, self.th)

    def thr_head_split(self, n, k=1):
        """Many requests: layers over n - H nodes, the head split by vocabulary rows over H; with
        k sequences batched per step, a layer reads its dense part once and the experts they pick."""
        tl = [(x + u(k) * e) / self.p["bl"] for x, e in zip(self.dense, self.exp, strict=False)]
        best = 0
        for h in range(1, n):
            best = max(best, k / max(self.seg(tl, n - h), self.th / h))
        return best

    def thr_ep(self, n, k=1):
        """Many requests: dense parts over Ns nodes, head over H, routed experts over Ne; k sequences
        batched per step. Links bound it too: a stage node gets n expert outputs per token and layer,
        an expert node sends L n / Ne of them per token (one hidden vector each)."""
        td = [x / self.p["bl"] for x in self.dense]
        te = sum(u(k) * e for e in self.exp) / self.p["bl"]
        best = 0
        for h in range(1, n - 1):
            for ne in range(1, n - h):
                ns = n - h - ne
                layers = math.ceil(self.L / min(ns, self.L))
                step = max(self.seg(td, ns), self.th / h, te / ne,
                           layers * k * NU * M_VEC / RATE, self.L * k * NU * M_VEC / (ne * RATE))
                best = max(best, k / step)
        return best


# ---------------------------------------------------------------- calibrated (nodes with a Pi 5's CPU)

def newest(pattern):
    runs = sorted((ROOT / "runs" / "engine").glob(pattern))
    runs = [d for d in runs if (d / "breakdown.json").exists()]
    if not runs:
        raise SystemExit(f"model: no run {pattern}")
    return runs[-1]


def run_data(d):
    return json.loads((d / "breakdown.json").read_text()), json.loads((d / "summary.json").read_text())


STATE_BYTES = 128 * 128 * 32 * 4	# a Gated DeltaNet layer's state (S x S x value heads, f32)
CACHE = 512 * 1024			# a core's cache on the devices (the engine's padding uses the same)


class Calib:
    """One request on nodes of a device (run.py --device pi5|pi4; docs/results/performance-model.md).

    A node's step: memory-bound bytes over one bandwidth b per device (its weights, and its share of
    each DeltaNet state, read and written, when it does not fit a core's cache), the head over b_H;
    CPU per layer: c_1 in a pipeline (one graph per node), c_r + c_s / P + c_p (P - 1) with layers
    split over P nodes (three graphs per layer; c_p: adding the P partial sums, sending P - 1 messages).
    Two all-reduces per layer, each the links' one way 2 delta + (P - 1) m / R and the slowest of P nodes'
    jitter theta sqrt(2 ln P) (the expected maximum of P draws); after the experts also the busiest
    node's extra experts (m_P - n / P) e / b. Fitted on the 8-node pipeline and split layers with
    P = 2, 4, 8; other runs are tests."""

    FIT_P = (2, 4, 8)
    # the model's shape (Qwen4-35B-A3B; Current.for_model takes another's)
    E, NU, M_VEC, HIDDEN, STATE = E, NU, M_VEC, HIDDEN, STATE_BYTES

    def __init__(self, m, c, device="pi5"):
        self.m, self.c, self.device = m, c, device
        L = m.L
        self.pipe_run = newest(f"emu8-bytes-h1-{device}-2*")
        b, s = run_data(self.pipe_run)
        cap = self.cap = s.get("mem_bw") or PIPE_GBS
        rng, rows = s["plan"]["ranges"], s["plan"]["head_rows"]
        if len(rows) != 1:
            raise SystemExit("model: the pipeline fit wants one head node")
        gbs = s["mbm"]["gb_s"]
        mem_cap = [x * g / cap for x, g in zip(b["per_node_mem_ms"], gbs, strict=False)]
        n = len(mem_cap)
        lay = [sum(self.mem_bytes(il, 1) for il in range(x, y + 1)) for x, y in rng]
        self.b = sum(lay) / (sum(mem_cap[:len(rng)]) / 1e3)
        self.bh = c["head"] / (mem_cap[-1] / 1e3)
        cpu = [cm - mm + bu for cm, mm, bu in
               zip(b["per_node_compute_ms"], b["per_node_mem_ms"], b["per_node_build_ms"], strict=False)]
        self.c_pipe = sum(cpu) / 1e3 / L
        self.hop = b["hop_ms"] / 1e3
        self.tc = sum(self.mem_bytes(il, 1) for il in range(L)) / self.b + c["head"] / self.bh + L * self.c_pipe
        self.eps = (b["corrected"]["total_ms"] / 1e3 - self.tc - n * self.hop) / n
        # split layers: CPU per layer and the slowest node's jitter from P = 2, 4, 8
        self.split_runs = {P: newest(f"emu{n_}-bytes-s{P}-spread-{device}-2*") for P, n_ in ((2, 14), (4, 12), (8, 8))}
        cpu_pts, jit_pts = [], []
        e = sum(m.exp) / L
        for P, d in self.split_runs.items():
            b, s = run_data(d)
            nn = s["nodes"]
            per = [cm - mm + bu for cm, mm, bu in
                   zip(b["per_node_compute_ms"], b["per_node_mem_ms"], b["per_node_build_ms"], strict=False)]
            cpu_pts.append((P, sum(sum(per[g:g + P]) / P for g in range(0, nn, P)) / 1e3 / L))
            g_mean = sum(s["mbm"]["gb_s"]) / nn		# the bandwidth the run's nodes read at (bursts)
            imb = (max_experts(P) - NU / P) * e / (self.b * g_mean / cap)
            jit_pts.append((P, b["sync_ms"]["slowest_node"] / 1e3 - imb / 2))	# half the all-reduces wait for experts
        self.c_r, self.c_s, self.c_p = solve3([(1, 1 / P, P - 1) for P, _ in cpu_pts], [y for _, y in cpu_pts])
        xs = [math.sqrt(2 * math.log(P)) for P, _ in jit_pts]
        self.theta = sum(x * y for x, (_, y) in zip(xs, jit_pts, strict=False)) / sum(x * x for x in xs)
        b8, _ = run_data(self.split_runs[8])
        self.step_hop = b8["between_groups_ms"] / 1e3 - self.hop	# node 0 to the rest of stage 0

    def mem_bytes(self, il, P):
        """memory-bound bytes per token of layer il on one of P nodes: its share of the weights (the
        token's experts spread evenly) and, if its share of a DeltaNet state does not fit a core's
        cache, that share read and written"""
        c, m = self.c, self.m
        r, kv = c["rep_read"][il], c["kv"][il]
        other = c["read"][il] - r - kv - self.NU * m.exp[il]
        w = (r + kv * (1 if P == 1 else 1 / layoutmod.KV_HEADS) + other / P + self.NU / P * m.exp[il] if P > 1
             else c["read"][il])
        state = self.STATE / P if c["cache"][il] == 0 else 0	# no cache growing with the context: DeltaNet
        return w + (2 * state if state > CACHE else 0)

    def jitter(self, P):
        return self.theta * math.sqrt(2 * math.log(P))

    def cpu(self, P):
        return self.c_r + self.c_s / P + self.c_p * (P - 1)

    def split(self, ranges, P, delta=DELTA, rate=RATE, cpu_scale=1.0):
        c, m = self.c, self.m
        t = sum(self.mem_bytes(il, P) for il in range(m.L)) / self.b
        rows = layoutmod.head_rows(c["vocab"], P)
        t += max(layoutmod.shard_bytes(c, lo, hi) for lo, hi in rows) / self.bh
        t += cpu_scale * m.L * self.cpu(P)
        e = sum(m.exp) / m.L
        allreduce = 2 * delta + (P - 1) * self.M_VEC / rate + self.jitter(P)
        imb = (max_experts(P, self.E, self.NU) - self.NU / P) * e / self.b
        return t + m.L * (ALLREDUCES * allreduce + imb) + len(ranges) * self.hop + self.step_hop

    def pipeline(self, n, delta=DELTA, rate=RATE, x=None, cpu_scale=1.0):
        """n nodes of whole layers, the head on the last or split over H nodes of its own (plan.py's
        layout; they compute at once); the measured hop has Linux's extra round trip (x = 4 delta)"""
        hop = self.hop if x is None else 2 * delta + 32768 / rate + x
        _, rows = layoutmod.layout(self.c, n)
        head = self.c["head"] / self.bh
        shards = max(layoutmod.shard_bytes(self.c, lo, hi) for lo, hi in rows) / self.bh if rows else head
        return self.single(cpu_scale) - head + shards + n * (hop + self.eps)

    def single(self, cpu_scale=1.0):
        return self.tc + (cpu_scale - 1) * self.m.L * self.c_pipe


def read_runs(path):
    """the run directories a list file names, one per line (runs/old/scale/fit.sh and topo_engine.sh
    write them): what a fit uses is given, not the newest runs that happen to match"""
    runs = [ROOT / line.strip() for line in open(path) if line.strip()]
    missing = [d for d in runs if not (d / "breakdown.json").exists()]
    if missing:
        raise SystemExit(f"model: {path}: no breakdown.json in {', '.join(d.name for d in missing)}")
    return runs


def pick(runs, prefix):
    """the one run of runs whose name starts with prefix"""
    found = [d for d in runs if d.name.startswith(prefix)]
    if len(found) != 1:
        raise SystemExit(f"model: {len(found)} runs {prefix}* in the list, want one")
    return found[0]


class Current(Calib):
    """One request on the engine as it is now (multicast all-reduces, kept graphs, the engine's own
    hyper-connection ops): Calib's terms fitted on the runs
    given (the pipeline of 8 nodes, split layers 7 x 2, 3 x 4 and 1 x 8), and an all-reduce of multicast
    partial sums: 2 delta + kappa (P - 1) m / R + theta sqrt(2 ln P), the partial sum crossing its sender's link
    once and each downlink taking the others' partial sums, fewer at once the more the nodes are ready one
    after another (kappa from the runs, about 0.5). A pass between stages grows with its path's
    delay (beta: the delay and the round trips TCP's slow start adds), the fabric links of other
    topologies included (pass_paths)."""

    def __init__(self, m, c, runs, device="pi5"):
        self.m, self.c, self.device = m, c, device
        L = m.L
        self.pipe_run = pick(runs, f"emu8-bytes-h1-{device}-")
        b, s = run_data(self.pipe_run)
        cap = self.cap = s.get("mem_bw") or PIPE_GBS
        rng = s["plan"]["ranges"]
        gbs = s["mbm"]["gb_s"]
        mem_cap = [x * g / cap for x, g in zip(b["per_node_mem_ms"], gbs, strict=False)]
        n = len(mem_cap)
        lay = [sum(self.mem_bytes(il, 1) for il in range(x, y + 1)) for x, y in rng]
        self.b = sum(lay) / (sum(mem_cap[:len(rng)]) / 1e3)
        self.bh = c["head"] / (mem_cap[-1] / 1e3)
        cpu = [cm - mm + bu for cm, mm, bu in
               zip(b["per_node_compute_ms"], b["per_node_mem_ms"], b["per_node_build_ms"], strict=False)]
        self.c_pipe = sum(cpu) / 1e3 / L
        self.hop = b["hop_ms"] / 1e3
        self.tc = sum(self.mem_bytes(il, 1) for il in range(L)) / self.b + c["head"] / self.bh + L * self.c_pipe
        self.eps = (b["corrected"]["total_ms"] / 1e3 - self.tc - n * self.hop) / n
        self.split_runs = {P: pick(runs, f"emu{n_}-bytes-s{P}-mcast-spread-{device}-")
                           for P, n_ in ((2, 14), (4, 12), (8, 8))}
        cpu_pts, jit_pts, net_pts = [], [], []
        e = sum(m.exp) / L
        for P, d in self.split_runs.items():
            b, s = run_data(d)
            nn = s["nodes"]
            per = [cm - mm + bu for cm, mm, bu in
                   zip(b["per_node_compute_ms"], b["per_node_mem_ms"], b["per_node_build_ms"], strict=False)]
            cpu_pts.append((P, sum(sum(per[g:g + P]) / P for g in range(0, nn, P)) / 1e3 / L))
            g_mean = sum(s["mbm"]["gb_s"]) / nn
            imb = (max_experts(P) - NU / P) * e / (self.b * g_mean / cap)
            jit_pts.append((P, b["sync_ms"]["slowest_node"] / 1e3 - imb / 2))
            net_pts.append((P, b["sync_ms"]["network"] / 1e3 - 2 * DELTA))
        self.c_r, self.c_s, self.c_p = solve3([(1, 1 / P, P - 1) for P, _ in cpu_pts], [y for _, y in cpu_pts])
        xs = [math.sqrt(2 * math.log(P)) for P, _ in jit_pts]
        self.theta = sum(x * y for x, (_, y) in zip(xs, jit_pts, strict=False)) / sum(x * x for x in xs)
        xs = [(P - 1) * M_VEC / RATE for P, _ in net_pts]
        self.kappa = sum(x * y for x, (_, y) in zip(xs, net_pts, strict=False)) / sum(x * x for x in xs)
        b8, _ = run_data(self.split_runs[8])
        self.step_hop = b8["between_groups_ms"] / 1e3 - self.hop
        # a pass between stages beyond its serialisation, in one-way delays of its path: the delay
        # itself and the round trips TCP's slow start adds (32 KB is more than the first window)
        self.beta = (self.hop - HIDDEN / RATE) / (2 * DELTA)
        self.delta, self.rate, self.memory_mib = DELTA, RATE, DEVICES[device].memory_mib

    def on(self, device):
        """the model for nodes of another device (emulator/devices.py), from this one fitted on pi5 runs:
        bandwidths in the ratio of the devices'; CPU per layer in the ratio of their CPUs, graph ops
        (c_s, a pipeline layer) by the graph-op ratio and the rest (c_r, c_p, jitter, per node and
        step) by the single-thread one; the device's link rate for all-reduces and passes (a pass's
        serialisation changes, its delays do not); the memory a node gets on it"""
        d, here = DEVICES[device], DEVICES[self.device]
        if not d.cpu:
            raise SystemExit(f"model: {device}'s CPU is not emulated")
        new = copy.copy(self)
        bw = d.mem_bw / here.mem_bw
        ops, sw = (d.cpu[k] / here.cpu[k] for k in (0, 1))
        new.device, new.memory_mib = device, d.memory_mib
        new.b, new.bh = self.b * bw, self.bh * bw
        new.c_pipe, new.c_s = self.c_pipe * ops, self.c_s * ops
        new.c_r, new.c_p, new.theta, new.eps = self.c_r * sw, self.c_p * sw, self.theta * sw, self.eps * sw
        new.rate = rate_bps(d.link) / 8
        new.hop = self.hop - self.HIDDEN / self.rate + self.HIDDEN / new.rate
        m, c = self.m, self.c
        new.tc = sum(new.mem_bytes(il, 1) for il in range(m.L)) / new.b + c["head"] / new.bh + m.L * new.c_pipe
        return new

    def for_model(self, path):
        """the model for another GGUF of the same architecture (Qwen3.8-Flash-Next): its bytes per layer
        and shape (experts, hidden size, DeltaNet heads); the CPU of graph ops per layer (c_s, a pipeline
        layer) in the ratio of the hidden sizes; a pass's serialisation for its hidden state; the
        bandwidths, all-reduces and the rest as fitted"""
        c = layoutmod.costs(path)
        a, here = c["arch"], self.c["arch"]
        new = copy.copy(self)
        new.c = c
        new.E, new.NU = a["experts"], a["used"]
        new.M_VEC, new.HIDDEN = a["n_embd"] * 4, a["n_embd"] * a["hc"] * 4
        new.STATE = a["ssm_state"] ** 2 * a["ssm_vheads"] * 4
        new.m = Model(*layer_bytes(c), self.m.p)
        w = a["n_embd"] / here["n_embd"]
        new.c_s, new.c_pipe = self.c_s * w, self.c_pipe * w
        new.hop = self.hop - self.HIDDEN / self.rate + new.HIDDEN / self.rate
        new.tc = sum(new.mem_bytes(il, 1) for il in range(new.m.L)) / new.b + c["head"] / new.bh + new.m.L * new.c_pipe
        return new

    def split(self, ranges, P, delta=None, rate=None, cpu_scale=1.0, fabric=()):
        """fabric: the fabric delays the passes between stages cross (pass_paths), each pass longer
        by beta times its own; delta, rate: the access links' (default the device's)"""
        c, m = self.c, self.m
        delta, rate = delta or self.delta, rate or self.rate
        t = sum(self.mem_bytes(il, P) for il in range(m.L)) / self.b + self.beta * sum(fabric)
        rows = layoutmod.head_rows(c["vocab"], P)
        t += max(layoutmod.shard_bytes(c, lo, hi) for lo, hi in rows) / self.bh
        t += cpu_scale * m.L * self.cpu(P)
        e = sum(m.exp) / m.L
        allreduce = 2 * delta + self.kappa * (P - 1) * self.M_VEC / rate + self.jitter(P)
        imb = (max_experts(P, self.E, self.NU) - self.NU / P) * e / self.b
        return t + m.L * (ALLREDUCES * allreduce + imb) + len(ranges) * self.hop + self.step_hop


def pass_paths(topology, n, P, leaf_size, spines=4, fabric_delay=FABRIC_DELAY):
    """the fabric delay (s, one way) each of the n / P stages' passes to the next crosses, the last
    stage's to the first included (the token going back to node 0), on the network emulator/network.py
    builds: stages of P consecutive nodes, access switches of leaf_size"""
    nodes = [{"id": i, "ns": f"n{i}"} for i in range(n)]
    link = {"rate": "1gbit", "delay": f"{DELTA * 1e3:g}ms", "jitter": "0ms", "loss": "0%"}
    fab = dict(link, rate="10gbit", delay=f"{fabric_delay * 1e3:g}ms")
    net = network.build(topology, nodes, leaf_size, spines, link, fab, lambda x: x)
    G = n // P
    return [sum(time_us(ln["link"]["delay"]) for ln in network.path(net, nodes, g * P, (g + 1) % G * P)
                if ln["kind"] == "fabric") / 1e6 for g in range(G)]


def scale_main(fit_list, topo_list=None):
    """the current engine's model fitted on the runs of fit_list, checked on the topology runs of
    topo_list, and its layouts from 8 to 1024 nodes on the four topologies (single request)"""
    dense, exp, head = layer_bytes()
    m = Model(dense, exp, head, fit(dense, exp, head))
    c = layoutmod.costs(MODEL)
    cur = Current(m, c, read_runs(fit_list))
    print(f"fit on the runs of {fit_list}")
    print(f"current engine (pi5, {cur.pipe_run.name}): b {cur.b / 1e9:.2f}, b_H {cur.bh / 1e9:.2f} GB/s; "
          f"CPU per layer: pipeline {cur.c_pipe * 1e3:.2f} ms, split {cur.c_r * 1e3:.3f} + {cur.c_s * 1e3:.3f} / P + "
          f"{cur.c_p * 1e3:.4f} (P - 1) ms; "
          f"jitter {cur.theta * 1e3:.3f} sqrt(2 ln P) ms; multicast kappa {cur.kappa:.2f}; hop {cur.hop * 1e3:.2f} ms; "
          f"one node with all the weights {cur.single() * 1e3:.0f} ms, {1 / cur.single():.2f} tok/s")
    for P, d in cur.split_runs.items():
        b, s = run_data(d)
        ranges = s["plan"]["ranges"]
        t = cur.split(ranges, P)
        print(f"  fit: {s['nodes']} nodes, stages of {P}: model {t * 1e3:.0f} ms, "
              f"measured {b['corrected']['total_ms']:.0f} ms")
    meas = run_data(cur.pipe_run)[0]["corrected"]["total_ms"]
    print(f"  fit: pipeline 8 nodes: model {cur.pipeline(8) * 1e3:.0f} ms, measured {meas:.0f} ms")
    print(f"  a pass between stages: {cur.beta:.2f} x its one-way delay beyond serialisation")
    if topo_list:
        topo_check(cur, read_runs(topo_list))
    topo_layouts(cur, c, m)


def topo_check(cur, runs):
    """topology runs (runs/old/scale/topo_engine.sh) against the star run of their layout: measured and
    modelled difference"""
    print("topologies against the star, same layout:")
    for d in runs:
        s = run_data(d)[1]
        name = d.name
        for topo in ("tree", "leaf-spine", "ring"):
            tag = f"-mcast-{topo}"
            if tag not in name:
                continue
            n, P = s["nodes"], s["split_layers"]
            ls = int(name.split(tag)[1].split("-")[0].split("x")[0])
            star = pick(runs, f"emu{n}-bytes-s{P}-mcast-spread-")
            diff = run_data(d)[0]["corrected"]["total_ms"] - run_data(star)[0]["corrected"]["total_ms"]
            extra = cur.beta * sum(pass_paths(topo, n, P, ls, spines=2)) * 1e3
            print(f"  {n} nodes, {P} per stage, {ls} per access switch, {topo:10}: measured {diff:+5.1f} ms, "
                  f"model {extra:+5.1f} ms")


def topo_layouts(cur, c, m, leaf_size=32):
    """layouts from 8 to 1024 nodes on the four topologies; P = 32 stands for a split the engine does
    not have (its attention splits 16 ways at most: QSA's query heads)"""
    single = cur.single()
    print(f"layouts (one request, 2048 tokens of context held), access switches of {leaf_size} nodes (a 48-port "
          f"switch), fabric links {FABRIC_DELAY * 1e3:g} ms; % of one node with all the weights ({single * 1e3:.0f} "
          "ms); memory per node: stored (weights, cache) + fixed (process, kept graphs)")
    print(f"  {'nodes':>5} {'layout':>8} {'MiB/node':>9}   " + "   ".join(f"{t:>14}" for t in network.TOPOLOGIES))
    for n in (8, 16, 32, 64, 128, 256, 512, 640, 1024):
        for P in (8, 16, 32):
            G = n // P
            if n % P or G > m.L or G < 1:
                continue
            ranges, rows = layoutmod.split_layout(c, n, P)
            stored = max(layoutmod.split_nodes(c, ranges, rows, P, "stored", 2048)) / MIB
            held = max(b - a + 1 for a, b in ranges)
            mib = stored + FIXED_MIB + GRAPH_MIB * held
            cells = []
            for topo in network.TOPOLOGIES:
                ls = n if topo == "star" else min(leaf_size, n)
                if topo != "star" and (n // ls < (3 if topo == "ring" else 2) or ls % P):
                    cells.append(f"{'-':>14}")
                    continue
                t = cur.split(ranges, P, fabric=pass_paths(topo, n, P, ls) if topo != "star" else ())
                cells.append(f"{t * 1e3:5.0f} ms {100 * single / t:4.0f}%")
            note = "  (P = 32: not in the engine)" if P > 16 else ""
            print(f"  {n:5} {f'{G}x{P}':>8} {mib:9.0f}   " + "   ".join(cells) + note)


CURVE_DEVICES = ("pi4", "zero2w", "duo256m", "pi5")     # the three of the study, the Pi 5 for reference
CURVE_NODES = (8, 16, 32, 64, 128, 256, 384, 512, 640, 768, 1024)


def device_layouts(cur, device, leaf_size=32):
    """for each node count, every split layout's (P, ms per token, MiB per node, fits, real): one
    access switch up to leaf_size nodes, a tree of switches of leaf_size above (P = 32 is not in the
    engine: real False)"""
    x = cur.on(device)
    c, m = x.c, x.m
    out = {}
    for n in CURVE_NODES:
        rows = []
        for P in (2, 4, 8, 16, 32):
            if n % P or n // P > m.L:
                continue
            ranges, hrows = layoutmod.split_layout(c, n, P)
            stored = max(layoutmod.split_nodes(c, ranges, hrows, P, "stored", 2048)) / MIB
            mib = stored + FIXED_MIB + GRAPH_MIB * max(b - a + 1 for a, b in ranges)
            fabric = pass_paths("tree", n, P, leaf_size) if n > leaf_size else ()
            t = x.split(ranges, P, fabric=fabric)
            rows.append((P, t * 1e3, mib, mib <= x.memory_mib, P <= 16))
        out[n] = rows
    return x, out


def device_curves(cur, name="device_curves", title=""):
    """the three devices from 8 to 1024 nodes: the fastest layout that fits a node's memory at each
    node count, the fewest nodes that fit, the fastest node count; a figure runs/figures/<name>.svg"""
    res = {}
    for dev in CURVE_DEVICES:
        x, lay = device_layouts(cur, dev)
        single = x.single() * 1e3
        d = DEVICES[dev]
        print(f"{dev}: {d.mem_bw:g} GB/s, CPU {d.cpu[0]:g} / {d.cpu[1]:g} x a host thread, {d.link}, "
              f"{d.memory_mib} MiB per node; one node with all the weights {single:.0f} ms "
              f"({1e3 / single:.3f} tok/s)")
        best = {}
        for n, rows in lay.items():
            fit = [r for r in rows if r[3]]
            b = min(fit, key=lambda r: r[1]) if fit else None
            best[n] = b
            alls = "  ".join(f"P={P}{'' if real else '*'} {t:6.0f} ms {mib:5.0f} MiB{'' if ok else ' (no)'}"
                             for P, t, mib, ok, real in rows)
            print(f"  {n:5} nodes: " + (f"best {n // b[0]}x{b[0]}{'' if b[4] else '*'} {b[1]:6.0f} ms, "
                                        f"{1e3 / b[1]:.3f} tok/s, {100 * single / b[1]:4.0f}% of one node"
                                        if b else "nothing fits") + f"   [{alls}]")
        fits = [n for n, b in best.items() if b]
        top = min((n for n in fits if best[n][4]), key=lambda n: best[n][1], default=None)
        print(f"  fewest nodes that fit: {fits[0] if fits else '-'}; fastest (P <= 16): {top} nodes"
              + (f", {1e3 / best[top][1]:.3f} tok/s" if top else ""))
        res[dev] = (single, best, fits[0] if fits else None, top)
    fig_device_curves(res, name, title)
    return res


def fig_device_curves(res, name, title):
    names = {"pi4": "Raspberry Pi 4 (1 GB)", "zero2w": "Raspberry Pi Zero 2 W", "duo256m": "Milk-V Duo 256M (A53)",
             "pi5": "Raspberry Pi 5 (reference)"}
    colors = {"pi4": fg.S[0], "zero2w": fg.S[1], "duo256m": fg.S[2], "pi5": fg.INK2}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for dev, (single, best, first, top) in res.items():
        ns = [n for n, b in best.items() if b]
        style = dict(color=colors[dev], ls="--" if dev == "pi5" else "-", lw=1.5 if dev == "pi5" else 2)
        for ax, f in ((axes[0], lambda b: 1e3 / b[1]), (axes[1], lambda b, s=single: 100 * s / b[1])):
            real = [n for n in ns if best[n][4]]
            ax.plot(real, [f(best[n]) for n in real], label=names[dev], **style)
            hyp = [n for n in ns if not best[n][4]]
            if hyp:     # P = 32: a split the engine does not have
                last = [real[-1]] if real else []
                ax.plot(last + hyp, [f(best[n]) for n in last + hyp], color=colors[dev], ls=":", lw=1.5)
            ax.plot(real, [f(best[n]) for n in real], ls="none", marker="o", markersize=5, color=colors[dev],
                    markeredgecolor=fg.SURF, markeredgewidth=1.5)
            if top:
                ax.plot([top], [f(best[top])], ls="none", marker="*", markersize=13, color=colors[dev],
                        markeredgecolor=fg.SURF, markeredgewidth=1)
            if first:
                ax.axvline(first, color=colors[dev], lw=0.8, alpha=0.35)
    missing = [names[dev] for dev, (_, best, _, _) in res.items() if not any(best.values())]
    if missing:
        axes[0].text(0.99, 0.98, "no layout up to 1024 nodes fits a node of: " + ", ".join(missing),
                     transform=axes[0].transAxes, ha="right", va="top", fontsize=8.5, color=fg.INK2)
    for ax in axes:
        fg.log2_axis(ax, [n for n in CURVE_NODES if n not in (384, 640, 768)], lambda v: f"{v:g}")
        ax.set_xlabel("nodes")
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel("tok/s (one request)")
    axes[0].set_title("Speed of the fastest layout that fits")
    axes[1].set_ylabel("% of one such device holding all the weights")
    axes[1].set_title("Against one device of the same kind")
    axes[1].axhline(100, color=fg.AXIS, lw=1)
    axes[0].legend(loc="lower left", fontsize=8.5)
    fig.text(0.01, -0.07, "Star: fastest node count. Faint vertical line: the fewest nodes whose shard fits a "
                          "node's memory (none left of it). Dotted: P = 32, a split the engine does not have.",
             ha="left", va="top", fontsize=8, color=fg.INK2)
    fg.footer(fig, "analysis/speed_model.py --devices: the math model fitted on pi5 runs, scaled by "
                   "emulator/devices.py; access switches of 32 nodes, 2048 tokens of context; 2026-12-08 (provisional)")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, y=1.04)
    out = ROOT / "runs" / "figures" / f"{name}.svg"     # exploring, not docs/: not tracked
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15, metadata={"Date": None})
    plt.close(fig)
    print(f"wrote {out}")


STORAGE_MBS = (20, 100, 500)    # a node's storage read rate, MB/s: the compute node's (20) and two faster
STORAGE_NODES = (1, 16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 208, 224, 240, 256)
OVERHEAD_MIB = 28               # a node's memory but its weights and cache, loaded (docs/results/fewest-nodes.md)
STORAGE_MEASURED = [(1, 12.82), (224, 3.68)]    # s a token, all in memory (docs/results/fewest-nodes.md)


def storage_node(c, m, a, b, P, rows, memory_mib, ctx=2048):
    """one node of split layers a..b over P nodes (with the head's rows `rows`, or None) whose weights beyond
    its memory are read from its storage each token: (bytes stored, bytes read from storage a token of what a
    token reads whole, of its routed experts on average, of its routed experts as the busiest node of the
    stage). In memory first what a token reads whole (all but the routed experts, the head's rows), then
    the routed experts, the same share of each layer's (routing taken as uniform: no expert is hotter); a
    token's experts not in memory are read once its router has chosen them; while anything is read from
    storage, room for one layer of it is kept in memory. The tables (token embeddings, PLE) are read by
    rows from the model's files already (model/tables.h) and count for nothing here."""
    per = layoutmod.split_layer(c, P, "read")
    layers = range(a, b + 1)
    whole_l = [per[il] - NU / P * m.exp[il] for il in layers]
    whole = sum(whole_l) + (layoutmod.shard_bytes(c, *rows) if rows else 0)
    exp_stored = sum(E / P * m.exp[il] for il in layers)
    exp_avg = sum(NU / P * m.exp[il] for il in layers)
    exp_max = sum(max_experts(P) * m.exp[il] for il in layers)
    budget = (memory_mib - OVERHEAD_MIB) * MIB - ctx * sum(c["cache"][a:b + 1])
    if whole > budget:
        budget -= max(whole_l)
    if whole + exp_stored > budget:
        budget -= max(max_experts(P) * m.exp[il] for il in layers)
    res_whole = min(whole, max(budget, 0))
    f = min(exp_stored, max(budget - res_whole, 0)) / exp_stored
    return whole + exp_stored, whole - res_whole, (1 - f) * exp_avg, (1 - f) * exp_max


def storage_layouts(cur, device="duo256m", nodes=STORAGE_NODES):
    """for each node count, every layout (split layers in stages of P; one node alone), with what each
    stage's slowest node reads from storage a token: [(n, G, P, MiB stored by the node storing most, ms with
    everything in memory (this model), reads {rate: (on demand, all hidden)})]. On demand: a stage waits for
    its slowest node's reads. All hidden: what a token reads whole is read meanwhile (behind the other stages'
    turns and its own compute), only the routed experts are waited for; a bound (reading ahead takes memory
    this does not count)."""
    x = cur.on(device)
    c, m = x.c, x.m
    out = []
    for n in nodes:
        for P in ((1,) if n == 1 else (2, 4, 8, 16)):
            if n % P or n // P > m.L:
                continue
            if P == 1:
                ranges, hrows = [(0, m.L - 1)], [(0, c["vocab"])]
                t0 = x.single()
            else:
                ranges, hrows = layoutmod.split_layout(c, n, P)
                t0 = x.split(ranges, P)
            stages = []
            for g, (a, b) in enumerate(ranges):
                last = g == len(ranges) - 1
                stages.append([storage_node(c, m, a, b, P, hrows[r] if last else None, x.memory_mib)
                               for r in range(P)])
            stored = max(s[0] for st in stages for s in st)
            reads = {}
            for mbs in STORAGE_MBS:
                rate = mbs * 1e6
                demand = t0 + sum(max(s[1] + s[3] for s in st) for st in stages) / rate
                hidden = max(t0 + sum(max(s[3] for s in st) for st in stages) / rate,
                             max(s[1] + s[2] for st in stages for s in st) / rate)
                reads[mbs] = (demand, hidden, max(s[1] + s[3] for st in stages for s in st))
            out.append((n, len(ranges), P, stored / MIB, t0, reads))
    return x, out


def storage_curve(cur, name="storage_curve"):
    """weights read from storage: the fastest layout at each node count with each storage rate; a figure
    runs/figures/<name>.svg"""
    x, rows = storage_layouts(cur)
    print(f"duo256m, {x.memory_mib} MiB a node ({OVERHEAD_MIB} MiB of it not weights), the weights beyond it "
          f"read from storage each token; one node with all the weights in memory {x.single():.2f} s (this model)")
    best = {}
    for mbs in STORAGE_MBS:
        print(f"storage {mbs} MB/s: nodes, layout, MiB stored a node (most), s a token with all in memory "
              f"(this model), MiB read from storage a token (a stage's slowest node), s a token on demand, "
              f"with what a token reads whole hidden")
        for n in sorted({r[0] for r in rows}):
            cand = [r for r in rows if r[0] == n]
            b = min(cand, key=lambda r: r[5][mbs][0])
            best[mbs, n] = b
            d, h, mib = b[5][mbs]
            others = "  ".join(f"{r[1]}x{r[2]} {r[5][mbs][0]:.2f}" for r in cand if r is not b)
            print(f"  {n:4} {b[1]:3}x{b[2]:<3} {b[3]:7.0f} MiB  {b[4]:6.2f} s  {mib / MIB:7.1f} MiB  "
                  f"{d:7.2f} s  {h:7.2f} s   [{others}]")
    fig_storage(best, sorted({r[0] for r in rows}), name)
    return best


def fig_storage(best, ns, name):
    colors = {20: fg.S[0], 100: fg.S[1], 500: fg.S[2]}
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for mbs in STORAGE_MBS:
        ax.plot(ns, [best[mbs, n][5][mbs][0] for n in ns], color=colors[mbs], lw=2, marker="o", markersize=4,
                label=f"storage {mbs} MB/s, on demand")
        ax.plot(ns, [best[mbs, n][5][mbs][1] for n in ns], color=colors[mbs], lw=1.2, ls=":",
                label=f"storage {mbs} MB/s, whole reads hidden")
    ax.plot(*zip(*STORAGE_MEASURED, strict=True), ls="none", marker="x", markersize=8, mew=2, color=fg.INK,
            label="measured, all in memory (one node: 20 GiB)")
    ax.axvline(224, color=fg.AXIS, lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks([1, 32, 64, 96, 128, 160, 192, 224, 256])
    ax.set_xlabel("nodes")
    ax.set_ylabel("s per token (one request)")
    ax.set_title("Weights beyond a node's memory read from its storage each token")
    ax.legend(fontsize=8, loc="upper right")
    fig.text(0.01, -0.04, "Vertical line: the fewest nodes that load in 200 MiB today (224). 192 as 24 x 8 holds "
                          "its weights once loaded, but its loading needs more than 200 MiB.",
             ha="left", va="top", fontsize=8, color=fg.INK2)
    fg.footer(fig, "analysis/speed_model.py --storage: duo256m nodes (200 MiB), the model fitted on pi5 runs; "
                   "routing uniform; 2048 tokens of context")
    out = ROOT / "runs" / "figures" / f"{name}.svg"     # exploring, not docs/: not tracked
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15, metadata={"Date": None})
    plt.close(fig)
    print(f"wrote {out}")


def solve3(rows, ys):
    """least squares for three unknowns (exact with three rows)"""
    A = [[sum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
    v = [sum(r[i] * y for r, y in zip(rows, ys, strict=False)) for i in range(3)]

    def det(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    d = det(A)
    out = []
    for k in range(3):
        Mk = [[v[i] if j == k else A[i][j] for j in range(3)] for i in range(3)]
        out.append(det(Mk) / d)
    return out


# ---------------------------------------------------------------- figures

FORMULAS = [
    ("one request, layer pipeline over N nodes",
     r"$T_1 = \dfrac{W_L}{b_L} + \dfrac{W_H}{b_H} + L\,c_1 + N\,(\tau_{hop} + \epsilon) \qquad "
     r"X_1 = \dfrac{1}{T_1} \leq \dfrac{1}{T_c}$"),
    ("one request, every layer split over P nodes, G stages (as built, nodes with a Pi 5's CPU)",
     r"$T_P = \sum_l \dfrac{r_l + k_l/2 + (d_l - r_l - k_l)/P + n e/P}{b_S} + \dfrac{W_H}{P\,b_H} + L\,(c_r + c_s/P)"
     r" + L\,s\,(2\delta + (P{-}1)\,m/R + (m_P - n/P)\,e/b_S + j_P) + G\,\tau_{hop}$"),
    ("one request, routed experts on P nodes",
     r"$T_{EP} = T_c - \dfrac{L n e}{b_L} + \dfrac{L \lceil n/P \rceil e}{b_L} + "
     r"L\,(4\delta + (k_P + n)\,m/R) \qquad k_P = P\,(1 - (1 - 1/P)^n)$"),
    ("S requests in flight",
     r"$X(S) = \min\,(S/T_1,\ 1/\max_i\, t_i) \qquad t_i = \dfrac{w_i}{b_i}"
     r" \qquad X \leq \dfrac{N}{T_c}$"),
    ("k sequences batched per step",
     r"$X \leq \dfrac{k}{\max_i\, t_i(k)} \qquad t_i(k) = \sum_{l \in i} \dfrac{d_l + e\,U(k)}{b_L} "
     r"\qquad U(k) = E\,(1 - (1 - n/E)^k)$"),
]


def fig_formulas():
    n = len(FORMULAS)
    fig = plt.figure(figsize=(9.4, 1.25 * n))
    for i, (label, f) in enumerate(FORMULAS):
        y = 1 - i / n
        fig.text(0.0, y, label, fontsize=9, color=fg.INK2, va="top")
        fig.text(0.0, y - 0.3 / n, f, fontsize=14, color=fg.INK, va="top")
    fg.save(fig, "model_formulas")


def fig_fit(m, p):
    runs = fg.engine_runs()
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    xs = [1, 2, 4, 8, 16]
    for c, n in zip(fg.S, (8, 15), strict=False):
        t1 = m.single(n)
        tmax = m.seg(m.tl, n, m.th)
        grid = [2 ** (i / 8) for i in range(0, 33)]
        ax.plot(grid, [min(s / t1, 1 / tmax) for s in grid], color=c, lw=1.5, alpha=0.6)
        best = {}
        for nn, conc, tps, _ in runs:
            if nn == n:
                best[conc] = tps
        pts = sorted(best.items())
        ax.plot(*zip(*pts, strict=False), color=c, ls="none", label=f"{n} nodes", **fg.MARK)
    fg.log2_axis(ax, xs)
    ax.set_ylim(0, 19)
    ax.set_xlabel("requests in flight")
    ax.set_ylabel("tok/s (emulated)")
    ax.set_title("Model (lines) and measured (dots)")
    ax.legend(loc="lower right", fontsize=9)
    fg.footer(fig, f"fit: runs/engine/{p['run']} · commit {p['git']}")
    fg.save(fig, "model_fit")


DEVICE_NAMES = {"pi5": "Raspberry Pi 5", "pi4": "Raspberry Pi 4"}
DEVICE_COLORS = {"pi5": fg.S[1], "pi4": fg.S[2]}


def fig_single(m, p, cals):
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ends = []
    for cal in cals:
        c, col = cal.c, DEVICE_COLORS[cal.device]
        one = [(x, layoutmod.split_layout(c, x, x)[0]) for x in SPLIT_P]	# one stage of P nodes
        ys = [1 / cal.split(r, x) for x, r in one]
        ax.plot([x for x, _ in one], ys, color=col, marker="o", ms=3)
        ends.append((16, ys[-1], f"{DEVICE_NAMES[cal.device]}: split layers"))
        ax.axhline(1 / cal.single(), color=col, lw=1, ls=":")
        ends.append((16, 1 / cal.single(), f"{DEVICE_NAMES[cal.device]}: one node with all the weights"))
        b, _ = run_data(cal.split_runs[8])
        ax.plot([8], [b["corrected"]["tok_s"]], color=fg.INK, ls="none",
                label="measured, at the bandwidth cap" if cal is cals[0] else None, **fg.MARK)
    ax.legend(loc="upper left", fontsize=9)
    fg.log2_axis(ax, [1, 2, 4, 8, 16])
    ax.set_xlim(1, 16)
    ax.set_ylim(0, None)
    ax.set_xlabel("nodes per layer P (one stage)")
    ax.set_ylabel("tok/s (emulated)")
    ax.set_title("One request, every layer split over P nodes")
    fg.end_labels(ax, ends)
    fg.footer(fig, "nodes with the CPU and memory bandwidth of a Raspberry Pi 5 or 4; model fitted per device on its "
                   "8-node pipeline and split runs with P = 2, 4, 8; 1 Gbit 0.2 ms")
    fg.save(fig, "model_single")


def fig_throughput(m, p):
    runs = fg.engine_runs()
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    N = [2, 3, 4, 6, 8, 12, 16, 24, 32, 41, 48, 64, 96, 128]
    pipe = [m.thr_pipeline(n) for n in N]
    head = [max(a, m.thr_head_split(n)) for a, n in zip(pipe, N, strict=False)]       # each line: the best layout
    ep = [max(a, m.thr_ep(n)) for a, n in zip(head, N, strict=False)]                 # with that capability added
    b16 = [max(a, m.thr_head_split(n, 16)) for a, n in zip(head, N, strict=False)]
    lines = [
        (pipe, fg.S[0], "layer pipeline"),
        (head, fg.S[1], "+ head split"),
        (ep, fg.S[2], "+ experts on own nodes"),
        (b16, fg.S[3], "head split, batch 16"),
        ([max(a, m.thr_ep(n, 16)) for a, n in zip(b16, N, strict=False)], fg.S[3], "+ experts on own nodes, batch 16"),
    ]
    ends = []
    for ys, c, label in lines:
        ax.plot(N, ys, color=c, ls="--" if label.startswith("+ experts on own nodes, batch") else "-")
        ends.append((N[-1], ys[-1], label))
    best = {}
    for nn, _conc, tps, _ in runs:
        best[nn] = max(best.get(nn, 0), tps)
    ax.plot(list(best), list(best.values()), color=fg.INK, ls="none", label="measured", **fg.MARK)
    best = {}
    for nn, _conc, tps, _ in fg.engine_runs(head_split=True):
        best[nn] = max(best.get(nn, 0), tps)
    ax.plot(list(best), list(best.values()), color=fg.INK, ls="none", label="measured, head split",
            **dict(fg.MARK, marker="D", markersize=6.5))
    fg.log2_axis(ax, [2, 4, 8, 16, 32, 64, 128])
    ax.set_yscale("log")
    ax.set_xlim(2, 128)
    ax.set_xlabel("nodes N")
    ax.set_ylabel("tok/s (emulated)")
    ax.set_title("Many requests: bound")
    ax.legend(loc="upper left", fontsize=9)
    fg.end_labels(ax, ends)
    fg.footer(fig, f"model fitted on runs/engine/{p['run']}; memory bound, no compute limit")
    fg.save(fig, "model_throughput")


# what a message costs beyond the links (delay, serialization): Linux's defaults, one more round
# trip for TCP's small congestion window (1.44 ms per hop measured, 1.46 so modelled); tuned, the
# initial window at 64 segments (0.92 ms per hop measured); nothing, the links alone
EXTRA = {"default": lambda delta: 4 * delta, "tuned": lambda delta: 0.26e-3, "floor": lambda delta: 0.0}


def unit_time(m, n, delta=DELTA, rate=RATE, max_p=None, extra="default"):
    """One request on n nodes, each storing 1/n of the weights: every layer split over P of them
    (P = 1: not split) and n / P stages of layers in a pipeline. (best P, time per token)"""
    x = EXTRA[extra](delta)
    hop = 2 * delta + 32768 / rate + x + m.p["eps"]
    best = None
    for P in range(1, (max_p or n) + 1):
        allreduce = 0 if P == 1 else m.L * ALLREDUCES * (4 * delta + 2 * P * M_VEC / rate + x + m.p["eps"])
        t = m.tc / P + allreduce + (n / P) * hop
        if best is None or t < best[1]:
            best = (P, t)
    return best


def frontier(layouts):
    """for each node size, the fastest layout whose largest node is no larger: [(weights, time, nodes, P)]
    from the largest node to the smallest"""
    best, out = None, []
    for lay in sorted(layouts):
        if best is None or lay[1] < best[1]:
            best = lay
        out.append((lay[0], best[1], best[2], best[3]))
    return out[::-1]


def split_layouts(cal, **kw):
    """every layout of G stages of P nodes (G <= the layers): (weights on the largest node, time, nodes, P)"""
    out = []
    for P in SPLIT_P:
        for G in range(1, cal.m.L + 1):
            ranges, rows = layoutmod.split_layout(cal.c, G * P, P)
            out.append((max(layoutmod.split_nodes(cal.c, ranges, rows, P, "stored")), cal.split(ranges, P, **kw), G * P,
                        P))
    return out


def fig_unit(m, p, cals):
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ends, pts = [], []
    for cal in cals:
        c, col, name = cal.c, DEVICE_COLORS[cal.device], DEVICE_NAMES[cal.device]
        lays = []
        for n in range(1, m.L + 2):
            ranges, rows = layoutmod.layout(c, n)
            lays.append((max(layoutmod.node_stored(c, ranges, rows)), cal.pipeline(n), n, 1))
        pipe = frontier(lays)
        ax.step([w / 2**30 for w, _, _, _ in pipe], [100 * cal.single() / t for _, t, _, _ in pipe], color=col,
                where="post", ls=":")
        ends.append((pipe[-1][0] / 2**30, 100 * cal.single() / pipe[-1][1], f"{name}: layer pipeline"))
        mid = frontier(split_layouts(cal))
        ax.step([w / 2**30 for w, _, _, _ in mid], [100 * cal.single() / t for _, t, _, _ in mid], color=col,
                where="post")
        ends.append((mid[-1][0] / 2**30, 100 * cal.single() / mid[-1][1], f"{name}: split layers"))
        runs = [(cal.pipe_run, None), (newest(f"emu15-bytes-h2-{cal.device}-2*"), None)] + \
            [(cal.split_runs[2], 2), (cal.split_runs[4], 4), (cal.split_runs[8], 8),
             (newest(f"emu16-bytes-s8-spread-{cal.device}-2*"), 8),
             (newest(f"emu24-bytes-s8-spread-{cal.device}-2*"), 8)]
        for d, P in runs:
            b, sm = run_data(d)
            rng, rows = sm["plan"]["ranges"], sm["plan"]["head_rows"]
            w = max(layoutmod.split_nodes(c, rng, rows, P, "stored") if P else layoutmod.node_stored(c, rng, rows))
            pts.append((w / 2**30, 100 * cal.single() / (b["corrected"]["total_ms"] / 1e3), col))
    for x, y, col in pts:
        ax.plot([x], [y], color=col, ls="none", **fg.MARK)
    ax.plot([], [], color=fg.INK2, ls="none", label="measured, at the bandwidth cap", **fg.MARK)
    ax.axhline(100, color=fg.INK2, lw=1)
    ax.set_xscale("log", base=2)
    ax.invert_xaxis()
    ticks = [16, 4, 1, 1 / 4, 1 / 16]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} GiB" if v >= 1 else f"{v * 1024:g} MiB"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, None)
    ax.set_xlabel("weights on the largest node")
    ax.set_ylabel("% of one node of the same device with all the weights")
    ax.set_title("One request, the model spread over smaller nodes")
    ax.legend(loc="lower left", fontsize=9)
    fg.end_labels(ax, ends)
    fg.footer(fig, "nodes with the CPU and memory bandwidth of a Raspberry Pi 5 or 4; model fitted per device on its "
                   "8-node pipeline and split runs with P = 2, 4, 8; 1 Gbit 0.2 ms;\n"
                   "for each node size the fastest layout whose largest node is no larger (split layers: stages of "
                   "2-16 nodes); points: the layouts run")
    fg.save(fig, "model_unit")
    for cal in cals:
        mid = frontier(split_layouts(cal))
        fast = frontier(split_layouts(cal, delta=FAST[0], rate=FAST[1]))
        print(f"{cal.device}: split layers, nodes no larger than: % of one node; layout; 10 Gbit 0.05 ms")
        for limit in (3.1, 2, 1, 0.5, 0.25, 0.125, 0.09):
            h = next(x for x in mid if x[0] <= limit * 2**30)
            f_ = next(x for x in fast if x[0] <= limit * 2**30)
            print(f"  {limit:5g} GiB: {100 * cal.single() / h[1]:4.0f}%, {h[2]} nodes in stages of {h[3]}; "
                  f"{100 * cal.single() / f_[1]:.0f}%")
        print(f"  smallest node {mid[-1][0] / 2**20:.0f} MiB: {100 * cal.single() / mid[-1][1]:.0f}%; "
              "pipeline 8, 15, 41 nodes: "
              + ", ".join(f"{100 * cal.single() / cal.pipeline(n):.0f}%" for n in (8, 15, 41)))


# one request each, mid-decode context (prompt + 16 of 32 tokens) and measured ms per token
# (analyze.py's per_request_total_ms of emu15-bytes-h2-long-20261207-171251; 64K:
# emu15-bytes-h2-ctx65536-20261207-174921)
LONG_BASE = "emu15-bytes-h2-20261207-145903"
LONG_MEASURED = [(1879 + 16, 398.1), (7352 + 16, 401.9), (13149 + 16, 412.4), (65536 + 16, 440.2)]


def main():
    dense, exp, head = layer_bytes()
    p = fit(dense, exp, head)
    m = Model(dense, exp, head, p)
    print(f"bytes per token: dense {sum(dense) / MIB:.0f} MiB, routed experts {NU * sum(exp) / MIB:.0f}, "
          f"head {head / MIB:.0f}; one expert {exp[0] / MIB:.4f} MiB")
    print(f"fit ({p['run']}): b_L {p['bl'] / 1e9:.2f} GB/s, b_H {p['bh'] / 1e9:.2f} GB/s, hop {p['hop'] * 1e3:.3f} ms, "
          f"eps {p['eps'] * 1e3:.3f} ms; T_c {m.tc * 1e3:.1f} ms, 1/T_c {1 / m.tc:.2f} tok/s")
    for n, meas in ((8, 377.2), (15, 387.7)):
        print(f"  one request, {n} nodes: model {m.single(n) * 1e3:.1f} ms, measured {meas} ms")
    for name, f, args in (("experts only", m.experts_only, ()), ("experts only fast", m.experts_only, FAST)):
        best = max(range(1, 257), key=lambda P: 1 / f(P, *args))
        print(f"  {name}: best P {best}, {1 / f(best, *args):.2f} tok/s; P=8 {1 / f(8, *args):.2f}")
    for n in (8, 15, 30, 41, 60, 128):
        print(f"  N={n}: pipeline {m.thr_pipeline(n):.1f}, head split {m.thr_head_split(n):.1f}, "
              f"EP {m.thr_ep(n):.1f}, batch 16 {m.thr_head_split(n, 16):.1f}, batch 16 + EP {m.thr_ep(n, 16):.1f}")
    qsa, cache = qsa_layers()
    kv = cache[qsa[0]] - IDX_DIM * 2 * (1 + 1 / KPOOL)        # K and V per position (f16, both KV heads)
    base = json.loads((ROOT / "runs" / "engine" / LONG_BASE / "breakdown.json").read_text())["ms"]["total"]
    print(f"long context, 15 nodes (2 head nodes), {len(qsa)} QSA layers one after another; short-context run "
          f"{base} ms per token:")
    for ctx, meas in LONG_MEASURED:
        extra = len(qsa) * m.qsa_bytes(ctx, kv) / p["bl"]
        print(f"  context {ctx}: {m.qsa_bytes(ctx, kv) / MIB:.1f} MiB more per QSA layer, "
              f"model {base + extra * 1e3:.1f} ms "
              f"({1e3 / (base + extra * 1e3):.2f} tok/s), measured {meas}")
    c = layoutmod.costs(MODEL)
    print("split layers as built (single request; x: what a message costs beyond the links, 4 delta / 0):")
    for n, P in ((8, 8), (8, 4), (12, 4), (14, 2), (16, 8), (24, 8), (16, 16)):
        ranges, _ = layoutmod.split_layout(c, n, P)
        a, b = m.split_measured(c, ranges, P), m.split_measured(c, ranges, P, x=0.0)
        print(f"  {n} nodes, stages of {P}: {a * 1e3:.0f} ms ({1 / a:.2f} tok/s, {100 / a * m.tc:.0f}% of one node), "
              f"links alone {b * 1e3:.0f} ms ({100 / b * m.tc:.0f}%); busiest node {max_experts(P):.2f} experts")
    cals = []
    for device in ("pi5", "pi4"):
        try:
            cal = Calib(m, c, device)
        except SystemExit as e:
            print(f"{device}: {e}")
            continue
        cals.append(cal)
        print(f"calibrated ({device}, {cal.pipe_run.name}, cap {cal.cap:g} GB/s): b {cal.b / 1e9:.2f}, "
              f"b_H {cal.bh / 1e9:.2f} GB/s; "
              f"CPU per layer: pipeline {cal.c_pipe * 1e3:.2f} ms, split {cal.c_r * 1e3:.3f} + {cal.c_s * 1e3:.3f} / P "
              f"+ {cal.c_p * 1e3:.4f} (P - 1) ms; jitter {cal.theta * 1e3:.3f} sqrt(2 ln P) ms; "
              f"hop {cal.hop * 1e3:.2f} ms, eps {cal.eps * 1e3:.2f} ms; one node with all the weights "
              f"{cal.single() * 1e3:.0f} ms, {1 / cal.single():.2f} tok/s")
        for P, d in cal.split_runs.items():	# the memory-bound part: one bandwidth for every layout?
            b, s_ = run_data(d)
            nn = s_["nodes"]
            meas = sum(sum(b["per_node_mem_ms"][i] * s_["mbm"]["gb_s"][i] / cal.cap for i in range(g, g + P)) / P
                       for g in range(0, nn, P))
            pred = sum(cal.mem_bytes(il, P) for il in range(cal.m.L)) / cal.b * 1e3 + \
                max(layoutmod.shard_bytes(c, lo, hi) for lo, hi in layoutmod.head_rows(c["vocab"], P)) / cal.bh * 1e3
            print(f"  memory-bound per token, split over {P}: model {pred:.0f} ms, measured {meas:.0f} ms (at the cap)")
        for n, pat in ((8, f"emu8-bytes-h1-{device}-2*"), (15, f"emu15-bytes-h2-{device}-2*")):
            meas = run_data(newest(pat))[0]["corrected"]["total_ms"]
            print(f"  pipeline {n} nodes: model {cal.pipeline(n) * 1e3:.0f} ms "
                  f"({100 * cal.single() / cal.pipeline(n):.0f}%), "
                  f"measured {meas:.0f} ({100 * cal.single() / (meas / 1e3):.0f}%)")
        for n, P in ((14, 2), (12, 4), (8, 8), (16, 8), (24, 8), (16, 16)):
            ranges, _ = layoutmod.split_layout(c, n, P)
            try:
                meas = run_data(newest(f"emu{n}-bytes-s{P}-spread-{device}-2*"))[0]["corrected"]["total_ms"]
            except SystemExit:
                print(f"  {n} nodes, stages of {P}: model {cal.split(ranges, P) * 1e3:.0f} ms, not measured")
                continue
            t = cal.split(ranges, P)
            print(f"  {n} nodes, stages of {P}: model {t * 1e3:.0f} ms ({100 * cal.single() / t:.0f}% of one node), "
                  f"measured {meas:.0f} ms ({100 * cal.single() / (meas / 1e3):.0f}%)")
    fig_formulas()
    fig_fit(m, p)
    fig_single(m, p, cals)
    fig_throughput(m, p)
    fig_unit(m, p, cals)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="the performance model; --scale: the current engine's")
    ap.add_argument("--scale", action="store_true", help="the current engine's fit and layouts to 1024 nodes")
    ap.add_argument("--fit", metavar="LIST", help="--scale: the runs to fit on (runs/old/scale/fit-*.txt)")
    ap.add_argument("--topo", metavar="LIST", help="--scale: topology runs to check (runs/old/scale/topo-*.txt)")
    ap.add_argument("--devices", action="store_true", help="the three devices' curves from 8 to 1024 nodes")
    ap.add_argument("--model", metavar="GGUF", help="--devices: another model of the same architecture (its first "
                    "shard; the headers are enough)")
    ap.add_argument("--storage", action="store_true", help="duo256m nodes reading the weights beyond their memory "
                    "from storage each token, by node count and storage rate")
    a = ap.parse_args()
    if (a.scale or a.devices or a.storage) and not a.fit:
        ap.error("--scale, --devices and --storage need --fit LIST")
    if a.storage:
        dense, exp, head = layer_bytes()
        m = Model(dense, exp, head, fit(dense, exp, head))
        storage_curve(Current(m, layoutmod.costs(MODEL), read_runs(a.fit)))
    elif a.devices:
        dense, exp, head = layer_bytes()
        m = Model(dense, exp, head, fit(dense, exp, head))
        c = layoutmod.costs(MODEL)
        cur = Current(m, c, read_runs(a.fit))
        if a.model:
            cur = cur.for_model(a.model)
            device_curves(cur, "device_curves-" + Path(a.model).name.split("-000")[0],
                          f"{Path(a.model).name.split('-000')[0]} (as fitted on Qwen4-35B-A3B runs)")
        else:
            device_curves(cur)
    elif a.scale:
        scale_main(a.fit, a.topo)
    else:
        main()
