"""The first phase's layouts: the model over the nodes of a pipeline or of stages (the plan
file the runtime's nodes read is experiments.run's).

Each layer costs the bytes it reads per token (`model-info --costs`: its weights, with 8 of the
256 stacked experts); the output head (523 MiB, about 8 layers) goes either with the last node
with layers (H = 0) or, split by rows (token ids), to H nodes of its own. A node reads the
head's rows HEAD_SPEED times as fast as layers, so its bytes count that much less.
"bytes" lays out so that the slowest node is as fast as possible: with several requests in
flight it sets the throughput. "layers" splits by layer count with the head on the last node,
for comparison.

Split layers (split_layout(), docs/compute.md): G stages of P nodes, each stage a
range of layers split over its nodes; a node reads the parts every node holds whole, its KV
head's K and V projections and 1/P of the rest; the last stage's nodes hold the head's rows.

The runtime's layouts (budgets()): the layers divided among the stages as the runtime divides them, and
a node's memory item by item, as `model-info --layouts` gives them (runtime/node/budget.h): the analysis
takes them from there, not from a model of its own.
"""
import functools
import subprocess
from itertools import pairwise

from experiments import BUILD

HEAD_SPEED = 1.19       # 10.38 / 8.74 GB/s, fitted in docs/results/performance-model.md
ROW_ALIGN = 64          # head shards start at multiples of this many rows
KV_HEADS = 2            # QSA's KV heads: with split layers a node holds one (its K, V projections)


def costs(model):
    """{"read": [bytes read per token by layer], "stored": [bytes stored by layer], "cache": [cache bytes per
    token of context by layer], "rep_read", "rep_stored": [bytes every node of a split layer reads, stores
    whole], "kv": [bytes of the K and V projections], "head": head bytes, "vocab": rows of output.weight,
    "rows_bytes": bytes of output.weight, "arch": {"experts", "used", "n_embd", "hc", "ssm_vheads",
    "ssm_state"}}"""
    out = subprocess.run([str(BUILD / "model-info"), "--costs", str(model)], capture_output=True, text=True,
                         check=True).stdout
    c = {"read": [], "stored": [], "cache": [], "rep_read": [], "rep_stored": [], "kv": []}
    for line in out.splitlines():
        f = line.split()
        if f[0] == "layer":
            for k, x in zip(("read", "stored", "cache", "rep_read", "rep_stored", "kv"), f[2:8], strict=True):
                c[k].append(float(x))
        elif f[0] == "head":
            c.update(head=float(f[1]), vocab=int(f[3]), rows_bytes=float(f[4]))
        elif f[0] == "arch":
            c["arch"] = dict(zip(("experts", "used", "n_embd", "hc", "ssm_vheads", "ssm_state"),
                                 map(int, f[1:7]), strict=True))
    return c


def split(read, head, n, mode="bytes"):
    """n contiguous layer ranges [(first, last)], head (a cost) on the last"""
    L = len(read)
    if not 1 <= n <= L:
        raise ValueError(f"{n} nodes for {L} layers")
    if mode == "layers":
        bounds = [round(i * L / n) for i in range(n + 1)]
        return [(bounds[i], bounds[i + 1] - 1) for i in range(n)]
    pre = [0.0]
    for c in read:
        pre.append(pre[-1] + c)

    def seg(i, j):                      # layers i..j-1, with the head if j is the end
        return pre[j] - pre[i] + (head if j == L else 0)

    INF = float("inf")
    best = [[INF] * (L + 1) for _ in range(n + 1)]
    cut = [[0] * (L + 1) for _ in range(n + 1)]
    best[0][0] = 0
    for k in range(1, n + 1):
        for j in range(k, L + 1):
            for i in range(k - 1, j):
                v = max(best[k - 1][i], seg(i, j))
                if v < best[k][j]:
                    best[k][j], cut[k][j] = v, i
    ranges, j = [], L
    for k in range(n, 0, -1):
        i = cut[k][j]
        ranges.append((i, j - 1))
        j = i
    return ranges[::-1]


def head_rows(vocab, h):
    """h row ranges [(lo, hi)] of the head, about equal, starting at multiples of ROW_ALIGN"""
    b = [0] + [round(i * vocab / h / ROW_ALIGN) * ROW_ALIGN for i in range(1, h)] + [vocab]
    return list(pairwise(b))


def shard_bytes(c, lo, hi):
    """a head node reads the output mixer whole and its rows of output.weight"""
    return c["head"] - c["rows_bytes"] + c["rows_bytes"] * (hi - lo) / c["vocab"]


def layout(c, n, mode="bytes", heads=None):
    """(layer ranges, head rows): n - H nodes with layers, then H nodes with rows of the head; no
    rows (H = 0) means the last node with layers holds the whole head. heads=None: the H that makes
    the slowest node fastest (the fewest head nodes on a tie)."""
    read, L = c["read"], len(c["read"])
    if mode == "layers":
        return split(read, 0, n, "layers"), []
    best = None
    for h in (range(0, n) if heads is None else [heads]):
        if not 1 <= n - h <= L:
            continue
        if h == 0:
            r, rows = split(read, c["head"] / HEAD_SPEED, n), []
            worst = max(node_costs(read, c["head"] / HEAD_SPEED, r))
        else:
            r, rows = split(read, 0, n - h), head_rows(c["vocab"], h)
            worst = max(max(node_costs(read, 0, r)), max(shard_bytes(c, lo, hi) for lo, hi in rows) / HEAD_SPEED)
        if best is None or worst < best[0] * (1 - 1e-9):
            best = (worst, r, rows)
    if best is None:
        raise ValueError(f"no layout of {n} nodes" + (f" with {heads} head nodes" if heads is not None else ""))
    return best[1], best[2]


def node_costs(read, head, ranges):
    L = len(read)
    return [sum(read[a:b + 1]) + (head if b == L - 1 else 0) for a, b in ranges]


def node_stored(c, ranges, rows, n_ctx=0):
    """bytes of weights each node stores, in node order, and the cache of n_ctx tokens of context"""
    return ([s + n_ctx * k for s, k in zip(node_costs(c["stored"], 0 if rows else c["head"], ranges),
                                         node_costs(c["cache"], 0, ranges), strict=True)] +
            [shard_bytes(c, lo, hi) for lo, hi in rows])


def split_layer(c, P, key="read"):
    """per layer, the bytes one of P nodes of a split layer reads per token (key "read") or stores ("stored")"""
    rep, kv_part = c["rep_" + key], (1 if P == 1 else 1 / KV_HEADS)
    return [r + k * kv_part + (t - r - k) / P for t, r, k in zip(c[key], rep, c["kv"], strict=True)]


def split_layout(c, n, P):
    """split layers: (layer ranges of the n / P stages, the head rows of the last stage's P nodes)"""
    if n % P:
        raise ValueError(f"{n} nodes are not stages of {P}")
    rows = head_rows(c["vocab"], P)
    head = max(shard_bytes(c, lo, hi) for lo, hi in rows) / HEAD_SPEED
    return split(split_layer(c, P), head, n // P), rows


def split_nodes(c, ranges, rows, P, key="read", n_ctx=0):
    """split layers: per node (stage by stage, rank by rank) the bytes it reads per token, or stores
    with the cache of n_ctx tokens (each node keeps the cache of one KV head of a QSA layer, and all of
    its indexer keys: taken whole here)"""
    per = split_layer(c, P, key)
    out = []
    for g, (a, b) in enumerate(ranges):
        for r in range(P):
            x = sum(per[a:b + 1]) + (n_ctx * sum(c["cache"][a:b + 1]) if key == "stored" else 0)
            out.append(x + (shard_bytes(c, *rows[r]) if g == len(ranges) - 1 else 0))
    return out


BUDGET_KEYS = ("held", "experts", "state", "kept", "flight", "graphs", "network", "checkpoints", "scratch",
               "fixed", "pages", "load_buffers", "fixed_loading", "load_pages", "running", "loading", "peak", "read",
               "tables", "chunks", "chunks_kept")


@functools.cache
def budgets(model, nodes=256, n_ctx=2048, memory_mib=0):
    """{(G, P): [a stage's {"first", "last", and BUDGET_KEYS in bytes}]}: every layout of G stages of P nodes,
    at most `nodes`, with the layers divided among the stages as the runtime divides them and a node's memory
    as the runtime budgets it (`model-info --layouts`; runtime/node/budget.h, model/cost/budget.h). A stage's are its
    heaviest node's: its weights (the routed experts of them), state, values kept and in flight, graphs,
    network, checkpoints, a step's scratch, fixed, the page tables; the load's buffers, fixed and page tables
    while loading; running (all of the first), loading (weights and the second), the peak (the larger), what a
    token reads and the tables it stores (read by rows from storage, not memory); and the chunks in flight and the
    prompt's chunks kept the budget is for: the settings', or with a node's memory (MiB) the most that fit it, those
    in flight first (one when none fits)."""
    out = subprocess.run([str(BUILD / "model-info"), "--layouts", str(model), "--nodes", str(nodes), "--n-ctx",
                          str(n_ctx)] + (["--memory", str(memory_mib)] if memory_mib else []),
                         capture_output=True, text=True, check=True).stdout
    lay = {}
    for line in out.splitlines():
        f = line.split()
        if f[0] == "stage":
            G, P, _, first, last = map(int, f[1:6])
            lay.setdefault((G, P), []).append(dict(first=first, last=last,
                                                   **dict(zip(BUDGET_KEYS, map(int, f[6:]), strict=True))))
    return lay
