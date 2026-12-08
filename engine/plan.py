"""Lay the model out over the nodes of a pipeline and write the plan file swarm-node reads.

Each layer costs the bytes it reads per token (`swarm-node --costs`: its weights, with 8 of the
256 stacked experts); the output head (523 MiB, about 8 layers) goes either with the last node
with layers (H = 0) or, split by rows (token ids), to H nodes of its own. A node reads the
head's rows HEAD_SPEED times as fast as layers, so its bytes count that much less.
"bytes" lays out so that the slowest node is as fast as possible: with several requests in
flight it sets the throughput. "layers" splits by layer count with the head on the last node,
for comparison.

Split layers (split_layout(), the design notes): G groups of P nodes, each group a
range of layers split over its nodes; a node reads the parts every node holds whole, its KV
head's K and V projections and 1/P of the rest; the last group's nodes hold the head's rows.
"""
import subprocess
from itertools import pairwise
from pathlib import Path

from engine import BUILD

HEAD_SPEED = 1.19       # 10.38 / 8.74 GB/s, fitted in docs/performance-model.md
ROW_ALIGN = 64          # head shards start at multiples of this many rows
KV_HEADS = 2            # QSA's KV heads: with split layers a node holds one (its K, V projections)


def costs(model):
    """{"read": [bytes read per token by layer], "stored": [bytes stored by layer], "cache": [cache bytes per
    token of context by layer], "rep_read", "rep_stored": [bytes every node of a split layer reads, stores
    whole], "kv": [bytes of the K and V projections], "head": head bytes, "vocab": rows of output.weight,
    "rows_bytes": bytes of output.weight, "arch": {"experts", "used", "n_embd", "hc", "ssm_vheads",
    "ssm_state"}}"""
    out = subprocess.run([str(BUILD / "swarm-node"), "--costs", str(model)], capture_output=True, text=True,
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


def node_reads(c, ranges, rows):
    """bytes each node reads per token, in node order"""
    return node_costs(c["read"], 0 if rows else c["head"], ranges) + [shard_bytes(c, lo, hi) for lo, hi in rows]


def node_stored(c, ranges, rows, ctx=0):
    """bytes of weights each node stores, in node order, and the cache of ctx tokens of context"""
    return ([s + ctx * k for s, k in zip(node_costs(c["stored"], 0 if rows else c["head"], ranges),
                                         node_costs(c["cache"], 0, ranges), strict=True)] +
            [shard_bytes(c, lo, hi) for lo, hi in rows])


def split_layer(c, P, key="read"):
    """per layer, the bytes one of P nodes of a split layer reads per token (key "read") or stores ("stored")"""
    rep, kv_part = c["rep_" + key], (1 if P == 1 else 1 / KV_HEADS)
    return [r + k * kv_part + (t - r - k) / P for t, r, k in zip(c[key], rep, c["kv"], strict=True)]


def split_layout(c, n, P):
    """split layers: (layer ranges of the n / P groups, the head rows of the last group's P nodes)"""
    if n % P:
        raise ValueError(f"{n} nodes are not groups of {P}")
    rows = head_rows(c["vocab"], P)
    head = max(shard_bytes(c, lo, hi) for lo, hi in rows) / HEAD_SPEED
    return split(split_layer(c, P), head, n // P), rows


def split_nodes(c, ranges, rows, P, key="read", ctx=0):
    """split layers: per node (group by group, rank by rank) the bytes it reads per token, or stores
    with the cache of ctx tokens (each node keeps the cache of one KV head of a QSA layer, and all of
    its indexer keys: taken whole here)"""
    per = split_layer(c, P, key)
    out = []
    for g, (a, b) in enumerate(ranges):
        for r in range(P):
            x = sum(per[a:b + 1]) + (ctx * sum(c["cache"][a:b + 1]) if key == "stored" else 0)
            out.append(x + (shard_bytes(c, *rows[r]) if g == len(ranges) - 1 else 0))
    return out


def write(path, model, c, ranges, rows, addrs, ctx=2048, threads=1, trace=None, P=0, pad=None, multicast=0,
          leaves=None, survival=None):
    """the plan file; split layers over P nodes: ranges are the groups', rows the last group's nodes';
    pad (ops, sw, wall GB/s): emulating a slower CPU (the design notes); multicast: the
    port the groups' partial results go to by multicast (the design notes), 0 for TCP;
    leaves: each node's access switch. survival (split layers; the design notes,
    12.1): {"copies": nodes per position, addrs having copy 0's nodes first, then copy 1's...;
    "beat_ms", "storage_mbs", "netcopy_mbs": wall clock; "store": shares a node stores; "target":
    hot copies a position should have}"""
    sv = survival or {}
    copies = sv.get("copies", 1)
    lines = [f"model {model}", f"ctx {ctx}", f"threads {threads}"]
    if multicast:
        lines.append(f"multicast {multicast}")
    if pad:
        lines.append(f"pad {pad[0]:.4g} {pad[1]:.4g} {pad[2]:.4g}")
    if trace:
        lines.append(f"trace {trace}")
    for key, name in (("beat_ms", "beat"), ("store", "store"), ("storage_mbs", "storage"),
                      ("netcopy_mbs", "netcopy"), ("target", "target")):
        if sv.get(key):
            lines.append(f"{name} {sv[key]:g}")
    if P:
        S = len(ranges) * P
        if len(addrs) != S * copies:
            raise ValueError(f"{len(addrs)} addresses for {S} positions x {copies} copies")
        for i, (ip, port) in enumerate(addrs):
            k, s = divmod(i, S)
            g, r = divmod(s, P)
            a, b = ranges[g]
            head = f" head {rows[r][0]} {rows[r][1]}" if g == len(ranges) - 1 else ""
            leaf = f" leaf {leaves[i]}" if leaves else ""
            lines.append(f"node {i} {ip} {port}{leaf} layers {a} {b}{head} split {g} {r} {P}" +
                         (f" copy {k}" if k else ""))
        Path(path).write_text("\n".join(lines) + "\n")
        return
    if copies != 1:
        raise ValueError("copies need split layers")
    for i, ((a, b), (ip, port)) in enumerate(zip(ranges, addrs, strict=False)):  # addrs go on with the head's nodes
        whole = f" head 0 {c['vocab']}" if not rows and i == len(ranges) - 1 else ""
        lines.append(f"node {i} {ip} {port} layers {a} {b}{whole}")
    for j, ((lo, hi), (ip, port)) in enumerate(zip(rows, addrs[len(ranges):], strict=True)):
        lines.append(f"node {len(ranges) + j} {ip} {port} head {lo} {hi}")
    Path(path).write_text("\n".join(lines) + "\n")
