"""Lay the model out over the nodes of a pipeline and write the plan file swarm-node reads.

Each layer costs the bytes it reads per token (`swarm-node --costs`: its weights, with 8 of the
256 stacked experts); the output head (523 MiB, about 8 layers) goes either with the last node
with layers (H = 0) or, split by rows (token ids), to H nodes of its own. A node reads the
head's rows HEAD_SPEED times as fast as layers, so its bytes count that much less.
"bytes" lays out so that the slowest node is as fast as possible: with several requests in
flight it sets the throughput. "layers" splits by layer count with the head on the last node,
for comparison.
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NODE = ROOT / "engine" / "build" / "swarm-node"
HEAD_SPEED = 1.19       # 10.38 / 8.74 GB/s, fitted in docs/performance-model.md
ROW_ALIGN = 64          # head shards start at multiples of this many rows


def costs(model):
    """{"read": [bytes read per token by layer], "stored": [bytes stored by layer], "cache": [cache bytes per
    token of context by layer], "head": head bytes, "vocab": rows of output.weight, "rows_bytes": bytes of
    output.weight}"""
    out = subprocess.run([str(NODE), "--costs", str(model)], capture_output=True, text=True, check=True).stdout
    c = {"read": [], "stored": [], "cache": []}
    for line in out.splitlines():
        f = line.split()
        if f[0] == "layer":
            c["read"].append(float(f[2]))
            c["stored"].append(float(f[3]))
            c["cache"].append(float(f[4]))
        elif f[0] == "head":
            c.update(head=float(f[1]), vocab=int(f[3]), rows_bytes=float(f[4]))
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

    def seg(i, j):			# layers i..j-1, with the head if j is the end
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
    return list(zip(b[:-1], b[1:]))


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
                                         node_costs(c["cache"], 0, ranges))] +
            [shard_bytes(c, lo, hi) for lo, hi in rows])


def write(path, model, c, ranges, rows, addrs, ctx=2048, threads=1, trace=None):
    lines = [f"model {model}", f"ctx {ctx}", f"threads {threads}"]
    if trace:
        lines.append(f"trace {trace}")
    for i, ((a, b), (ip, port)) in enumerate(zip(ranges, addrs)):
        whole = f" head 0 {c['vocab']}" if not rows and i == len(ranges) - 1 else ""
        lines.append(f"node {i} {ip} {port} layers {a} {b}{whole}")
    for j, ((lo, hi), (ip, port)) in enumerate(zip(rows, addrs[len(ranges):])):
        lines.append(f"node {len(ranges) + j} {ip} {port} head {lo} {hi}")
    Path(path).write_text("\n".join(lines) + "\n")
