"""Split the model's layers over the nodes of a pipeline and write the plan file swarm-node reads.

Each layer costs the bytes it reads per token (`swarm-node --costs`: its weights, with 8 of the
256 stacked experts); the output head (523 MiB, about 8 layers) goes with the last node.
"bytes" splits so that the largest node cost is as small as possible: with several requests in
flight the slowest node sets the throughput. "layers" splits by layer count, for comparison.
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NODE = ROOT / "engine" / "build" / "swarm-node"


def costs(model):
    """([bytes read per token by layer], head read, [bytes stored by layer], head stored)"""
    out = subprocess.run([str(NODE), "--costs", str(model)], capture_output=True, text=True, check=True).stdout
    read, stored, head = [], [], (0, 0)
    for line in out.splitlines():
        f = line.split()
        if f[0] == "layer":
            read.append(float(f[2]))
            stored.append(float(f[3]))
        elif f[0] == "head":
            head = (float(f[1]), float(f[2]))
    return read, head[0], stored, head[1]


def split(read, head, n, mode="bytes"):
    """n contiguous layer ranges [(first, last)]"""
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


def node_costs(read, head, ranges):
    L = len(read)
    return [sum(read[a:b + 1]) + (head if b == L - 1 else 0) for a, b in ranges]


def write(path, model, ranges, addrs, ctx=2048, threads=1, trace=None):
    lines = [f"model {model}", f"ctx {ctx}", f"threads {threads}"]
    if trace:
        lines.append(f"trace {trace}")
    for i, ((a, b), (ip, port)) in enumerate(zip(ranges, addrs)):
        lines.append(f"node {i} {ip} {port} {a} {b}")
    Path(path).write_text("\n".join(lines) + "\n")
