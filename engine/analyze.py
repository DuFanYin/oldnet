#!/usr/bin/env python3
"""What a run of engine/run.py measured: token rates from the client's results, and where a
generated token's time goes from the nodes' traces.

  uv run engine/analyze.py runs/engine/<run>      # prints, and writes <run>/breakdown.json

Rates (rates()): per request, the tokens after the first over their span; the time to the first
token; all requests together, every token from the first request sent to the last token received.
Breakdown (breakdown()), for every decode step of every sequence: each node's graph build and
compute, each hop (the sender starting to write to the receiver having read the whole message,
on the clock all nodes share), and the rest (queueing, threads, sampling). All in emulated time:
wall-clock times are divided by the run's dilation, rates multiplied by it.
"""
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

EV = struct.Struct("<QQIIIHH")			# t, b, seq, step, a, kind, node (engine/src/net.h Event)
EV_RECV, EV_COMPUTE, EV_SEND_START, EV_SEND_DONE = 1, 2, 3, 4
MSG_FORWARD, MSG_TOKEN = 3, 4


def results(run):
    """The client's results.txt: [{"seq", "sent", "tokens", "at"}], times in ns on the shared clock."""
    reqs = []
    for line in (Path(run) / "results.txt").read_text().splitlines():
        x = line.split()
        if len(x) < 3:
            continue
        pairs = [tuple(map(int, p.split(":"))) for p in x[3:]]
        reqs.append({"seq": int(x[0]), "sent": int(x[1]), "tokens": [t for t, _ in pairs], "at": [a for _, a in pairs]})
    return reqs


def rates(reqs, f):
    done = [r for r in reqs if r["at"]]
    multi = [r for r in done if len(r["at"]) > 1]
    if not multi:
        return {}
    tps = sum(len(r["at"]) - 1 for r in multi) / (sum(r["at"][-1] - r["at"][0] for r in multi) / 1e9)
    ttft = sum(r["at"][0] - r["sent"] for r in done) / len(done) / 1e9
    total = sum(len(r["at"]) for r in done)
    span = (max(r["at"][-1] for r in done) - min(r["sent"] for r in done)) / 1e9
    return {"decode_tok_s": round(tps * f, 3), "decode_wall_tok_s": round(tps, 3), "ttft_s": round(ttft / f, 4),
            "tokens": total, "total_tok_s": round(total / span * f, 3)}


def load(run):
    events = []
    for p in sorted((run / "trace").glob("node*.trace")):
        data = p.read_bytes()
        events += [EV.unpack_from(data, i) for i in range(0, len(data), EV.size)]
    return events


def breakdown(run):
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    f = summary.get("dilation", 1)
    n = summary["nodes"]
    ev = load(run)
    comp = {}					# (seq, step, node) -> (start, build, compute)
    hops = defaultdict(list)			# (seq, step) -> [hop ns]
    tok_at = {}					# (seq, step) -> time node 0 got the token
    for t, b, seq, step, a, kind, node in ev:
        if kind == EV_COMPUTE:
            comp[(seq, step, node)] = (t, a, b)
        elif kind == EV_RECV and a in (MSG_FORWARD, MSG_TOKEN):
            hops[(seq, step)].append(t - b)
            if a == MSG_TOKEN:
                tok_at[(seq, step)] = t
    rows = []
    for (seq, step), t_tok in sorted(tok_at.items()):
        if step == 0 or (seq, step - 1) not in tok_at:	# decode steps only: from the previous token
            continue
        total = t_tok - tok_at[(seq, step - 1)]
        c = [comp.get((seq, step, i)) for i in range(n)]
        if None in c or len(hops[(seq, step)]) != n:
            continue
        build = sum(x[1] for x in c)
        compute = sum(x[2] for x in c)
        hop = sum(hops[(seq, step)])
        rows.append({"total": total, "build": build, "compute": compute, "hops": hop,
                     "other": total - build - compute - hop, "per_node_compute": [x[2] for x in c],
                     "per_node_build": [x[1] for x in c], "hop_each": hops[(seq, step)]})
    if not rows:
        sys.exit(f"analyze: no complete decode steps in {run}")

    def mean(k):
        return sum(r[k] for r in rows) / len(rows) / f / 1e6	# ms, emulated

    res = {"steps": len(rows), "dilation": f, "nodes": n,
           "ms": {k: round(mean(k), 3) for k in ("total", "build", "compute", "hops", "other")},
           "per_node_compute_ms": [round(sum(r["per_node_compute"][i] for r in rows) / len(rows) / f / 1e6, 3) for i in range(n)],
           "per_node_build_ms": [round(sum(r["per_node_build"][i] for r in rows) / len(rows) / f / 1e6, 3) for i in range(n)],
           "hop_ms": round(sum(sum(r["hop_each"]) for r in rows) / (len(rows) * n) / f / 1e6, 3)}
    (run / "breakdown.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    for run in sys.argv[1:]:
        f = json.loads((Path(run) / "summary.json").read_text()).get("dilation", 1)
        q = rates(results(run), f)
        if q:
            print(f"{Path(run).name}: decode {q['decode_tok_s']:.2f} tok/s per request, first token "
                  f"{q['ttft_s'] * 1000:.0f} ms, all requests {q['total_tok_s']:.2f} tok/s (emulated)")
        r = breakdown(run)
        m = r["ms"]
        print(f"{Path(run).name}: {r['steps']} decode steps, {r['nodes']} nodes, emulated ms per token: total {m['total']:.1f} = "
              f"compute {m['compute']:.1f} + graph build {m['build']:.1f} + {r['nodes']} hops {m['hops']:.1f} "
              f"({r['hop_ms']:.2f} each) + other {m['other']:.1f}")
        print(f"  compute per node: {' '.join(f'{x:.1f}' for x in r['per_node_compute_ms'])}")
        print(f"  build per node:   {' '.join(f'{x:.2f}' for x in r['per_node_build_ms'])}")


if __name__ == "__main__":
    main()
