#!/usr/bin/env python3
"""What a run of engine/run.py measured: token rates from the client's results, and where a
generated token's time goes from the nodes' traces.

  uv run engine/analyze.py runs/engine/<run>      # prints, and writes <run>/breakdown.json

Rates (rates()): per request, the tokens after the first over their span; the time to the first
token; all requests together, every token from the first request sent to the last token received.
Breakdown (breakdown()), for every decode step of every sequence, along its critical path (the
nodes the token waited for): each node's graph build and compute; each hop (the sender starting
to write to the receiver having read the whole message, on the clock all nodes share); the time a
message waited at a node busy with other work; and the rest (send queues, threads, sampling).
Also every node's compute, and each request's mean time per token (requests with different
contexts differ). Runs before the receiver thread (commit 83bd323 and older) read a
message only once the node was free, so their hops include that waiting. All in emulated time:
wall-clock times are divided by the run's dilation, rates multiplied by it.
"""
import json
import struct
import sys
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
    """Per decode step, the critical path: from the token that reached node 0 last (the head's
    nodes answer in parallel) back to node 0's compute, each message matched to its sender by
    sent_ns. Its computes, hops and the rest add up to the time between two tokens."""
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    f = summary.get("dilation", 1)
    n = summary["nodes"]
    comp = {}					# (seq, step, node) -> (start, build, compute)
    sender = {}					# (sent_ns, seq, step, type) -> node
    fwd_in = {}					# (seq, step, node) -> (recv t, sent_ns)
    tok_in = {}					# (seq, step) -> (recv t, sent_ns) of the last token part
    for t, b, seq, step, a, kind, node in load(run):
        if kind == EV_COMPUTE:
            comp[(seq, step, node)] = (t, a, b)
        elif kind == EV_SEND_START:
            sender[(t, seq, step, a)] = node
        elif kind == EV_RECV and a == MSG_FORWARD:
            fwd_in[(seq, step, node)] = (t, b)
        elif kind == EV_RECV and a == MSG_TOKEN:
            if (seq, step) not in tok_in or t > tok_in[(seq, step)][0]:
                tok_in[(seq, step)] = (t, b)
    rows = []
    for (seq, step), (t_tok, sent) in sorted(tok_in.items()):
        if step == 0 or (seq, step - 1) not in tok_in:	# decode steps only: from the previous token
            continue
        total = t_tok - tok_in[(seq, step - 1)][0]
        hops, path, waits = [t_tok - sent], [], []
        node = sender.get((sent, seq, step, MSG_TOKEN))
        while node is not None and (seq, step, node) in comp:
            c = comp[(seq, step, node)]
            path.append(c)
            if node == 0:			# its input: the previous step's token
                waits.append(c[0] - tok_in[(seq, step - 1)][0])
                break
            fin = fwd_in.get((seq, step, node))
            if fin is None:
                node = None
                break
            waits.append(c[0] - fin[0])
            hops.append(fin[0] - fin[1])
            node = sender.get((fin[1], seq, step, MSG_FORWARD))
        allc = [comp.get((seq, step, i)) for i in range(n)]
        if node != 0 or None in allc:
            continue
        build = sum(x[1] for x in path)
        compute = sum(x[2] for x in path)
        hop, wait = sum(hops), sum(waits)
        rows.append({"seq": seq, "total": total, "build": build, "compute": compute, "hops": hop, "wait": wait,
                     "other": total - build - compute - hop - wait, "n_hops": len(hops),
                     "per_node_compute": [x[2] for x in allc], "per_node_build": [x[1] for x in allc]})
    if not rows:
        sys.exit(f"analyze: no complete decode steps in {run}")

    def mean(k):
        return sum(r[k] for r in rows) / len(rows) / f / 1e6	# ms, emulated

    res = {"steps": len(rows), "dilation": f, "nodes": n,
           "ms": {k: round(mean(k), 3) for k in ("total", "build", "compute", "hops", "wait", "other")},
           "path_hops": round(sum(r["n_hops"] for r in rows) / len(rows), 2),
           "per_node_compute_ms": [round(sum(r["per_node_compute"][i] for r in rows) / len(rows) / f / 1e6, 3) for i in range(n)],
           "per_node_build_ms": [round(sum(r["per_node_build"][i] for r in rows) / len(rows) / f / 1e6, 3) for i in range(n)]}
    res["hop_ms"] = round(res["ms"]["hops"] / res["path_hops"], 3)
    per_seq = {}				# requests differ in context: each one's mean time per token
    for r in rows:
        per_seq.setdefault(r["seq"], []).append(r["total"])
    res["per_request_total_ms"] = {s: round(sum(v) / len(v) / f / 1e6, 1) for s, v in sorted(per_seq.items())}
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
        print(f"{Path(run).name}: {r['steps']} decode steps, {r['nodes']} nodes, emulated ms per token on the critical path: "
              f"total {m['total']:.1f} = compute {m['compute']:.1f} + graph build {m['build']:.1f} + "
              f"{r['path_hops']:g} hops {m['hops']:.1f} ({r['hop_ms']:.2f} each) + waiting for a busy node "
              f"{m['wait']:.1f} + other {m['other']:.1f}")
        print(f"  compute per node: {' '.join(f'{x:.1f}' for x in r['per_node_compute_ms'])}")
        print(f"  build per node:   {' '.join(f'{x:.2f}' for x in r['per_node_build_ms'])}")
        if len(r["per_request_total_ms"]) > 1:
            print("  per request, ms per token: " + ", ".join(f"{s} {t}" for s, t in r["per_request_total_ms"].items()))


if __name__ == "__main__":
    main()
