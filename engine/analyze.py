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
Split layers (split_breakdown()): the nodes of a group step together, so per decode step each
node's graph build, compute and waiting for the other nodes' partial results (EV_SYNC), each
group's time (the mean of its nodes' build + compute + waiting) and the rest of the time per token
(passing the state between groups, the token to node 0 and node 0's next step to the rest of
group 0). The time per token ends when node 0 has the last part of the token from the network
(its own part, with one group, is not timed).
resctrl's bandwidth cap does not hold for a node that reads in bursts (bench/stage0.py burst: up
to 1.7 times the cap at 2.4 ms on, 3.1 ms off), and a node of split layers computes in short
pieces between syncs: with the run's MBM bandwidths (run.py), each node's compute is also scaled
to the cap (the device's bandwidth, summary.json's mem_bw) and the time per token corrected by each group's
mean change ("corrected").
With the nodes' CPU emulated as a Raspberry Pi 5's (run.py --device pi5 or pi4, EV_CPU): each step's padding
and time in the products reading weights; only those are scaled to the cap, in pipelines too
(their products now come in pieces between padded ops).
Each sync of split layers (sync_breakdown()), at each node: from its own part being ready (its first
send of it) to the last of the others' parts read, split into waiting for the slowest node (the
last of the others to be ready, after this one) and the network (from then to that part read:
sending P - 1 parts one after another, the links, reading).
"""
import json
import struct
import sys
from pathlib import Path

EV = struct.Struct("<QQIIIHH")			# t, b, seq, step, a, kind, node (engine/src/net.h Event)
EV_RECV, EV_COMPUTE, EV_SEND_START, EV_SEND_DONE, EV_SYNC, EV_CPU = 1, 2, 3, 4, 5, 6
MSG_FORWARD, MSG_TOKEN, MSG_PARTIAL = 3, 4, 9
PIPE_GBS = 10.0			# emulated GB/s of the cap for runs that do not record it (a Pi 5's bandwidth)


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
    mem, pad = {}, {}				# (seq, step, node) -> ns memory bound, ns of padding (CPU padded)
    sender = {}					# (sent_ns, seq, step, type) -> node
    fwd_in = {}					# (seq, step, node) -> (recv t, sent_ns)
    tok_in = {}					# (seq, step) -> (recv t, sent_ns) of the last token part
    for t, b, seq, step, a, kind, node in load(run):
        if kind == EV_COMPUTE:
            comp[(seq, step, node)] = (t, a, b)
        elif kind == EV_CPU:
            mem[(seq, step, node)] = b
            pad[(seq, step, node)] = a * 1000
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
        path_nodes = []
        while node is not None and (seq, step, node) in comp:
            c = comp[(seq, step, node)]
            path.append(c)
            path_nodes.append(node)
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
        gbs = (summary.get("mbm") or {}).get("gb_s")
        cap = summary.get("mem_bw") or PIPE_GBS
        extra = (sum(mem[(seq, step, i)] * (gbs[i] / cap - 1) for i in path_nodes)
                 if gbs and None not in gbs and all((seq, step, i) in mem for i in path_nodes) else None)
        rows.append({"seq": seq, "step": step, "total": total, "extra": extra, "build": build, "compute": compute, "hops": hop, "wait": wait,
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
    if mem:
        steps = {(r["seq"], r["step"]) for r in rows}
        for name, d in (("mem", mem), ("pad", pad)):
            res[f"per_node_{name}_ms"] = [round(sum(d.get((q, k, i), 0) for q, k in steps) / len(steps) / f / 1e6, 3)
                                          for i in range(n)]
    per_seq = {}				# requests differ in context: each one's mean time per token
    for r in rows:
        per_seq.setdefault(r["seq"], []).append(r["total"])
    res["per_request_total_ms"] = {s: round(sum(v) / len(v) / f / 1e6, 1) for s, v in sorted(per_seq.items())}
    if all(r["extra"] is not None for r in rows):	# the memory-bound products at the cap (split_breakdown)
        tot = (sum(r["total"] + r["extra"] for r in rows)) / len(rows) / f / 1e6
        res["corrected"] = {"total_ms": round(tot, 2), "tok_s": round(1e3 / tot, 3)}
    (run / "breakdown.json").write_text(json.dumps(res, indent=1))
    return res


def sync_breakdown(events, n, P, steps, ranges):
    """per sync, mean over the nodes and the decode steps given ((seq, step) pairs): ns waiting for the
    slowest node and ns of network (wall clock). None for runs before MSG_PARTIAL carried the step
    (each node's sends per step must be 2 syncs per layer of its group to P - 1 nodes)."""
    sends, sender = {}, {}
    for t, b, seq, step, a, kind, node in events:
        if kind == EV_SEND_START and a == MSG_PARTIAL:
            sends.setdefault((node, seq, step), []).append(t)
            sender[(t, seq, step)] = node
    for (node, seq, step), v in sends.items():
        a, b = ranges[node // P]
        if (seq, step) in steps and len(v) != 2 * (b - a + 1) * (P - 1):
            return None, None
    for v in sends.values():
        v.sort()
    ready = {k: v[::P - 1] for k, v in sends.items()}	# P - 1 sends per sync, in sync order
    sync_of = {(t, seq, step): i // (P - 1) for (node, seq, step), v in sends.items() for i, t in enumerate(v)}
    last = {}
    for t, b, seq, step, a, kind, node in events:
        if kind == EV_RECV and a == MSG_PARTIAL and (b, seq, step) in sender:
            k = sync_of[(b, seq, step)]
            key = (node, seq, step, k)
            last[key] = max(last.get(key, 0), t)
    slow = net = 0.0
    count = 0
    for seq, step in steps:
        for j in range(n):
            g0 = j - j % P
            own = ready.get((j, seq, step), [])
            for k, r in enumerate(own):
                if (j, seq, step, k) not in last:
                    continue
                peers = [ready.get((i, seq, step), [])[k:k + 1] for i in range(g0, g0 + P) if i != j]
                if not all(peers):
                    continue
                peers = [x[0] for x in peers]
                slowest = max(peers + [r])		# this node itself if the others were ready first
                slow += slowest - r
                net += max(0, last[(j, seq, step, k)] - slowest)	# 0: the parts were in when it was ready
                count += 1
    return (slow / count, net / count) if count else (None, None)


def split_breakdown(run):
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    f, n, P = summary.get("dilation", 1), summary["nodes"], summary["split_layers"]
    comp, sync, tok_in, cpu = {}, {}, {}, {}
    events = load(run)
    for t, b, seq, step, a, kind, node in events:
        if kind == EV_COMPUTE:
            comp[(seq, step, node)] = (a, b)
        elif kind == EV_CPU:
            cpu[(seq, step, node)] = (a * 1000, b)		# padding added, memory-bound products
        elif kind == EV_SYNC:
            sync[(seq, step, node)] = (a, b)
        elif kind == EV_RECV and a == MSG_TOKEN and node == 0:
            if (seq, step) not in tok_in or t > tok_in[(seq, step)]:
                tok_in[(seq, step)] = t
    rows = []
    for (seq, step), t in sorted(tok_in.items()):
        if step == 0 or (seq, step - 1) not in tok_in:
            continue
        if any((seq, step, i) not in comp or (seq, step, i) not in sync for i in range(n)):
            continue
        rows.append({"seq": seq, "step": step, "total": t - tok_in[(seq, step - 1)],
                     "build": [comp[(seq, step, i)][0] for i in range(n)],
                     "compute": [comp[(seq, step, i)][1] for i in range(n)],
                     "wait": [sync[(seq, step, i)][1] for i in range(n)],
                     "graphs": [sync[(seq, step, i)][0] for i in range(n)],
                     "pad": [cpu[(seq, step, i)][0] if (seq, step, i) in cpu else None for i in range(n)],
                     "mem": [cpu[(seq, step, i)][1] if (seq, step, i) in cpu else None for i in range(n)]})
    if not rows:
        sys.exit(f"analyze: no complete decode steps in {run}")

    def ms(x):
        return round(x / len(rows) / f / 1e6, 3)

    padded = all(None not in r["mem"] for r in rows)
    per = {k: [ms(sum(r[k][i] for r in rows)) for i in range(n)]
           for k in ("build", "compute", "wait") + (("pad", "mem") if padded else ())}
    groups = [sum(per["build"][i] + per["compute"][i] + per["wait"][i] for i in range(g, g + P)) / P
              for g in range(0, n, P)]
    total = ms(sum(r["total"] for r in rows))
    res = {"steps": len(rows), "dilation": f, "nodes": n, "split_layers": P, "ms": {"total": total},
           "group_ms": [round(x, 3) for x in groups], "between_groups_ms": round(total - sum(groups), 3),
           "graphs_per_step": sum(rows[0]["graphs"]) / n,
           **{f"per_node_{k}_ms": v for k, v in per.items()}}
    slow, net = sync_breakdown(events, n, P, {(r["seq"], r["step"]) for r in rows}, summary["plan"]["ranges"])
    if slow is not None:
        res["sync_ms"] = {"slowest_node": round(slow / f / 1e6, 4), "network": round(net / f / 1e6, 4)}
    gbs = (summary.get("mbm") or {}).get("gb_s")
    if gbs and None not in gbs:		# compute at the cap: each group longer by its nodes' mean change
        bound = per["mem"] if padded else per["compute"]	# padded: only the memory-bound products
        cap = summary.get("mem_bw") or PIPE_GBS
        extra = [sum(bound[i] * (gbs[i] / cap - 1) for i in range(g, g + P)) / P for g in range(0, n, P)]
        res["cap_gb_s"] = cap
        res["mbm_gb_s"] = gbs
        res["corrected"] = {"total_ms": round(total + sum(extra), 2), "tok_s": round(1e3 / (total + sum(extra)), 3)}
    (run / "breakdown.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    for run in sys.argv[1:]:
        summ = json.loads((Path(run) / "summary.json").read_text())
        f = summ.get("dilation", 1)
        q = rates(results(run), f)
        if q:
            print(f"{Path(run).name}: decode {q['decode_tok_s']:.2f} tok/s per request, first token "
                  f"{q['ttft_s'] * 1000:.0f} ms, all requests {q['total_tok_s']:.2f} tok/s (emulated)")
        if summ.get("split_layers"):
            r = split_breakdown(run)
            print(f"{Path(run).name}: {r['steps']} decode steps, {r['nodes']} nodes in groups of {r['split_layers']}, "
                  f"emulated ms per token: total {r['ms']['total']:.1f} = groups "
                  f"{' + '.join(f'{x:.1f}' for x in r['group_ms'])} + between groups {r['between_groups_ms']:.1f}; "
                  f"{r['graphs_per_step']:.0f} graphs per node and step")
            for k in ("compute", "build", "wait", "mem", "pad"):
                if f"per_node_{k}_ms" in r:
                    print(f"  {k + ' per node:':18s}{' '.join(f'{x:.2f}' for x in r[f'per_node_{k}_ms'])}")
            if "sync_ms" in r:
                sm = r["sync_ms"]
                print(f"  per sync, waiting for the slowest node {sm['slowest_node']:.3f} ms + network {sm['network']:.3f} ms "
                      f"(emulated)")
            if "corrected" in r:
                c = r["corrected"]
                print(f"  computing at the cap ({r.get('cap_gb_s', PIPE_GBS):g} GB/s against {min(r['mbm_gb_s']):.1f}-{max(r['mbm_gb_s']):.1f} "
                      f"measured): {c['total_ms']:.1f} ms per token, {c['tok_s']:.2f} tok/s")
            continue
        r = breakdown(run)
        m = r["ms"]
        print(f"{Path(run).name}: {r['steps']} decode steps, {r['nodes']} nodes, emulated ms per token on the critical path: "
              f"total {m['total']:.1f} = compute {m['compute']:.1f} + graph build {m['build']:.1f} + "
              f"{r['path_hops']:g} hops {m['hops']:.1f} ({r['hop_ms']:.2f} each) + waiting for a busy node "
              f"{m['wait']:.1f} + other {m['other']:.1f}")
        print(f"  compute per node: {' '.join(f'{x:.1f}' for x in r['per_node_compute_ms'])}")
        print(f"  build per node:   {' '.join(f'{x:.2f}' for x in r['per_node_build_ms'])}")
        for k in ("mem", "pad"):
            if f"per_node_{k}_ms" in r:
                print(f"  {k + ' per node:':18s}{' '.join(f'{x:.2f}' for x in r[f'per_node_{k}_ms'])}")
        if len(r["per_request_total_ms"]) > 1:
            print("  per request, ms per token: " + ", ".join(f"{s} {t}" for s, t in r["per_request_total_ms"].items()))
        if "corrected" in r:
            print(f"  memory-bound products at the cap ({summ.get('mem_bw') or PIPE_GBS:g} GB/s): {r['corrected']['total_ms']:.1f} ms per token, "
                  f"{r['corrected']['tok_s']:.2f} tok/s")


if __name__ == "__main__":
    main()
