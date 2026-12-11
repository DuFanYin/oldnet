"""What a run of the first phase's runtime measured: token rates from the client's
results, and where a generated token's time goes from the nodes' traces. All in emulated time:
wall-clock times divided by the run's dilation, rates multiplied by it.

  uv run -m analysis.analyze runs/engine/<run>      # prints, and writes <run>/breakdown.json

rates(): per request, the tokens after the first over their span; the time to the first token; all
requests together, every token from the first request sent to the last token received.

breakdown(), a pipeline: for every decode step of every sequence, along its critical path (the
nodes the token waited for), each node's graph build and compute; each hop (the sender starting to
write to the receiver having read the whole message, on the clock all nodes share); the time a
message waited at a node busy with other work; and the rest (send queues, threads, sampling). Also
every node's compute, and each request's mean time per token (requests with different contexts
differ). Runs before the receiver thread (commit 83bd323 and older) read a message only once the
node was free, so their hops include that waiting.

split_breakdown(), split layers: the nodes of a stage step together, so per decode step each node's graph
build, compute and waiting for the other nodes' partial results, each stage's time (the mean of its nodes'
build + compute + waiting) and the rest of the time per token (passing the state between stages, the token to
node 0 and node 0's next step to the rest of stage 0). The time per token ends when node 0 has the token's
last piece from the network (MSG_TOKEN, one from each node of the last stage; its own, with one stage, is not
timed). allreduce_breakdown(), each all-reduce at each node: from its own partial sum being ready (its first
send of it) to the last of the others' partial sums read, split into waiting for the slowest node (the last of
the others to be ready, after this one) and the network (from then to that partial sum read: sending it, P - 1
copies one after another over TCP or one by multicast, the links, reading).

At the bandwidth cap ("corrected"): resctrl's cap does not hold for a node that reads in bursts
(python -m emulator.validate burst: up to 1.7 times the cap at 2.4 ms on, 3.1 ms off), as nodes of split layers
and nodes with the CPU padded do. With the bandwidth each node read at (memory_bandwidth(), MBM),
its memory-bound time (with the CPU padded, EV_CPU; else its compute) is scaled to the cap (the
device's bandwidth, summary.json's mem_bw), and the time per token corrected: along the critical
path in a pipeline, by each stage's mean change with split layers.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

from emulator import give_back
from emulator.devices import DEVICES

EV = struct.Struct("<QQIIIHH")                  # t, b, seq, step, a, kind, node (the first phase's trace event)
EV_RECV, EV_COMPUTE, EV_SEND_START, EV_SEND_DONE, EV_ALLREDUCE, EV_CPU, EV_STEP = 1, 2, 3, 4, 5, 6, 7
MSG_FORWARD, MSG_TOKEN, MSG_PARTIAL, MSG_RESENT = 3, 4, 9, 12     # the first phase's (its wire.h, before fa609b0)
PIPE_GBS = DEVICES["pi5"].mem_bw  # the cap of runs that do not record it (summary.json's mem_bw, since 12-08)


def save(run, res):
    """<run>/breakdown.json (left to the repository's owner if analyze runs as root)"""
    path = Path(run) / "breakdown.json"
    path.write_text(json.dumps(res, indent=1))
    give_back(path)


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


def gaps(reqs, f):
    """between consecutive tokens of each request (emulated ms): the median, the longest and after
    which token it came; a recovery shows as the longest"""
    gs = [(r["at"][i + 1] - r["at"][i], r["seq"], i + 1) for r in reqs for i in range(len(r["at"]) - 1)]
    if not gs:
        return {}
    srt = sorted(g for g, _, _ in gs)
    worst = max(gs)
    return {"median_ms": round(srt[len(srt) // 2] / f / 1e6, 1), "longest_ms": round(worst[0] / f / 1e6, 1),
            "longest_after": {"seq": worst[1], "token": worst[2]}}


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


def shards(summary):
    """the nodes doing work: replica 0 of each shard (nodes 0..shards-1; in the first phase's runtime the
    replicas after them stood by)"""
    return summary["nodes"] // (summary.get("copies") or 1)


def load(run):
    events = []
    for p in sorted((Path(run) / "trace").glob("node*.trace")):
        data = p.read_bytes()
        events += [EV.unpack_from(data, i) for i in range(0, len(data), EV.size)]
    return events


def node_steps(events):
    """Every node's steps as the trace has them: (seq, step, node) -> {"start", "build", "compute"
    (EV_STEP; EV_COMPUTE before 12-08), "graphs", "wait" (EV_ALLREDUCE; split layers, and every run since
    12-08), "pad", "mem" (EV_CPU, with the CPU padded)}, ns of wall clock; "n" steps under the key (a
    prompt's pieces share step 0: their times add up, "start" is the first's)."""
    st = {}
    for t, b, seq, step, a, kind, node in events:
        if kind not in (EV_STEP, EV_COMPUTE, EV_ALLREDUCE, EV_CPU):
            continue
        d = st.setdefault((seq, step, node), {"n": 0})
        if kind in (EV_STEP, EV_COMPUTE):
            d["n"] += 1
            d["start"] = min(d.get("start", t), t)
            build = a * 1000 if kind == EV_STEP else a
            d["build"], d["compute"] = d.get("build", 0) + build, d.get("compute", 0) + b
        elif kind == EV_ALLREDUCE:
            d["graphs"], d["wait"] = d.get("graphs", 0) + a, d.get("wait", 0) + b
        else:
            d["pad"], d["mem"] = d.get("pad", 0) + a * 1000, d.get("mem", 0) + b
    return st


def cap_factors(summary):
    """Per node, how much longer its memory-bound time is at the bandwidth cap than at the bandwidth
    it read at (MBM, memory_bandwidth()): measured / cap - 1; None without MBM. resctrl lets bursts through
    (python -m emulator.validate burst), so the measured bandwidth is above the cap."""
    gbs = (summary.get("mbm") or {}).get("gb_s")
    if not gbs or None in gbs:
        return None
    cap = summary.get("mem_bw") or PIPE_GBS
    return [g / cap - 1 for g in gbs]


def memory_bandwidth(t, before, after, f):
    """Each node's memory bandwidth while computing: the bytes its resctrl group read (MBM, before and
    after the client) over the time its steps computed (with the CPU padded, the memory-bound time),
    in emulated GB/s (times the dilation), and the bytes per step, into the run's summary (t, a
    harness Test). Checks the bytes the plan assumes and the bandwidth the caps give."""
    if None in before or None in after:
        t.log("memory bandwidth: no MBM counters")
        return
    comp, mem, steps = {}, {}, {}
    for (_, _, node), d in node_steps(load(t.out)).items():
        if "compute" in d:
            comp[node] = comp.get(node, 0) + d["compute"]
            steps[node] = steps.get(node, 0) + d["n"]
        if "mem" in d:
            mem[node] = mem.get(node, 0) + d["mem"]
    if mem:
        comp = mem
    gbs = [round((b - a) / (comp.get(i, 0) / 1e9) * f / 1e9, 2) if comp.get(i) else None
           for i, (a, b) in enumerate(zip(before, after, strict=True))]
    per = [round((b - a) / steps[i] / 2**20, 1) if steps.get(i) else None
           for i, (a, b) in enumerate(zip(before, after, strict=True))]
    t.data["mbm"] = {"gb_s": gbs, "mib_per_step": per}
    t.log(f"memory bandwidth while computing (MBM), emulated GB/s per node: {' '.join(str(x) for x in gbs)}")
    t.log(f"  MiB read per step (prefill included): {' '.join(str(x) for x in per)}")


def breakdown(run):
    """Per decode step, the critical path: from the token that reached node 0 last (the head's
    nodes answer in parallel) back to node 0's compute, each message matched to its sender by
    sent_ns. Its computes, hops and the rest add up to the time between two tokens."""
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    f = summary.get("dilation", 1)
    n = shards(summary)
    events = load(run)
    ns = node_steps(events)
    comp = {k: (d["start"], d["build"], d["compute"]) for k, d in ns.items() if "compute" in d}
    mem = {k: d["mem"] for k, d in ns.items() if "mem" in d}    # CPU padded: ns memory bound, of padding
    pad = {k: d["pad"] for k, d in ns.items() if "pad" in d}
    fac = cap_factors(summary)
    sender = {}                                 # (sent_ns, seq, step, type) -> node
    fwd_in = {}                                 # (seq, step, node) -> (recv t, sent_ns)
    tok_in = {}                                 # (seq, step) -> (recv t, sent_ns) of the token's last piece
    for t, b, seq, step, a, kind, node in events:
        if kind == EV_SEND_START:
            sender[(t, seq, step, a)] = node
        elif kind == EV_RECV and a == MSG_FORWARD:
            fwd_in[(seq, step, node)] = (t, b)
        elif kind == EV_RECV and a == MSG_TOKEN:
            if (seq, step) not in tok_in or t > tok_in[(seq, step)][0]:
                tok_in[(seq, step)] = (t, b)
    rows = []
    for (seq, step), (t_tok, sent) in sorted(tok_in.items()):
        if step == 0 or (seq, step - 1) not in tok_in:  # decode steps only: from the previous token
            continue
        total = t_tok - tok_in[(seq, step - 1)][0]
        hops, path, waits = [t_tok - sent], [], []
        node = sender.get((sent, seq, step, MSG_TOKEN))
        path_nodes = []
        while node is not None and (seq, step, node) in comp:
            c = comp[(seq, step, node)]
            path.append(c)
            path_nodes.append(node)
            if node == 0:                       # its input: the previous step's token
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
        extra = (sum(mem[(seq, step, i)] * fac[i] for i in path_nodes)
                 if fac and all((seq, step, i) in mem for i in path_nodes) else None)
        rows.append({"seq": seq, "step": step, "total": total, "extra": extra, "build": build, "compute": compute,
                     "hops": hop, "wait": wait, "other": total - build - compute - hop - wait, "n_hops": len(hops),
                     "per_node_compute": [x[2] for x in allc], "per_node_build": [x[1] for x in allc]})
    if not rows:
        raise ValueError(f"no complete decode steps in {run}")

    def ms(x):
        return x / len(rows) / f / 1e6          # the mean over the steps, emulated ms

    res = {"steps": len(rows), "dilation": f, "nodes": n,
           "ms": {k: round(ms(sum(r[k] for r in rows)), 3)
                  for k in ("total", "build", "compute", "hops", "wait", "other")},
           "path_hops": round(sum(r["n_hops"] for r in rows) / len(rows), 2),
           **{f"per_node_{k}_ms": [round(ms(sum(r[f"per_node_{k}"][i] for r in rows)), 3) for i in range(n)]
              for k in ("compute", "build")}}
    res["hop_ms"] = round(res["ms"]["hops"] / res["path_hops"], 3)
    if mem:
        steps = {(r["seq"], r["step"]) for r in rows}
        for name, d in (("mem", mem), ("pad", pad)):
            res[f"per_node_{name}_ms"] = [round(sum(d.get((q, k, i), 0) for q, k in steps) / len(steps) / f / 1e6, 3)
                                          for i in range(n)]
    per_seq = {}                                # requests differ in context: each one's mean time per token
    for r in rows:
        per_seq.setdefault(r["seq"], []).append(r["total"])
    res["per_request_total_ms"] = {s: round(sum(v) / len(v) / f / 1e6, 1) for s, v in sorted(per_seq.items())}
    if all(r["extra"] is not None for r in rows):       # the memory-bound products at the cap (split_breakdown)
        tot = (sum(r["total"] + r["extra"] for r in rows)) / len(rows) / f / 1e6
        res["corrected"] = {"total_ms": round(tot, 2), "tok_s": round(1e3 / tot, 3)}
    save(run, res)
    return res


def allreduce_breakdown(events, n, P, steps, ranges, copies):
    """per all-reduce, mean over the nodes and the decode steps given ((seq, step) pairs): ns waiting for the
    slowest node and ns of network (wall clock). copies: the sends of a partial sum, P - 1 over TCP, 1 by
    multicast (a partial sum pulled again goes as MSG_RESENT, not counted). A step where a node sent
    other than 2 partial sums per layer of its stage, `copies` each (a partial sum sent again before MSG_RESENT
    existed), is left out; None if every step is (runs before MSG_PARTIAL carried the step)."""
    sends, sender = {}, {}
    for t, _, seq, step, a, kind, node in events:
        if kind == EV_SEND_START and a == MSG_PARTIAL:
            sends.setdefault((node, seq, step), []).append(t)
            sender[(t, seq, step)] = node
    odd = set()
    for (node, seq, step), v in sends.items():
        a, b = ranges[node // P]
        if (seq, step) in steps and len(v) != 2 * (b - a + 1) * copies:
            odd.add((seq, step))
    steps = steps - odd
    if not steps:
        return None, None
    for v in sends.values():
        v.sort()
    ready = {k: v[::copies] for k, v in sends.items()}  # `copies` sends per all-reduce, in all-reduce order
    allreduce_of = {(t, seq, step): i // copies for (node, seq, step), v in sends.items() for i, t in enumerate(v)}
    last, resent = {}, set()
    for t, b, seq, step, a, kind, node in events:
        if kind == EV_RECV and a == MSG_RESENT:		# its last partial sum came again over TCP: left out
            resent.add((node, seq, step))
        if kind == EV_RECV and a == MSG_PARTIAL and (b, seq, step) in sender:
            k = allreduce_of[(b, seq, step)]
            key = (node, seq, step, k)
            last[key] = max(last.get(key, 0), t)
    slow = net = 0.0
    count = 0
    for seq, step in steps:
        for j in range(n):
            if (j, seq, step) in resent:
                continue
            g0 = j - j % P
            own = ready.get((j, seq, step), [])
            for k, r in enumerate(own):
                if (j, seq, step, k) not in last:
                    continue
                peers = [ready.get((i, seq, step), [])[k:k + 1] for i in range(g0, g0 + P) if i != j]
                if not all(peers):
                    continue
                peers = [x[0] for x in peers]
                slowest = max(peers + [r])              # this node itself if the others were ready first
                slow += slowest - r
                net += max(0, last[(j, seq, step, k)] - slowest)        # 0: the partial sums were in when it was ready
                count += 1
    return (slow / count, net / count) if count else (None, None)


def split_breakdown(run):
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    f, n, P = summary.get("dilation", 1), shards(summary), summary["split_layers"]
    tok_in = {}
    events = load(run)
    ns = node_steps(events)
    for t, _, seq, step, a, kind, node in events:
        if kind == EV_RECV and a == MSG_TOKEN and node == 0:
            if (seq, step) not in tok_in or t > tok_in[(seq, step)]:
                tok_in[(seq, step)] = t
    rows = []
    for (seq, step), t in sorted(tok_in.items()):
        if step == 0 or (seq, step - 1) not in tok_in:
            continue
        d = [ns.get((seq, step, i), {}) for i in range(n)]
        if any("compute" not in x or "wait" not in x for x in d):
            continue
        rows.append({"seq": seq, "step": step, "total": t - tok_in[(seq, step - 1)],
                     **{k: [x.get(k) for x in d] for k in ("build", "compute", "wait", "graphs", "pad", "mem")}})
    if not rows:
        raise ValueError(f"no complete decode steps in {run}")

    def ms(x):
        return round(x / len(rows) / f / 1e6, 3)

    padded = all(None not in r["mem"] for r in rows)
    per = {k: [ms(sum(r[k][i] for r in rows)) for i in range(n)]
           for k in ("build", "compute", "wait") + (("pad", "mem") if padded else ())}
    stages = [sum(per["build"][i] + per["compute"][i] + per["wait"][i] for i in range(g, g + P)) / P
              for g in range(0, n, P)]
    total = ms(sum(r["total"] for r in rows))
    res = {"steps": len(rows), "dilation": f, "nodes": n, "split_layers": P, "ms": {"total": total},
           "group_ms": [round(x, 3) for x in stages], "between_groups_ms": round(total - sum(stages), 3),
           "graphs_per_step": sum(rows[0]["graphs"]) / n,
           **{f"per_node_{k}_ms": v for k, v in per.items()}}
    copies = 1 if summary.get("sync") == "multicast" else P - 1
    slow, net = allreduce_breakdown(events, n, P, {(r["seq"], r["step"]) for r in rows}, summary["plan"]["ranges"],
                               copies)
    if slow is not None:
        res["sync_ms"] = {"slowest_node": round(slow / f / 1e6, 4), "network": round(net / f / 1e6, 4)}
    if copies == 1:     # multicast: partial sums that did not come in 50 ms and were pulled again over TCP
        res["resent"] = sum(kind == EV_RECV and a == MSG_RESENT for _, _, _, _, a, kind, _ in events)
    fac = cap_factors(summary)
    if fac:             # compute at the cap: each stage longer by its nodes' mean change
        bound = per["mem"] if padded else per["compute"]        # padded: only the memory-bound products
        extra = [sum(bound[i] * fac[i] for i in range(g, g + P)) / P for g in range(0, n, P)]
        res["cap_gb_s"] = summary.get("mem_bw") or PIPE_GBS
        res["mbm_gb_s"] = summary["mbm"]["gb_s"]
        res["corrected"] = {"total_ms": round(total + sum(extra), 2), "tok_s": round(1e3 / (total + sum(extra)), 3)}
    save(run, res)
    return res


def print_split(name, r):
    print(f"{name}: {r['steps']} decode steps, {r['nodes']} nodes in stages of {r['split_layers']}, emulated ms per "
          f"token: total {r['ms']['total']:.1f} = stages {' + '.join(f'{x:.1f}' for x in r['group_ms'])} + between "
          f"stages {r['between_groups_ms']:.1f}; {r['graphs_per_step']:.0f} graphs per node and step")
    for k in ("compute", "build", "wait", "mem", "pad"):
        if f"per_node_{k}_ms" in r:
            print(f"  {k + ' per node:':18s}{' '.join(f'{x:.2f}' for x in r[f'per_node_{k}_ms'])}")
    if "sync_ms" in r:
        sm = r["sync_ms"]
        print(f"  per all-reduce, waiting for the slowest node {sm['slowest_node']:.3f} ms + network "
              f"{sm['network']:.3f} ms (emulated)")
    if "resent" in r:
        print(f"  multicast partial sums pulled again over TCP: {r['resent']}")
    if "corrected" in r:
        c, gbs = r["corrected"], r["mbm_gb_s"]
        print(f"  computing at the cap ({r['cap_gb_s']:g} GB/s against {min(gbs):.1f}-{max(gbs):.1f} measured): "
              f"{c['total_ms']:.1f} ms per token, {c['tok_s']:.2f} tok/s")


def print_pipeline(name, r, cap):
    m = r["ms"]
    print(f"{name}: {r['steps']} decode steps, {r['nodes']} nodes, emulated ms per token on the critical path: "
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
        c = r["corrected"]
        print(f"  memory-bound products at the cap ({cap:g} GB/s): {c['total_ms']:.1f} ms per token, "
              f"{c['tok_s']:.2f} tok/s")


def main():
    ap = argparse.ArgumentParser(prog="analysis.analyze", description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="runs/engine/<run> directories")
    for run in ap.parse_args().runs:
        summary = json.loads((run / "summary.json").read_text())
        q = rates(results(run), summary.get("dilation", 1))
        if q:
            print(f"{run.name}: decode {q['decode_tok_s']:.2f} tok/s per request, first token "
                  f"{q['ttft_s'] * 1000:.0f} ms, all requests {q['total_tok_s']:.2f} tok/s (emulated)")
        try:
            if summary.get("split_layers"):
                print_split(run.name, split_breakdown(run))
            else:
                print_pipeline(run.name, breakdown(run), summary.get("mem_bw") or PIPE_GBS)
        except ValueError as e:
            sys.exit(f"analysis.analyze: {e}")


if __name__ == "__main__":
    main()
