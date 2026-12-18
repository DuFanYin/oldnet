"""A run's summary from its directory's files and what it saw (seen.json): every request's tokens against the
reference, the verdict, then the memory, what the nodes sent and pulled, a token's time, the shards fetched
and loaded, the noise. The same for a run that just ended and for --report on one that ended long ago."""
import json
import re
from pathlib import Path

from emulator.stats import fmt_list
from experiments.run import stage_of
from experiments.run.measure import (
    budget_of,
    counts_of,
    counts_window,
    in_flight_of,
    memory_from_tsv,
    memory_lines,
    node_in_flight,
    shard_events,
)

NOT_IN_FILES = ("how the nodes ended (by themselves, killed for memory)", "the cgroups' peaks and stalls",
                "faults that never happened", "whether every node wrote its counts when asked at the end",
                "the CPU others used (noise)")


def node_log(d, i):
    p = Path(d) / f"node{i}.log"
    return p.read_text(errors="replace") if p.exists() else ""


def out_of(d, k):
    """request k's output: its requester's (requester<k>.out), or, of a run from before the coordinator was in the
    network, its coordinator's (client<k>.out, as such runs named it)"""
    d = Path(d)
    p = d / f"requester{k}.out"
    return p if p.exists() or not (d / f"client{k}.out").exists() else d / f"client{k}.out"


RECOMPUTED = re.compile(r"coordinator \d+: request (\d+) is recomputed")
ASSIGNED = re.compile(r"coordinator \d+: request (\d+): shard \d+ has no node: assigns node")
BEGINS = re.compile(r"^\s*([\d.]+) coordinator \d+: request (\d+): begins on node (\d+)", re.M)


def coordinators_did(logs):
    """what each request's coordinators did, by request (from 1), from the nodes' logs (the coordinators their devices
    held: protocol/device/coordinator_roles.h): {"recomputations", "assigns", "on": the nodes that held one, in the
    order they began}"""
    out, began = {}, {}
    for text in logs.values():
        for pat, key in ((RECOMPUTED, "recomputations"), (ASSIGNED, "assigns")):
            for m in pat.finditer(text):
                e = out.setdefault(int(m.group(1)), {"recomputations": 0, "assigns": 0, "on": []})
                e[key] += 1
        for m in BEGINS.finditer(text):
            out.setdefault(int(m.group(2)), {"recomputations": 0, "assigns": 0, "on": []})
            began.setdefault(int(m.group(2)), []).append((float(m.group(1)), int(m.group(3))))
    for k, b in began.items():
        out[k]["on"] = [n for _, n in sorted(b)]
    return out


def summary_of(out_path, want):
    """a request's result (its requester's output, or its coordinator's before the coordinator was in the
    network): its tokens against the reference, when they came; an old coordinator's counts (None: not in it)"""
    text = out_path.read_text() if out_path.exists() else ""
    lines = dict(line.split(" ", 1) for line in text.splitlines() if " " in line)
    toks = [int(x) for x in lines.get("tokens", "").split()]
    ms = [float(x) for x in lines.get("ms", "").split()]
    rest = lines["recomputations"].split() if "recomputations" in lines else None
    same = toks == want
    first = next((k for k in range(min(len(toks), len(want))) if toks[k] != want[k]), None)
    gaps = [b - a for a, b in zip(ms, ms[1:], strict=False)]
    longest = max(range(len(gaps)), key=lambda k: gaps[k]) if gaps else None
    return {"same": same, "n": len(toks), "first_diff": first, "first_ms": ms[0] if ms else None,
            "rate": (len(ms) - 1) / ((ms[-1] - ms[0]) / 1000) if len(ms) > 1 and ms[-1] > ms[0] else 0,
            "pause_ms": max(gaps) if gaps else 0, "pause_at": longest + 1 if longest is not None else None,
            "recomputations": int(rest[0]) if rest else None, "assigns": int(rest[2]) if rest else None}


def step_times(counts, stages, P, slept):
    """where a step's time goes (the nodes' steps lines): each stage's nodes averaged (by their home
    shard's stage), summed over the stages; per token. With the padding slept, how late the nodes woke from it
    against their computing time."""
    out = []
    for kind, per in (("decode", "decode_steps"), ("prompt", "prompt_tokens")):
        comp = allreduce = cpu = 0.0
        n_stages = 0
        for g in range(stages):
            ns = [c for i, c in counts.items() if stage_of(i, stages, P) == g and c.get(f"{kind}_steps")]
            if ns:
                n_stages += 1
                comp += sum(c[f"{kind}_compute_ns"] / 1e9 / c[per] for c in ns) / len(ns)
                allreduce += sum(c[f"{kind}_allreduce_ns"] / 1e9 / c[per] for c in ns) / len(ns)
                cpu += sum(c[f"{kind}_cpu_ns"] / 1e9 / c[per] for c in ns) / len(ns)
        if n_stages:
            out.append(f"  a {kind} token's time, each stage's nodes averaged, summed over {n_stages} stages: "
                       f"computing {comp:.2f} s, at all-reduces {allreduce:.2f} s, then for the CPU (another "
                       f"request's step on it) {cpu:.2f} s (the rest of the token's time: between steps)")
    late, total, comp = woken_late(counts)
    if slept and late:
        worst = max(late, key=late.get)
        out.append(f"  padding slept, woken after the work was due: {total:.2f} s of {comp:.1f} s computing "
                   f"({total / comp:.2%}); the most a node {late[worst]:.2%} (node {worst}); nodes over 1%: "
                   f"{sum(1 for v in late.values() if v > 0.01)}")
    return out


def woken_late(counts):
    """the padding woken after the work was due against the computing, decode's and the prompt's: by node (of those
    that computed), and over all the nodes, s late and s computing"""
    def both(c, what):     # decode's and the prompt's, s
        return (c.get(f"decode_{what}", 0) + c.get(f"prompt_{what}", 0)) / 1e9

    late = {i: both(c, "late_ns") / both(c, "compute_ns") for i, c in counts.items() if both(c, "compute_ns") > 0}
    return (late, sum(both(c, "late_ns") for c in counts.values()),
            sum(both(c, "compute_ns") for c in counts.values()))


HELD = 0.01     # the host's lateness a run's device time bears, of each kind (device_time)


def device_time(counts, took, slept):
    """Whether the run kept the device's time (docs/emulator.md, "The system's nodes, dilated"): the host kept up with
    each node's compute (its padding woken late, against its computing) and with its network work (its loop behind its
    core, runtime/device.h: the union of the spans from when the core sent a datagram to when it left, against the
    requests' time; the few datagrams before the requests count too), both on the device's clock, each within HELD
    over the nodes. Over it the run's times are not the device's, and it is run again at a larger dilation. Nothing for
    a run whose nodes charge no core."""
    nodes = {i: c for i, c in counts.items() if "core_behind_ns" in c}
    if not nodes or not took:
        return []
    behind = {i: c["core_behind_ns"] / 1e9 / took for i, c in nodes.items()}
    worst = max(behind, key=behind.get)
    loops = sum(behind.values()) / len(behind)
    late, total, comp = woken_late(counts)
    woke = total / comp if slept and comp else 0.0
    held = woke <= HELD and loops <= HELD
    return [f"  the loops behind the device's core: {loops:.2%} of the {took:.1f} s of requests a node on average; "
            f"the most a node {behind[worst]:.2%} (node {worst}); nodes over 1%: "
            f"{sum(1 for v in behind.values() if v > 0.01)}",
            f"  the device's time: {'held' if held else 'NOT held'} (padding woken late {woke:.2%}, loops behind "
            f"{loops:.2%}: each within {HELD:.0%}" + (")" if held else "; run it again at a larger --dilation)")]


def core_lines(counts, logs, device):
    """The device's core (the nodes' core lines, runtime/device.h): the network work charged to it, the protocol's
    events that waited for it, the datagrams held until it had sent them and those that left later than it had. And
    the loops' threads' user CPU from each node's first counts lines to its last (its start left out) against what
    emulator/devices.py's HOST_CORE_US says the protocol takes for what they did then (p_in a message in, p_out a
    datagram out: the net counts; per_s a second): measured so, with the core not charged (--no-core), as HOST_CORE_US
    was, a gap above 25% says to measure them again; with it charged, the loop also runs the core's gate, which
    HOST_CORE_US leaves out, and the gap is only shown. Nothing for a run of no device."""
    if not device:
        return []
    from emulator.devices import HOST_CORE_US as h
    lines = []
    nodes = [c for c in counts.values() if "core_in" in c]
    if nodes:
        def tot(k):
            return sum(c.get(k, 0) for c in nodes)

        charged = tot("core_in_ns") + tot("core_out_ns") + tot("core_tick_ns")
        wait_most = max(c.get("core_wait_most_ns", 0) for c in nodes) / 1e6
        held_most = max(c.get("core_held_most_bytes", 0) for c in nodes) / 1e3
        lines.append(f"  the device's core: {charged / 1e9:.1f} s of network work charged ({tot('core_in')} messages "
                     f"in, {tot('core_out')} datagrams out, ticks {tot('core_tick_ns') / 1e9:.1f} s); the protocol's "
                     f"events that waited for it {tot('core_waited')} (the longest {wait_most:.1f} ms); datagrams "
                     f"held until it had sent them {tot('core_held')} (at most {held_most:.0f} KB a node), left "
                     f"later than it had {tot('core_late')} ({tot('core_late_ns') / 1e6:.1f} ms in all)")
    def more(a, b, *ks):
        return sum(b.get(k, 0) - a.get(k, 0) for k in ks)

    got = want = 0
    for i in counts:
        w = counts_window(logs[i], ("loop", "net"))
        if w is None:
            continue
        t0, a, t1, b = w
        got += more(a, b, "loop_user_ns")
        want += (more(a, b, "in_udp", "in_mc", "in_tcp") * h["p_in"]
                 + more(a, b, "out_udp", "out_mc", "out_tcp") * h["p_out"] + (t1 - t0) * h["per_s"]) * 1e3
    if want:
        gap = got / want - 1
        lines.append(f"  the loops' user CPU from each node's first counts to its last {got / 1e9:.2f} s against "
                     f"{want / 1e9:.2f} s by HOST_CORE_US: {gap:+.0%}"
                     + (" (the core's gate's own work in it: judged with the core not charged)" if nodes else
                        " (more than 25% off: measure them again)" if abs(gap) > 0.25 else ""))
    return lines


def in_flight(d, logs, counts):
    """what the nodes took in flight against the budget's (budget.txt, runtime/node/budget.h): every node's budget
    lines must say the budget's chunks_in_flight and steps_in_flight, and stage 0 must not have begun a prompt's
    chunk more than chunks_in_flight steps beyond the last stage's; (lines, ok), nothing for a run whose files do
    not say"""
    b = Path(d) / "budget.txt"
    want = in_flight_of(b.read_text()) if b.exists() else None
    if want is None:
        return [], True
    other = sorted(i for i, log in logs.items() if any(x != want for x in node_in_flight(log)))
    line = (f"  in flight by the budget: chunks_in_flight {want[0]}, steps_in_flight {want[1]}; nodes that took "
            f"otherwise: {fmt_list(other) if other else 'none'}")
    ahead = {i: c["chunks_ahead_most"] for i, c in counts.items() if "chunks_ahead_most" in c}
    ok = not other
    if ahead:
        most = max(ahead, key=ahead.get)
        ok = ok and ahead[most] <= want[0]
        line += (f"; a prompt's chunks begun ahead of the last stage at most {ahead[most]} (node {most})" +
                 ("" if ahead[most] <= want[0] else ": MORE than chunks_in_flight"))
    return [line], ok


def write_counts(d, counts):
    """counts.tsv: every node's last counts, a column a name, in the order the nodes wrote them"""
    names = list(dict.fromkeys(n for c in counts.values() for n in c))
    with open(Path(d) / "counts.tsv", "w") as f:
        f.write("node\t" + "\t".join(names) + "\n")
        for i, c in counts.items():
            f.write(f"{i}\t" + "\t".join(str(c.get(n, "")) for n in names) + "\n")


def report(a, d, prompts, want, seen):
    """The summary's report lines and the verdict: every request's tokens against the reference, no node
    WRONG, none ended by itself, every fault happened, every node in flight as the budget says (in_flight());
    then the memory, what the nodes sent and pulled,
    a token's time, the shards fetched and loaded, the noise. From the run directory d's files and seen (what
    run() saw, as seen.json keeps it). Returns ok, the lines and every node's counts."""
    from emulator.harness import noise_lines
    d = Path(d)
    logs = {i: node_log(d, i) for i in range(a.N)}
    wrong = [line for i in range(a.N) for line in logs[i].splitlines() if "WRONG" in line]
    crashed = seen.get("crashed") or []
    pending = [tuple(f) for f in seen.get("pending") or []]
    ok = not wrong and not crashed
    lines = []
    did = coordinators_did(logs)
    for k in range(len(prompts)):
        s = summary_of(out_of(d, k), want[k])
        c = did.get(k + 1, {"recomputations": 0, "assigns": 0, "on": []})
        if s["recomputations"] is None:
            s["recomputations"], s["assigns"] = c["recomputations"], c["assigns"]
        if a.stops:             # it must stop: fewer tokens than asked for, each the reference's
            good = s["first_diff"] is None and s["n"] < len(want[k])
        else:
            good = s["same"]
        ok = ok and good
        verdict = ("same" if s["same"] else f"DIFFERENT from token {s['first_diff']}" if s["first_diff"] is not None
                   else f"{s['n']} of {len(want[k])} tokens, the reference's")
        if a.stops:
            verdict += " (stopped, as it must)" if good else " (it must stop)"
        per = f"{1 / s['rate']:.2f} s a token" if s["rate"] else "-"
        lines.append(f"  request {k + 1} ({len(prompts[k])} prompt tokens, {a.prompt[k]}): {verdict}; first token "
                     f"after {s['first_ms'] or 0:.0f} ms, then {per}, longest pause {s['pause_ms']:.0f} ms (before "
                     f"token {s['pause_at']}); recomputations {s['recomputations']}, shards assigned {s['assigns']}" +
                     (f", coordinators on node{'s' * (len(c['on']) > 1)} {', '.join(map(str, c['on']))}"
                      if c["on"] else ""))
    lines.append(f"  nodes' WRONG lines: {len(wrong)}" + (f" (first: {wrong[0]})" if wrong else ""))
    if crashed:
        lines.append(f"  nodes that ended by themselves: {crashed} (see their logs)")
    if seen.get("oom"):
        lines.append(f"  nodes killed for memory (their cgroup's oom_kill): {seen['oom']}")
    if seen.get("unanswered"):
        lines.append(f"  nodes that did not write their counts when asked at the end (theirs below are older): "
                     f"{fmt_list(seen['unanswered'])}")
    if seen.get("memory"):
        budget = budget_of((d / "budget.txt").read_text()) if (d / "budget.txt").exists() else None
        lines += memory_lines(seen["memory"], a.stages, a.P, budget)
    # what the nodes sent and pulled (their last counts lines), and the shards fetched and loaded during the run
    counts = {i: counts_of(logs[i]) for i in range(a.N)}
    # summed over the nodes, by the names they wrote: a name no node wrote fails the report (named once, in C++)
    tot = {}
    for c in counts.values():
        for n, v in c.items():
            tot[n] = tot.get(n, 0) + v
    if not tot:
        lines.append("  no node wrote its counts")
    else:
        why = [f"{tot['lost_at_cap']} at the connections' cap" if tot.get("lost_at_cap") else "",
               f"{tot['lost_at_buffer']} with no room in the send buffer" if tot.get("lost_at_buffer") else ""]
        why = ", ".join(w for w in why if w)
        lines.append(f"  sent, all nodes: {tot['out_bytes'] / 1e6:.1f} MB ({tot['out_tcp']} tcp, {tot['out_udp']} udp, "
                     f"{tot['out_mc']} multicast), dropped going out {tot['lost']}" + (f" ({why})" if why else ""))
        if "link_held" in tot and not a.emulate:    # the runtime paced the links (runtime/endpoint.h)
            most = max(c.get("link_wait_most_ns", 0) for c in counts.values()) / 1e6
            lines.append(f"  the nodes' links up, paced by the runtime (no emulated links): messages that waited for "
                         f"theirs {tot['link_held']}, the longest {most:.1f} ms")
        lines.append(f"  values pushed {tot['pushed']} ({tot['pushed_bytes'] / 1e6:.1f} MB), to nodes under another "
                     f"switch {tot['pushed_away']} ({tot['pushed_away_bytes'] / 1e6:.1f} MB), "
                     f"by rule L {tot['pushed_late']} ({tot['pushed_late_bytes'] / 1e6:.2f} MB, "
                     f"{tot['shown_late']} times); answered {tot['answered']} "
                     f"({tot['answered_bytes'] / 1e6:.1f} MB); checkpoints pushed {tot['checkpoints_pushed']} "
                     f"({tot['checkpoints_pushed_bytes'] / 1e6:.1f} MB), answered {tot['checkpoints_answered']}; "
                     f"KV caches given {tot['kv_caches_given']} ({tot['kv_caches_given_bytes'] / 1e6:.1f} MB)")
        kept = max((c.get("held_most", 0) for c in counts.values()), default=0)
        lines.append(f"  pulls {tot['pulls']} (at once {tot['pulls_at_once']} times; names: partial sums "
                     f"{tot['pulled_partials']}, inputs {tot['pulled_inputs']}, tokens {tot['pulled_tokens']}); "
                     f"said no {tot['said_no']}; values kept at most {kept / 1e6:.2f} MB a node")
        lines.append(f"  values put together from pieces {tot['pieces_whole']}, pieces again {tot['pieces_again']}, "
                     f"pieces that did not fit {tot['pieces_wrong']}")
        lines.append(f"  names asked about {tot['asked']}, pulled by piece {tot['pulled_pieces']}; pieces given when "
                     f"pulled by piece or asked again of a checkpoint or KV cache {tot['repaired']} "
                     f"({tot['repaired_bytes'] / 1e6:.2f} MB); rule L pushes to every taker "
                     f"{tot['pushed_late_all']}; a checkpoint's or KV cache's pieces asked {tot['bulk_asks']} times")
        lines.append(f"  asked only to say {tot['asked_say']}; pieces taken {tot['pieces_taken']}, for a value no "
                     f"longer taken {tot['pieces_not_taken']}; caught up {tot['catch_ups']} times; told of a value "
                     f"made {tot['promises_fulfilled']}; pulled as missing by what came after them "
                     f"{tot['missing_by_order']}")
    flight, flight_ok = in_flight(d, logs, counts)
    ok = ok and flight_ok
    lines += flight
    lines += step_times(counts, a.stages, a.P, a.slept)
    lines += core_lines(counts, logs, a.emulate)
    lines += device_time(counts, seen.get("took"), a.slept)
    # the shards loaded after the first (each node loads its home shard at the start), and those fetched
    started = {i: k for i, k in seen.get("started") or []}
    for i in range(a.N):
        evs = shard_events(logs[i])
        if len(evs) > 1 or started.get(i, 1) > 1:
            lines.append(f"  node {i}: " + "; ".join(
                f"{w} shard {q}" + (f" from node {f}" if f >= 0 else "") + f" in {sec:.1f} s" +
                (f" ({gib:.2f} GiB, {gib * 1073.741824 / sec:.0f} MB/s)" if gib and sec else "")
                for w, q, sec, f, gib in evs))
    if pending:     # the run ended first: it did not test what it was asked to
        ok = False
        lines.append("  faults that never happened (the requests ended first): " +
                     ", ".join(f"{what}:{i}@{t:g}" for t, what, i in pending))
    lines += ["  " + line for line in noise_lines(seen.get("noise") or [])]
    if seen.get("not_in_files"):
        lines.append("  not in the run's files (it has no seen.json): " + "; ".join(seen["not_in_files"]))
    took = seen.get("took")
    took = ("" if took is None else f" ({took:.1f} s of requests" +
            (f", from {seen['took_from']})" if seen.get("took_from") else ")"))
    lines.append(f"{'PASS' if ok else 'FAIL'}: {d}{took}")
    return ok, lines, counts


LINE = re.compile(r"^\s*([\d.]+) (?:requester|client) \d+: ", re.M)
FIRST_TOKEN = re.compile(r"^\s*([\d.]+) (?:requester|client) \d+: request \d+ token 0 ", re.M)


def took_from_requesters(d, n):
    """the requests' time from the requesters' logs (of a run from before the coordinator was in the network, the
    coordinators', whose lines said "client"): from the earliest start (its first token's time less first_ms) to the
    last line of any of them; None if they do not tell"""
    starts, ends = [], []
    for k in range(n):
        out = out_of(d, k)
        log = out.with_suffix(".log")
        text = log.read_text(errors="replace") if log.exists() else ""
        times = [float(x) for x in LINE.findall(text)]
        if times:
            ends.append(times[-1])
        m = FIRST_TOKEN.search(text)
        first_ms = summary_of(out, [])["first_ms"]
        if m and first_ms is not None:
            starts.append(float(m.group(1)) - first_ms / 1000)
    return max(ends) - min(starts) if starts and ends else None


def seen_from_files(d, a):
    """what run() saw, as far as a run directory without seen.json tells: the memory from mem.tsv, the requests'
    time from the requesters' logs, the restarts from the faults asked for (all taken as done); NOT_IN_FILES not"""
    d = Path(d)
    started = {}
    for _, what, i in a.faults:
        if what == "restart":
            started[i] = started.get(i, 1) + 1
    mem = d / "mem.tsv"
    return {"took": took_from_requesters(d, len(a.prompt)), "took_from": "the requesters' logs",
            "pending": [], "crashed": None, "oom": None, "unanswered": None,
            "started": sorted([i, k] for i, k in started.items()),
            "memory": memory_from_tsv(mem.read_text(), bool(a.emulate)) if mem.exists() else None,
            "noise": [], "not_in_files": list(NOT_IN_FILES)}


def load_seen(d):
    """seen.json of a run directory, or None"""
    p = Path(d) / "seen.json"
    return json.loads(p.read_text()) if p.exists() else None
