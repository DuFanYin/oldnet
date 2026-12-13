"""A run's summary from its directory's files and what it saw (seen.json): every request's tokens against the
reference, the verdict, then the memory, what the nodes sent and pulled, a token's time, the shards fetched
and loaded, the noise. The same for a run that just ended and for --report on one that ended long ago."""
import json
import re
from pathlib import Path

from emulator.stats import fmt_list
from experiments.run import stage_of
from experiments.run.measure import (
    COUNT_NAMES,
    budget_of,
    counts_of,
    in_flight_of,
    memory_from_tsv,
    memory_lines,
    node_in_flight,
    shard_events,
)

NAMES = [n for kind in ("net", "protocol", "times") for n in COUNT_NAMES[kind]]
NOT_IN_FILES = ("how the nodes ended (by themselves, killed for memory)", "the cgroups' peaks and stalls",
                "faults that never happened", "whether every node wrote its counts when asked at the end",
                "the CPU others used (noise)")


def node_log(d, i):
    p = Path(d) / f"node{i}.log"
    return p.read_text(errors="replace") if p.exists() else ""


def summary_of(out_path, want):
    """a client's result: its tokens against the reference, when they came"""
    text = out_path.read_text() if out_path.exists() else ""
    lines = dict(line.split(" ", 1) for line in text.splitlines() if " " in line)
    toks = [int(x) for x in lines.get("tokens", "").split()]
    ms = [float(x) for x in lines.get("ms", "").split()]
    rest = lines.get("recomputations", "0 assigns 0").split()
    same = toks == want
    first = next((k for k in range(min(len(toks), len(want))) if toks[k] != want[k]), None)
    gaps = [b - a for a, b in zip(ms, ms[1:], strict=False)]
    longest = max(range(len(gaps)), key=lambda k: gaps[k]) if gaps else None
    return {"same": same, "n": len(toks), "first_diff": first, "first_ms": ms[0] if ms else None,
            "rate": (len(ms) - 1) / ((ms[-1] - ms[0]) / 1000) if len(ms) > 1 and ms[-1] > ms[0] else 0,
            "pause_ms": max(gaps) if gaps else 0, "pause_at": longest + 1 if longest is not None else None,
            "recomputations": int(rest[0]), "assigns": int(rest[2])}


def step_times(counts, stages, P, slept):
    """where a step's time goes (the nodes' times lines): each stage's nodes averaged (by their home
    shard's stage), summed over the stages, as the first phase's analysis.analyze did; per token. With the
    padding slept, how late the nodes woke from it against their computing time."""
    out = []
    for kind, steps, per in (("decode", "decode_steps", "decode_steps"), ("prompt", "prompt_steps", "prompt_tokens")):
        comp = allreduce = cpu = 0.0
        n_stages = 0
        for g in range(stages):
            ns = [c for i, c in counts.items() if stage_of(i, stages, P) == g and c.get(steps)]
            if ns:
                n_stages += 1
                comp += sum(c[f"{kind}_compute_s"] / c[per] for c in ns) / len(ns)
                allreduce += sum(c[f"{kind}_allreduce_s"] / c[per] for c in ns) / len(ns)
                cpu += sum(c[f"{kind}_cpu_s"] / c[per] for c in ns) / len(ns)
        if n_stages:
            out.append(f"  a {kind} token's time, each stage's nodes averaged, summed over {n_stages} stages: "
                       f"computing {comp:.2f} s, at all-reduces {allreduce:.2f} s, then for the CPU (another "
                       f"request's step on it) {cpu:.2f} s (the rest of the token's time: between steps)")
    late = {i: c["late_s"] / (c["decode_compute_s"] + c["prompt_compute_s"]) for i, c in counts.items()
            if c.get("late_s") is not None and c.get("decode_compute_s", 0) + c.get("prompt_compute_s", 0) > 0}
    if slept and late:
        comp = sum(c["decode_compute_s"] + c["prompt_compute_s"] for c in counts.values() if "late_s" in c)
        total = sum(c.get("late_s", 0) for c in counts.values())
        worst = max(late, key=late.get)
        out.append(f"  padding slept, woken after the work was due: {total:.2f} s of {comp:.1f} s computing "
                   f"({total / comp:.2%}); the most a node {late[worst]:.2%} (node {worst}); nodes over 1%: "
                   f"{sum(1 for v in late.values() if v > 0.01)}")
    return out


def in_flight(d, logs, counts):
    """what the nodes took in flight against the budget's (budget.txt, runtime/budget.h): every node's budget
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
    """counts.tsv: every node's last counts"""
    with open(Path(d) / "counts.tsv", "w") as f:
        f.write("node\t" + "\t".join(NAMES) + "\n")
        for i, c in counts.items():
            f.write(f"{i}\t" + "\t".join(str(c.get(n, "")) for n in NAMES) + "\n")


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
    for k in range(len(prompts)):
        s = summary_of(d / f"client{k}.out", want[k])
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
                     f"token {s['pause_at']}); recomputations {s['recomputations']}, shards assigned {s['assigns']}")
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
    tot = {n: sum(c.get(n, 0) for c in counts.values()) for n in NAMES}
    lines.append(f"  sent, all nodes: {tot['out_bytes'] / 1e6:.1f} MB ({tot['out_tcp']} tcp, {tot['out_udp']} udp, "
                 f"{tot['out_mc']} multicast), dropped going out {tot['dropped']}")
    away = (f", to nodes under another switch {tot['pushed_away']} ({tot['pushed_away_bytes'] / 1e6:.1f} MB)"
            if any("pushed_away" in c for c in counts.values()) else "")     # nodes that count them
    lines.append(f"  values pushed {tot['pushed']} ({tot['pushed_bytes'] / 1e6:.1f} MB){away}, "
                 f"by rule L {tot['pushed_rule_l']} ({tot['pushed_rule_l_bytes'] / 1e6:.2f} MB, "
                 f"{tot['rule_l_times']} times); answered {tot['answered']} "
                 f"({tot['answered_bytes'] / 1e6:.1f} MB); checkpoints pushed {tot['checkpoints_pushed']} "
                 f"({tot['checkpoints_pushed_bytes'] / 1e6:.1f} MB), answered {tot['checkpoints_answered']}"
                 + (f"; states given {tot['states_given']} ({tot['states_given_bytes'] / 1e6:.1f} MB)"
                    if any("states_given" in c for c in counts.values()) else ""))
    kept = max((c.get("values_kept_most", 0) for c in counts.values()), default=0)
    lines.append(f"  pulls {tot['pulls']} (at once {tot['pulls_at_once']} times; names: partial sums "
                 f"{tot['pulled_partials']}, inputs {tot['pulled_inputs']}, tokens {tot['pulled_tokens']}); said no "
                 f"{tot['said_no']}; values kept at most {kept / 1e6:.2f} MB a node")
    if any("pieces_whole" in c for c in counts.values()):     # nodes that count them (multicast messages in pieces)
        lines.append(f"  multicast messages in pieces put together {tot['pieces_whole']}, given up "
                     f"{tot['pieces_given_up']}, pieces that did not fit {tot['pieces_wrong']}")
    if any("values_whole" in c for c in counts.values()):     # (values in pieces of a datagram)
        lines.append(f"  values put together from pieces {tot['values_whole']}, pieces again {tot['pieces_again']}, "
                     f"pieces that did not fit {tot['pieces_wrong']}")
    if any("asked" in c for c in counts.values()):
        bulk = (f"; a checkpoint's or state's pieces asked {tot['bulk_asks']} times"
                if any("bulk_asks" in c for c in counts.values()) else "")
        lines.append(f"  names asked about {tot['asked']}, pulled by piece {tot['pulled_pieces']}; pieces given when "
                     f"pulled by piece {'or asked again of a checkpoint or state ' if bulk else ''}{tot['repaired']} "
                     f"({tot['repaired_bytes'] / 1e6:.2f} MB); rule L pushes to every taker {tot['pushed_rule_l_all']}"
                     f"{bulk}")
    if any("lost_by_order" in c for c in counts.values()):
        lines.append(f"  asked only to say {tot['asked_say']}; pieces taken {tot['pieces_taken']}, for a value no "
                     f"longer taken {tot['pieces_not_taken']}; caught up {tot['caught_behind']} times; told of a value "
                     f"made {tot['promises_kept']}; pulled as lost by what came after them {tot['lost_by_order']}")
    flight, flight_ok = in_flight(d, logs, counts)
    ok = ok and flight_ok
    lines += flight
    lines += step_times(counts, a.stages, a.P, a.slept)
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


CLIENT_LINE = re.compile(r"^\s*([\d.]+) client \d+: ", re.M)
FIRST_TOKEN = re.compile(r"^\s*([\d.]+) client \d+: request \d+ token 0 ", re.M)


def took_from_clients(d, n):
    """the requests' time from the clients' logs: from the earliest start (its first token's time less
    first_ms) to the last line of any client's log; None if they do not tell"""
    starts, ends = [], []
    for k in range(n):
        log = Path(d) / f"client{k}.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        times = [float(x) for x in CLIENT_LINE.findall(text)]
        if times:
            ends.append(times[-1])
        m = FIRST_TOKEN.search(text)
        first_ms = summary_of(Path(d) / f"client{k}.out", [])["first_ms"]
        if m and first_ms is not None:
            starts.append(float(m.group(1)) - first_ms / 1000)
    return max(ends) - min(starts) if starts and ends else None


def seen_from_files(d, a):
    """what run() saw, as far as a run directory without seen.json tells: the memory from mem.tsv, the requests'
    time from the clients' logs, the restarts from the faults asked for (all taken as done); NOT_IN_FILES not"""
    d = Path(d)
    started = {}
    for _, what, i in a.faults:
        if what == "restart":
            started[i] = started.get(i, 1) + 1
    mem = d / "mem.tsv"
    return {"took": took_from_clients(d, len(a.prompt)), "took_from": "the clients' logs",
            "pending": [], "crashed": None, "oom": None, "unanswered": None,
            "started": sorted([i, k] for i, k in started.items()),
            "memory": memory_from_tsv(mem.read_text(), bool(a.emulate)) if mem.exists() else None,
            "noise": [], "not_in_files": list(NOT_IN_FILES)}


def load_seen(d):
    """seen.json of a run directory, or None"""
    p = Path(d) / "seen.json"
    return json.loads(p.read_text()) if p.exists() else None
