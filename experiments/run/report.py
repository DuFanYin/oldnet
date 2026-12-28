"""A run's summary from its directory's files and what it saw (seen.json): every request's tokens against the
reference, the verdict, then the memory, what the nodes sent and pulled, a token's time, the shards loaded, the noise.
What the processes wrote for a program is read by common.line, the one reader of their lines. The same for a run
that just ended and for --report on one that ended before."""
import json
from pathlib import Path
from typing import NamedTuple

from common import line
from emulator.host import fmt_list
from emulator.noise import noise_lines
from experiments.run import faults, stage_of
from experiments.run.measure import budget_of, counts_of, memory_lines, shards_loaded


def lines_of(path):
    """the Lines (common.line) of a process's log; none when it is not there"""
    path = Path(path)
    return line.read_all(path.read_text(errors="replace")) if path.exists() else []


def summary_of(d, k, want):
    """request k's result: its tokens (its requester's out file) against the reference, and when they came, by its
    requester's events (requester<k>.log: request, as it starts to ask; token, one each): start and came in the logs'
    time, ms since the start"""
    d = Path(d)
    out = d / f"requester{k}.out"
    toks = [int(x) for x in out.read_text().split()[1:]] if out.exists() else []
    events = lines_of(d / f"requester{k}.log")
    start = next((x.time for x in events if x.kind == "request"), None)
    came = [x.time for x in events if x.kind == "token"] if start is not None else []
    ms = [(t - start) * 1e3 for t in came]
    same = toks == want
    first = next((k for k in range(min(len(toks), len(want))) if toks[k] != want[k]), None)
    gaps = [b - a for a, b in zip(ms, ms[1:], strict=False)]
    longest = max(range(len(gaps)), key=lambda k: gaps[k]) if gaps else None
    return {"same": same, "n": len(toks), "first_diff": first, "first_ms": ms[0] if ms else None, "ms": ms,
            "start": start, "came": came,
            "rate": (len(ms) - 1) / ((ms[-1] - ms[0]) / 1000) if len(ms) > 1 and ms[-1] > ms[0] else 0,
            "pause_ms": max(gaps) if gaps else 0, "pause_at": longest + 1 if longest is not None else None}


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
    late, total, comp = padding_late(counts)
    if slept and late:
        worst = max(late, key=late.get)
        out.append(f"  padding slept, woken after the work was due: {total:.2f} s of {comp:.1f} s computing "
                   f"({total / comp:.2%}); the most a node {late[worst]:.2%} (node {worst}); nodes over 1%: "
                   f"{sum(1 for v in late.values() if v > 0.01)}")
    return out


def padding_late(counts):
    """the padding woken after the work was due against the computing, decode's and the prompt's: by node (of those
    that computed), and over all the nodes, s late and s computing"""
    def both(c, what):     # decode's and the prompt's, s
        return (c.get(f"decode_{what}", 0) + c.get(f"prompt_{what}", 0)) / 1e9

    late = {i: both(c, "late_ns") / both(c, "compute_ns") for i, c in counts.items() if both(c, "compute_ns") > 0}
    return (late, sum(both(c, "late_ns") for c in counts.values()),
            sum(both(c, "compute_ns") for c in counts.values()))


MAX_LATE_SHARE = 0.01     # the host's lateness a run's device time bears, of each kind (device_time)


class Still(NamedTuple):
    """The host stood still: the nodes of a stage that computed then woke late by it, all alike"""
    start: float        # between start and end, in the logs' time
    end: float
    stage: int
    s: float            # by how much, the device's seconds: the most of a node


def stood_still(logs, P):
    """When the host stood still for the nodes' computing (their padding woken late, by more than MAX_LATE_SHARE of the
    while between two of a node's steps lines; logs: each node's Lines, of which its `ready` events say the stage it is
    at), and the lateness of all the other whiles against the computing in them. The
    request is at a stage at a time, and so a host that stands still is late for the nodes of that stage alone, for
    every one of them alike and for the request once: what the nodes sum to says how many they were, not how late the
    request was. The nodes write their lines each at its own time: what they have in common says closer when it was."""
    late, rest, computing = [], 0.0, 0.0
    for lines in logs.values():
        stage, t0, before = -1, 0.0, (0, 0)
        for x in lines:
            if x.kind == "ready":
                stage = x.values["shard"] // P
            if x.kind != "counts steps":
                continue
            c = x.values
            now = tuple(c.get(f"decode_{k}_ns", 0) + c.get(f"prompt_{k}_ns", 0) for k in ("late", "compute"))
            if now[1] < before[1]:      # the process restarted: its counts from nothing
                before = (0, 0)
            t, s, compute = x.time, (now[0] - before[0]) / 1e9, (now[1] - before[1]) / 1e9
            if s > MAX_LATE_SHARE * (t - t0):
                late.append(Still(t0, t, stage, s))
            else:
                rest, computing = rest + s, computing + compute
            t0, before = t, now
    found = []
    for x in sorted(late, key=lambda x: (x.stage, x.start)):
        at = found[-1] if found else None
        if at and at.stage == x.stage and min(at.end, x.end) - max(at.start, x.start) > (x.end - x.start) / 2:
            found[-1] = Still(max(at.start, x.start), min(at.end, x.end), x.stage, max(at.s, x.s))
        else:
            found.append(x)
    return sorted(found), rest / computing if computing else 0.0


def find_delayed_tokens(still, came):
    """the tokens (request, number, both from 1) that came of a while in which the host stood still, as far as the
    nodes' lines tell when; came: [(request, start, [when each of its tokens came])], in the logs' time"""
    out = []
    for request, start, times in came:
        for n, (a, b) in enumerate(zip([start, *times], times, strict=False), 1):
            if any(x.start < b and a < x.end for x in still):
                out.append((request, n))
    return out


def device_time(counts, took, slept, still=(), rest=0.0, came=()):
    """Whether the run kept the device's time: the host kept up with each node's compute (its padding woken late) and
    with its network work (its loop behind its core: the union of the spans from when the core sent a datagram to when
    it left, against the requests' time; the few datagrams before the requests count too), both on the device's clock,
    each within MAX_LATE_SHARE over the nodes. When the host stood still (still, and rest, the lateness but for these:
    stood_still) the tokens that came of it are later than the device's (came: find_delayed_tokens), and the others'
    times are the device's; when these are not most of them, or the rest is over MAX_LATE_SHARE, the run's times are not
    the device's, and it is run again at a larger dilation. Nothing for a run whose nodes charge no core."""
    nodes = {i: c for i, c in counts.items() if "core_behind_ns" in c}
    if not nodes or not took:
        return []
    behind = {i: c["core_behind_ns"] / 1e9 / took for i, c in nodes.items()}
    worst = max(behind, key=behind.get)
    loops = sum(behind.values()) / len(behind)
    still, rest = (still, rest) if slept else ((), 0.0)
    by_request = {}
    for k, n in find_delayed_tokens(still, came):
        by_request.setdefault(k, []).append(n)
    late = sum(len(ns) for ns in by_request.values())
    is_on_time = (rest <= MAX_LATE_SHARE and loops <= MAX_LATE_SHARE and
                  2 * late <= sum(len(times) for _, _, times in came))
    lines = []
    if still:
        most = sorted(still, key=lambda x: -x.s)[:6]
        lines.append(f"  the host stood still for the nodes that computed: {sum(x.s for x in still):.2f} s in all, "
                     f"{len(still)} times" + (f", the {len(most)} longest" if len(most) < len(still) else "") + ": " +
                     ", ".join(f"{x.s:.2f} s at stage {x.stage} between {x.start:.0f} and {x.end:.0f} s in the logs"
                               for x in sorted(most)))
    lines.append(f"  the loops behind the device's core: {loops:.2%} of the {took:.1f} s of requests a node on "
                 f"average; the most a node {behind[worst]:.2%} (node {worst}); nodes over 1%: "
                 f"{sum(1 for v in behind.values() if v > 0.01)}")
    but = "; ".join(f"tokens {fmt_list(ns)} of request {k}" for k, ns in by_request.items())
    verdict = "NOT held" if not is_on_time else f"held but for {but}" if but else "held"
    lines.append(f"  the device's time: {verdict} (padding woken late {rest:.2%}" +
                 (" but when the host stood still" if still else "") + f", loops behind {loops:.2%}: each within "
                 f"{MAX_LATE_SHARE:.0%}" + (")" if is_on_time else "; run it again at a larger --dilation)"))
    return lines


def core_lines(counts, device):
    """The device's core (the nodes' `counts core` lines): what was charged to it, the kernel's work on the
    datagrams taken in and sent and the protocol's own by the instructions its events retired; the protocol's events
    that waited for it, the datagrams that waited until it had sent them and those that left later than it had. Nothing
    for a run of no device."""
    nodes = [c for c in counts.values() if "core_in" in c]
    if not device or not nodes:
        return []

    def tot(k):
        return sum(c.get(k, 0) for c in nodes)

    charged = tot("core_in_ns") + tot("core_out_ns") + tot("core_work_ns")
    max_wait_ms = max(c.get("core_wait_most_ns", 0) for c in nodes) / 1e6
    max_held_kb = max(c.get("core_held_most_bytes", 0) for c in nodes) / 1e3
    return [f"  the device's core: {charged / 1e9:.1f} s charged (the kernel's: {tot('core_in')} datagrams in, "
            f"{tot('core_out')} out, {(tot('core_in_ns') + tot('core_out_ns')) / 1e9:.1f} s; the protocol's work "
            f"{tot('core_work_ns') / 1e9:.1f} s, {tot('core_instructions') / 1e9:.2f} G instructions); the protocol's "
            f"events that waited for it {tot('core_waited')} (the longest {max_wait_ms:.1f} ms); datagrams held until "
            f"it had sent them {tot('core_held')} (at most {max_held_kb:.0f} KB a node), left later than it had "
            f"{tot('core_late')} ({tot('core_late_ns') / 1e6:.1f} ms in all)"]


def describe_release(left):
    """whether the nodes let go of the requests once they were done (procs.Run.wait_for_release()), and the report's
    line"""
    when = f"{left['after']:.1f} s after the last was done"
    if not left["held"]:
        return True, f"  held of the requests {when}: nothing, by the {left['nodes']} nodes asked"
    return False, (f"  held of the requests {when}, and it is to be NOTHING: " +
                   "; ".join(f"node {i}: {told} requests not told done, {kv} KV caches"
                             for i, told, kv in left["held"]))


def write_counts(d, counts):
    """counts.tsv: every node's last counts, a column a name, in the order the nodes wrote them"""
    names = list(dict.fromkeys(n for c in counts.values() for n in c))
    with open(Path(d) / "counts.tsv", "w") as f:
        f.write("node\t" + "\t".join(names) + "\n")
        for i, c in counts.items():
            f.write(f"{i}\t" + "\t".join(str(c.get(n, "")) for n in names) + "\n")


def network_lines(n):
    """what the run's probe ends saw of the emulated network (experiments/run/readings.py; n: its summary)"""
    if not n:
        return []
    if not n["received"]:
        return [f"  network readings: {n['ends']} probe ends received nothing"]
    late, slow = n["oneway_most"], n["wait_most"]
    return [f"  network readings: {n['ends']} probe ends, one on each thread with nodes, on links like the nodes', a "
            f"datagram each {n['every_s']:g} s of the host's clock; {n['received']} received, in {n['silent']} of "
            f"{n['seconds']} of an end's seconds none",
            f"    one way to the kernel's receive: {n['oneway_ms']:.3f} ms on average (the link gives "
            f"{n['expected_ms']:.3f}), at most {late['ms']:.3f} ms (at {late['at']:.1f} s in the logs, to CPU "
            f"{late['cpu']})",
            f"    from there to the probe's own receive (its wait for its thread, the host's clock): "
            f"{n['wait_us']:.0f} us on average, at most {slow['ms']:.3f} ms (at {slow['at']:.1f} s, CPU {slow['cpu']})",
            "    a second at a time in probe<k>.log and softirqs.tsv (probes.tsv: the ends)"]


def report(a, d, prompts, want, seen):
    """The summary's report lines and the verdict: every request's tokens against the reference, no check failed
    at a node (its event `wrong`), none ended by itself, every fault happened, nothing held of the requests once they
    are done (describe_release()); then the memory, what the nodes sent and pulled, a token's time, the shards loaded,
    the noise. From the run directory d's files and seen (what run() saw, as seen.json keeps it). Returns ok, the lines
    and every node's counts."""
    d = Path(d)
    logs = {i: lines_of(d / f"node{i}.log") for i in range(a.N)}
    wrong = [(i, x) for i in range(a.N) for x in logs[i] if x.kind == "wrong"]
    crashed = seen.get("crashed") or []
    pending = [tuple(f) for f in seen.get("pending") or []]
    ok = not wrong and not crashed
    lines = []
    # a node that left its shard for another (was -1: the shard it starts on)
    assigns = sum(1 for xs in logs.values() for x in xs if x.kind == "assigned" and x.values["was"] >= 0)
    came = []
    for k in range(len(prompts)):
        s = summary_of(d, k, want[k])
        if s["start"] is not None:
            came.append((k + 1, s["start"], s["came"]))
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
                     f"token {s['pause_at']})")
    if seen.get("left") and not a.stops:
        is_released, said = describe_release(seen["left"])
        ok = ok and is_released
        lines.append(said)
    if assigns:
        lines.append(f"  shards assigned {assigns}")
    lines.append(f"  checks that failed at the nodes: {len(wrong)}" +
                 (f" (first: node {wrong[0][0]} at {wrong[0][1].time:.3f} s: {wrong[0][1].values['text']})"
                  if wrong else ""))
    if crashed:
        lines.append(f"  nodes that ended by themselves: {crashed} (see their logs)")
    if seen.get("oom"):
        lines.append(f"  nodes killed for memory (their cgroup's oom_kill): {seen['oom']}")
    if seen.get("container_oom"):
        ok = False
        lines.append(f"  the container itself was out of memory {seen['container_oom']} time(s) while the run went "
                     f"(its own limit, shared with what else runs in it): the kernel kills the run's processes "
                     f"first, and what the run measured does not count")
    if seen.get("tasks"):
        lines.append(f"  a node's processes and threads at once: at most {seen['tasks']} (its cgroup's pids.peak)")
    lines += network_lines(seen.get("network"))
    if seen.get("unanswered"):
        lines.append(f"  nodes that did not write their counts when asked at the end (theirs below are older): "
                     f"{fmt_list(seen['unanswered'])}")
    if seen.get("memory"):
        budget = budget_of((d / "budget.txt").read_text()) if (d / "budget.txt").exists() else None
        lines += memory_lines(seen["memory"], a.stages, a.P, budget)
    # what the nodes sent and pulled (their last counts lines), and the shards loaded during the run
    counts = {i: counts_of(logs[i]) for i in range(a.N)}
    # summed over the nodes, by the names they wrote: a name no node wrote fails the report (named once, in C++)
    tot = {}
    for c in counts.values():
        for n, v in c.items():
            tot[n] = tot.get(n, 0) + v
    if not tot:
        lines.append("  no node wrote its counts")
    else:
        full = f" ({tot['lost_at_buffer']} with no room in the send buffer)" if tot["lost_at_buffer"] else ""
        lines.append(f"  sent, all nodes: {tot['out_bytes'] / 1e6:.1f} MB in {tot['out_udp']} datagrams, dropped going "
                     f"out {tot['lost']}{full}")
        # the protocol's own (protocol/node/node.h, Node::Counts): a piece unused is one of a value the node held or no
        # longer asked (a copy, or one that crossed a later answer)
        lines.append(f"  the protocol, all nodes: datagrams in {tot['datagrams_in']}, out {tot['datagrams_out']} "
                     f"({tot['bytes_out'] / 1e6:.1f} MB); pieces in {tot['pieces_in']}, unused {tot['pieces_unused']}")
    lines += step_times(counts, a.stages, a.P, a.slept)
    lines += core_lines(counts, a.emulate)
    lines += device_time(counts, seen.get("took"), a.slept, *stood_still(logs, a.P), came)
    # the shards loaded after the first (each node loads its home shard at the start)
    started = {i: k for i, k in seen.get("started") or []}
    for i in range(a.N):
        loads = shards_loaded(logs[i])
        if len(loads) > 1 or started.get(i, 1) > 1:
            lines.append(f"  node {i}: " + "; ".join(
                f"loaded shard {q} in {sec:.1f} s" +
                (f" ({gib:.2f} GiB, {gib * 1073.741824 / sec:.0f} MB/s)" if gib and sec else "")
                for q, sec, gib in loads))
    if pending:     # the run ended first: it did not test what it was asked to
        ok = False
        lines.append("  faults that never happened (the requests ended first): " +
                     ", ".join(f"{what}:{a.cuts[i].given if what in faults.CUT else i}@{t:g}"
                               for t, what, i in pending))
    lines += ["  " + said for said in noise_lines(seen.get("noise") or [])]
    took = "" if seen.get("took") is None else f" ({seen['took']:.1f} s of requests)"
    lines.append(f"{'PASS' if ok else 'FAIL'}: {d}{took}")
    return ok, lines, counts


def load_seen(d):
    """seen.json of a run directory; None when it has none, or one from before the run said what it is as an event
    (`events` then held the lines it printed): this program does not read such a run"""
    p = Path(d) / "seen.json"
    seen = json.loads(p.read_text()) if p.exists() else {}
    first = (seen.get("events") or [None])[0]
    said = isinstance(first, dict) and first.get("e") == "run" and first.get("version") == line.VERSION
    return seen if said else None
