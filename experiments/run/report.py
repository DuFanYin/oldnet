"""A run's summary from its directory's files and what it saw (seen.json): every request's tokens against the
reference, the verdict, then the memory, what the nodes sent and pulled, a token's time, the shards fetched
and loaded, the noise. The same for a run that just ended and for --report on one that ended long ago."""
import json
import re
from pathlib import Path
from typing import NamedTuple

from emulator.host import fmt_list
from experiments.run import faults, stage_of
from experiments.run.measure import (
    budget_of,
    counts_of,
    memory_from_tsv,
    memory_lines,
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


# a request in the nodes' logs: its requester's endpoint and number ("641/1"; a run before the lanes: its number alone)
RECOMPUTED = re.compile(r"node \d+: request (\d+)(/\d+)?: shard \d+ stalled: attempt")
ASSIGNED = re.compile(r"node \d+: (?:request \d+: )?node \d+ to shard")
BEGINS = re.compile(r"^\s*([\d.]+) node (\d+): takes the coordinator's role (?:of request \d+ )?over", re.M)
# a checkpoint a node wrote into its storage (runtime/node/disk_storage.cpp): its name, its bytes and their digest
WRITTEN = re.compile(r"checkpoint (\S+) \((\d+) bytes, ([0-9a-f]{16})\) written")


def checkpoints_written(logs):
    """The checkpoints the nodes wrote, by name: the same name's (a request's, a shard's, a step's) are the same bytes
    whichever node packed them, or took them of another. Returns ok and the report's line"""
    by_name = {}
    for i, log in logs.items():
        for name, size, dig in WRITTEN.findall(log):
            by_name.setdefault(name, {}).setdefault((int(size), dig), []).append(i)
    n = sum(len(v) for kinds in by_name.values() for v in kinds.values())
    differ = {name: kinds for name, kinds in by_name.items() if len(kinds) > 1}
    line = f"  checkpoints written: {n} of {len(by_name)} names, each name's the same bytes on every node"
    if differ:
        name, kinds = sorted(differ.items())[0]
        line = (f"  checkpoints written: {n} of {len(by_name)} names, {len(differ)} DIFFERENT between nodes (first: "
                f"{name}: " + "; ".join(f"{size} bytes {dig} on node{'s' * (len(v) > 1)} {fmt_list(sorted(set(v)))}"
                                        for (size, dig), v in sorted(kinds.items())) + ")")
    return not differ, line


def coordinators_did(logs, N):
    """what the coordinators did, from the logs of the N nodes (a node that holds the role logs what it decides:
    protocol/node.h): {"recomputations": the attempts begun again, by request (from 1: requester N + k - 1's is k),
    "assigns": the nodes wished onto a shard, "on": the nodes that took the role, in the order they took it}"""
    again, assigns, began = {}, 0, []
    for text in logs.values():
        for m in RECOMPUTED.finditer(text):
            k = int(m.group(1)) - N + 1 if m.group(2) else int(m.group(1))
            again[k] = again.get(k, 0) + 1
        assigns += len(ASSIGNED.findall(text))
        began += [(float(m.group(1)), int(m.group(2))) for m in BEGINS.finditer(text)]
    return {"recomputations": again, "assigns": assigns, "on": [n for _, n in sorted(began)]}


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
    return {"same": same, "n": len(toks), "first_diff": first, "first_ms": ms[0] if ms else None, "ms": ms,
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


HELD = 0.01     # the host's lateness a run's device time bears, of each kind (device_time)
STEPS_OR_SHARD = re.compile(r"^\s*([\d.]+) node \d+: (?:counts steps((?: \w+=\d+)+)|ready on shard (\d+))\s*$", re.M)


class Still(NamedTuple):
    """The host stood still: the nodes of a stage that computed then woke late by it, all alike"""
    start: float        # between start and end, in the logs' time
    end: float
    stage: int
    s: float            # by how much, the device's seconds: the most of a node


def stood_still(logs, P):
    """When the host stood still for the nodes' computing (their padding woken late, by more than HELD of the while
    between two of a node's steps lines), and the lateness of all the other whiles against the computing in them. The
    request is at a stage at a time, and so a host that stands still is late for the nodes of that stage alone, for
    every one of them alike and for the request once: what the nodes sum to says how many they were, not how late the
    request was. The nodes write their lines each at its own time: what they have in common says closer when it was."""
    late, rest, computing = [], 0.0, 0.0
    for log in logs.values():
        stage, t0, before = -1, 0.0, (0, 0)
        for m in STEPS_OR_SHARD.finditer(log):
            if m[3]:
                stage = int(m[3]) // P
                continue
            c = {k: int(v) for k, v in (kv.split("=") for kv in m[2].split())}
            now = tuple(c.get(f"decode_{k}_ns", 0) + c.get(f"prompt_{k}_ns", 0) for k in ("late", "compute"))
            if now[1] < before[1]:      # the process started again: its counts from nothing
                before = (0, 0)
            t, s, compute = float(m[1]), (now[0] - before[0]) / 1e9, (now[1] - before[1]) / 1e9
            if s > HELD * (t - t0):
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


def held_up(still, came):
    """the tokens (request, number, both from 1) that came of a while in which the host stood still, as far as the
    nodes' lines tell when; came: [(request, start, [when each of its tokens came])], in the logs' time"""
    out = []
    for request, start, times in came:
        for n, (a, b) in enumerate(zip([start, *times], times, strict=False), 1):
            if any(x.start < b and a < x.end for x in still):
                out.append((request, n))
    return out


def device_time(counts, took, slept, still=(), rest=0.0, came=()):
    """Whether the run kept the device's time (docs/emulator.md, "The system's nodes, dilated"): the host kept up with
    each node's compute (its padding woken late) and with its network work (its loop behind its core, runtime/device.h:
    the union of the spans from when the core sent a datagram to when it left, against the requests' time; the few
    datagrams before the requests count too), both on the device's clock, each within HELD over the nodes. When the host
    stood still (still, and rest, the lateness but for these: stood_still) the tokens that came of it are later than
    the device's (came: held_up), and the others' times are the device's; when these are not most of them, or the rest
    is over HELD, the run's times are not the device's, and it is run again at a larger dilation. Nothing for a run
    whose nodes charge no core."""
    nodes = {i: c for i, c in counts.items() if "core_behind_ns" in c}
    if not nodes or not took:
        return []
    behind = {i: c["core_behind_ns"] / 1e9 / took for i, c in nodes.items()}
    worst = max(behind, key=behind.get)
    loops = sum(behind.values()) / len(behind)
    still, rest = (still, rest) if slept else ((), 0.0)
    by_request = {}
    for k, n in held_up(still, came):
        by_request.setdefault(k, []).append(n)
    late = sum(len(ns) for ns in by_request.values())
    held = rest <= HELD and loops <= HELD and 2 * late <= sum(len(times) for _, _, times in came)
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
    verdict = "NOT held" if not held else f"held but for {but}" if but else "held"
    lines.append(f"  the device's time: {verdict} (padding woken late {rest:.2%}" +
                 (" but when the host stood still" if still else "") + f", loops behind {loops:.2%}: each within "
                 f"{HELD:.0%}" + (")" if held else "; run it again at a larger --dilation)"))
    return lines


def core_lines(counts, device):
    """The device's core (the nodes' core lines, runtime/device.h): what was charged to it, the kernel's work on the
    datagrams taken in and sent and the protocol's own by the instructions its events retired; the protocol's events
    that waited for it, the datagrams held until it had sent them and those that left later than it had. Nothing for
    a run of no device."""
    nodes = [c for c in counts.values() if "core_in" in c]
    if not device or not nodes:
        return []

    def tot(k):
        return sum(c.get(k, 0) for c in nodes)

    charged = tot("core_in_ns") + tot("core_out_ns") + tot("core_work_ns")
    wait_most = max(c.get("core_wait_most_ns", 0) for c in nodes) / 1e6
    held_most = max(c.get("core_held_most_bytes", 0) for c in nodes) / 1e3
    return [f"  the device's core: {charged / 1e9:.1f} s charged (the kernel's: {tot('core_in')} datagrams in, "
            f"{tot('core_out')} out, {(tot('core_in_ns') + tot('core_out_ns')) / 1e9:.1f} s; the protocol's work "
            f"{tot('core_work_ns') / 1e9:.1f} s, {tot('core_instructions') / 1e9:.2f} G instructions); the protocol's "
            f"events that waited for it {tot('core_waited')} (the longest {wait_most:.1f} ms); datagrams held until it "
            f"had sent them {tot('core_held')} (at most {held_most:.0f} KB a node), left later than it had "
            f"{tot('core_late')} ({tot('core_late_ns') / 1e6:.1f} ms in all)"]


def let_go(left):
    """whether the nodes let go of the requests once they were done (procs.Run.let_go()), and the report's line"""
    when = f"{left['after']:.1f} s after the last was done"
    if not left["held"]:
        return True, f"  held of the requests {when}: nothing, by the {left['nodes']} nodes asked"
    return False, (f"  held of the requests {when}, and it is to be NOTHING: " +
                   "; ".join(f"node {i}: {lanes} lanes not told, {kv} KV caches, {written} checkpoints"
                             for i, lanes, kv, written in left["held"]))


def write_counts(d, counts):
    """counts.tsv: every node's last counts, a column a name, in the order the nodes wrote them"""
    names = list(dict.fromkeys(n for c in counts.values() for n in c))
    with open(Path(d) / "counts.tsv", "w") as f:
        f.write("node\t" + "\t".join(names) + "\n")
        for i, c in counts.items():
            f.write(f"{i}\t" + "\t".join(str(c.get(n, "")) for n in names) + "\n")


def report(a, d, prompts, want, seen):
    """The summary's report lines and the verdict: every request's tokens against the reference, no node
    WRONG, none ended by itself, every fault happened, each recomputation the first of its request since a fault
    (faults.judged()), nothing held of the requests once they are done (let_go()); then the memory, what the nodes sent
    and pulled, a token's time, the shards fetched and loaded, the noise. From the run directory d's files and seen
    (what run() saw, as seen.json keeps it). Returns ok, the lines and every node's counts."""
    from emulator.noise import noise_lines
    d = Path(d)
    logs = {i: node_log(d, i) for i in range(a.N)}
    wrong = [line for i in range(a.N) for line in logs[i].splitlines() if "WRONG" in line]
    crashed = seen.get("crashed") or []
    pending = [tuple(f) for f in seen.get("pending") or []]
    ok = not wrong and not crashed
    lines = []
    did = coordinators_did(logs, a.N)
    start, came = faults.requests_start(seen.get("events") or []), []
    for k in range(len(prompts)):
        s = summary_of(out_of(d, k), want[k])
        if start is not None:
            at = start + a.start.get(k, 0)
            came.append((k + 1, at, [at + ms / 1e3 for ms in s["ms"]]))
        if s["recomputations"] is None:
            s["recomputations"] = did["recomputations"].get(k + 1, 0)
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
                     f"token {s['pause_at']}); recomputations {s['recomputations']}" +
                     (f", shards assigned {s['assigns']}" if s["assigns"] is not None else ""))
    judged, once = faults.judged(faults.recomputations(logs, faults.happened(seen.get("events") or [])))
    ok = ok and once
    lines += judged
    if seen.get("left") and not a.stops:
        gone, line = let_go(seen["left"])
        ok = ok and gone
        lines.append(line)
    if did["on"]:
        lines.append(f"  the coordinator's role: taken by node{'s' * (len(did['on']) > 1)} "
                     f"{', '.join(map(str, did['on']))}; shards assigned {did['assigns']}")
    lines.append(f"  nodes' WRONG lines: {len(wrong)}" + (f" (first: {wrong[0]})" if wrong else ""))
    same, line = checkpoints_written(logs)
    ok = ok and same
    lines.append(line)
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
        full = f" ({tot['lost_at_buffer']} with no room in the send buffer)" if tot["lost_at_buffer"] else ""
        lines.append(f"  sent, all nodes: {tot['out_bytes'] / 1e6:.1f} MB in {tot['out_udp']} datagrams, dropped going "
                     f"out {tot['lost']}{full}")
        # the protocol's own (protocol/node.h, Node::Counts): a piece unused is one of a value the node held or no
        # longer asked (a copy, or one that crossed a later answer)
        lines.append(f"  the protocol, all nodes: datagrams in {tot['datagrams_in']}, out {tot['datagrams_out']} "
                     f"({tot['bytes_out'] / 1e6:.1f} MB); pieces in {tot['pieces_in']}, unused {tot['pieces_unused']}")
    lines += step_times(counts, a.stages, a.P, a.slept)
    lines += core_lines(counts, a.emulate)
    lines += device_time(counts, seen.get("took"), a.slept, *stood_still(logs, a.P), came)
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
                     ", ".join(f"{what}:{a.cuts[i].said if what in faults.CUT else i}@{t:g}" for t, what, i in pending))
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
        if what in ("restart", "wipe"):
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
