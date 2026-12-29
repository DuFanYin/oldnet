"""A run's summary from its directory's files and what it saw (seen.py): every request's tokens against the reference,
then the memory, what the nodes sent and pulled, a token's time, the shards loaded, the noise, and last the verdict,
which is the record's (experiments/record/verdict.py). The same for a run that just ended and for --report on one that
ended before."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from common import line
from common.budget import stage_bytes_of
from common.ranges import fmt_list
from emulator.measure.noise import noise_lines
from experiments import record
from experiments.record import verdict
from experiments.run import faults, stage_of
from experiments.run.logs import counts_of, lines_of, shards_loaded
from experiments.run.memory import memory_lines
from experiments.run.seen import Seen

Counts = dict[int, dict[str, int]]  # by node: its last counts, by name (logs.counts_of)
# a request (from 1), when it started, when each of its tokens came (s in the logs)
Came = tuple[int, float, list[float]]
MAX_LATE_SHARE = 0.01  # the host's lateness a run's device time bears, of each kind (device_time)


@dataclass(frozen=True)
class RequestSummary:
    """A request's result: whether its tokens are the reference's, how many came, the first that is another; when it
    started and when each token came (s in the logs), the first one's ms since the start; tokens a second after it; the
    longest pause, and the token it was before"""

    same: bool
    count: int
    first_diff: int | None
    start: float | None
    came: list[float]
    first_ms: float | None
    rate: float
    pause_ms: float
    pause_at: int | None


def summary_of(d: Path, k: int, want: list[int]) -> RequestSummary:
    """request k's: its tokens and when they came are its requester's events (requester<k>.log: request, as it
    starts to ask; token, one each, with the token)"""
    events = lines_of(d / f"requester{k}.log")
    tokens = [x.values["value"] for x in events if x.kind == "token" and "value" in x.values]
    start = next((x.time for x in events if x.kind == "request"), None)
    came = [x.time for x in events if x.kind == "token"] if start is not None else []
    ms = [(t - start) * 1e3 for t in came] if start is not None else []
    gaps = [b - a for a, b in zip(ms, ms[1:], strict=False)]
    longest = max(range(len(gaps)), key=lambda k: gaps[k]) if gaps else None
    return RequestSummary(
        same=tokens == want,
        count=len(tokens),
        first_diff=next((i for i, (a, b) in enumerate(zip(tokens, want, strict=False)) if a != b), None),
        start=start,
        came=came,
        first_ms=ms[0] if ms else None,
        rate=(len(ms) - 1) / ((ms[-1] - ms[0]) / 1000) if len(ms) > 1 and ms[-1] > ms[0] else 0,
        pause_ms=max(gaps) if gaps else 0,
        pause_at=longest + 1 if longest is not None else None,
    )


def step_times(counts: Counts, stages: int, P: int) -> list[str]:
    """where a step's time goes (the nodes' steps lines): each stage's nodes averaged (by their home
    shard's stage), summed over the stages; per token. And how late the nodes woke from their padding, against
    their computing time."""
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
            out.append(
                f"  a {kind} token's time, each stage's nodes averaged, summed over {n_stages} stages: "
                f"computing {comp:.2f} s, at all-reduces {allreduce:.2f} s, then for the CPU (another "
                f"request's step on it) {cpu:.2f} s (the rest of the token's time: between steps)"
            )
    late, total, comp = padding_late(counts)
    if late:
        worst = max(late, key=lambda i: late[i])
        out.append(
            f"  padding slept, woken after the work was due: {total:.2f} s of {comp:.1f} s computing "
            f"({total / comp:.2%}); the most a node {late[worst]:.2%} (node {worst}); nodes over 1%: "
            f"{sum(1 for v in late.values() if v > 0.01)}"
        )
    return out


def padding_late(counts: Counts) -> tuple[dict[int, float], float, float]:
    """the padding woken after the work was due against the computing, decode's and the prompt's: by node (of those
    that computed), and over all the nodes, s late and s computing"""

    def both(c: dict[str, int], what: str) -> float:  # decode's and the prompt's, s
        return (c.get(f"decode_{what}", 0) + c.get(f"prompt_{what}", 0)) / 1e9

    late = {i: both(c, "late_ns") / both(c, "compute_ns") for i, c in counts.items() if both(c, "compute_ns") > 0}
    return (late, sum(both(c, "late_ns") for c in counts.values()), sum(both(c, "compute_ns") for c in counts.values()))


class Still(NamedTuple):
    """The host stood still: the nodes of a stage that computed then woke late by it, all alike"""

    start: float  # between start and end, in the logs' time
    end: float
    stage: int
    s: float  # by how much, the device's seconds: the most of a node


def stood_still(logs: dict[int, list[line.Line]], P: int) -> tuple[list[Still], float]:
    """When the host stood still for the nodes' computing: a node's padding woken late by more than MAX_LATE_SHARE of
    the time between two of its steps lines; and the lateness of all the other times against the computing in them. The
    request is at one stage at a time, so the nodes of a stage that are late at once are one standstill, which made the
    request late once: when is what their lines have in common, and by how much the most of a node. logs: each node's
    Lines."""
    late: list[Still] = []
    rest = computing = 0.0
    for lines in logs.values():
        stage, t0, before = -1, 0.0, (0, 0)
        for x in lines:
            if x.kind == "ready":
                stage = x.values["shard"] // P
            if x.kind != "counts steps":
                continue
            c = x.values
            now = tuple(c.get(f"decode_{k}_ns", 0) + c.get(f"prompt_{k}_ns", 0) for k in ("late", "compute"))
            if now[1] < before[1]:  # the process restarted: its counts from nothing
                before = (0, 0)
            t, s, compute = x.time, (now[0] - before[0]) / 1e9, (now[1] - before[1]) / 1e9
            if s > MAX_LATE_SHARE * (t - t0):
                late.append(Still(t0, t, stage, s))
            else:
                rest, computing = rest + s, computing + compute
            t0, before = t, now
    found: list[Still] = []
    for one in sorted(late, key=lambda one: (one.stage, one.start)):
        at = found[-1] if found else None
        if at and at.stage == one.stage and min(at.end, one.end) - max(at.start, one.start) > (one.end - one.start) / 2:
            found[-1] = Still(max(at.start, one.start), min(at.end, one.end), one.stage, max(at.s, one.s))
        else:
            found.append(one)
    return sorted(found), rest / computing if computing else 0.0


def find_delayed_tokens(still: Sequence[Still], came: Sequence[Came]) -> list[tuple[int, int]]:
    """the tokens (request, number, both from 1) that came of a while in which the host stood still, as far as the
    nodes' lines tell when"""
    out = []
    for request, start, times in came:
        for n, (a, b) in enumerate(zip([start, *times], times, strict=False), 1):
            if any(x.start < b and a < x.end for x in still):
                out.append((request, n))
    return out


def device_time(
    counts: Counts, took: float, still: Sequence[Still] = (), rest: float = 0.0, came: Sequence[Came] = ()
) -> list[str]:
    """Whether the run kept the device's time, as lines: over the nodes, the padding woken late (rest) and the loops
    behind the device's core are each within MAX_LATE_SHARE. took: the requests' time, s. still: when the host stood
    still, which rest leaves out (stood_still); the tokens that came then (came: find_delayed_tokens) are late, and must
    be no more than half of them. A run that did not keep it is run again at a larger dilation. Nothing for a run whose
    nodes charge no core."""
    nodes = {i: c for i, c in counts.items() if "core_behind_ns" in c}
    if not nodes or not took:
        return []
    behind = {i: c["core_behind_ns"] / 1e9 / took for i, c in nodes.items()}
    worst = max(behind, key=lambda i: behind[i])
    loops = sum(behind.values()) / len(behind)
    by_request: dict[int, list[int]] = {}
    for k, n in find_delayed_tokens(still, came):
        by_request.setdefault(k, []).append(n)
    late = sum(len(ns) for ns in by_request.values())
    is_on_time = (
        rest <= MAX_LATE_SHARE and loops <= MAX_LATE_SHARE and 2 * late <= sum(len(times) for _, _, times in came)
    )
    lines = []
    if still:
        most = sorted(still, key=lambda x: -x.s)[:6]
        lines.append(
            f"  the host stood still for the nodes that computed: {sum(x.s for x in still):.2f} s in all, "
            f"{len(still)} times"
            + (f", the {len(most)} longest" if len(most) < len(still) else "")
            + ": "
            + ", ".join(
                f"{x.s:.2f} s at stage {x.stage} between {x.start:.0f} and {x.end:.0f} s in the logs"
                for x in sorted(most)
            )
        )
    lines.append(
        f"  the loops behind the device's core: {loops:.2%} of the {took:.1f} s of requests a node on "
        f"average; the most a node {behind[worst]:.2%} (node {worst}); nodes over 1%: "
        f"{sum(1 for v in behind.values() if v > 0.01)}"
    )
    but = "; ".join(f"tokens {fmt_list(ns)} of request {k}" for k, ns in by_request.items())
    verdict = "NOT held" if not is_on_time else f"held but for {but}" if but else "held"
    lines.append(
        f"  the device's time: {verdict} (padding woken late {rest:.2%}"
        + (" but when the host stood still" if still else "")
        + f", loops behind {loops:.2%}: each within "
        f"{MAX_LATE_SHARE:.0%}" + (")" if is_on_time else "; run it again at a larger --dilation)")
    )
    return lines


def core_lines(counts: Counts, device: str) -> list[str]:
    """The device's core (the nodes' `counts core` lines): what was charged to it, the kernel's work on the
    datagrams taken in and sent and the protocol's own by the instructions its events retired; the protocol's events
    that waited for it, the datagrams that waited until it had sent them and those that left later than it had. Nothing
    for a run of no device."""
    nodes = [c for c in counts.values() if "core_in" in c]
    if not device or not nodes:
        return []

    def tot(k: str) -> int:
        return sum(c.get(k, 0) for c in nodes)

    charged = tot("core_in_ns") + tot("core_out_ns") + tot("core_work_ns")
    max_wait_ms = max(c.get("core_wait_most_ns", 0) for c in nodes) / 1e6
    max_held_kb = max(c.get("core_held_most_bytes", 0) for c in nodes) / 1e3
    return [
        f"  the device's core: {charged / 1e9:.1f} s charged (the kernel's: {tot('core_in')} datagrams in, "
        f"{tot('core_out')} out, {(tot('core_in_ns') + tot('core_out_ns')) / 1e9:.1f} s; the protocol's work "
        f"{tot('core_work_ns') / 1e9:.1f} s, {tot('core_instructions') / 1e9:.2f} G instructions); the protocol's "
        f"events that waited for it {tot('core_waited')} (the longest {max_wait_ms:.1f} ms); datagrams held until "
        f"it had sent them {tot('core_held')} (at most {max_held_kb:.0f} KB a node), left later than it had "
        f"{tot('core_late')} ({tot('core_late_ns') / 1e6:.1f} ms in all)"
    ]


def describe_release(left: dict[str, Any]) -> str:
    """the report's line of what the nodes held of the requests once they were done (run.Run.wait_for_release())"""
    when = f"{left['after']:.1f} s after the last was done"
    if not left["held"]:
        return f"  held of the requests {when}: nothing, by the {left['nodes']} nodes asked"
    return f"  held of the requests {when}, and it is to be NOTHING: " + "; ".join(
        f"node {i}: {told} requests not told done, {kv} KV caches" for i, told, kv in left["held"]
    )


def write_counts(d: Path, counts: Counts) -> None:
    """counts.tsv: every node's last counts, a column a name, in the order the nodes wrote them"""
    names = list(dict.fromkeys(n for c in counts.values() for n in c))
    with open(d / "counts.tsv", "w") as f:
        f.write("node\t" + "\t".join(names) + "\n")
        for i, c in counts.items():
            f.write(f"{i}\t" + "\t".join(str(c.get(n, "")) for n in names) + "\n")


def network_lines(n: dict[str, Any] | None) -> list[str]:
    """what the run's probe ends saw of the emulated network (experiments/run/readings.py; n: its summary)"""
    if not n:
        return []
    if not n["received"]:
        return [f"  network readings: {n['ends']} probe ends received nothing"]
    late, slow = n["oneway_most"], n["wait_most"]
    return [
        f"  network readings: {n['ends']} probe ends, one on each thread with nodes, on links like the nodes', a "
        f"datagram each {n['every_s']:g} s of the host's clock; {n['received']} received, in {n['silent']} of "
        f"{n['seconds']} of an end's seconds none",
        f"    one way to the kernel's receive: {n['oneway_ms']:.3f} ms on average (the link gives "
        f"{n['expected_ms']:.3f}), at most {late['ms']:.3f} ms (at {late['at']:.1f} s in the logs, to CPU "
        f"{late['cpu']})",
        f"    from there to the probe's own receive (its wait for its thread, the host's clock): "
        f"{n['wait_us']:.0f} us on average, at most {slow['ms']:.3f} ms (at {slow['at']:.1f} s, CPU {slow['cpu']})",
        "    a second at a time in probe<k>.log and softirqs.tsv (probes.tsv: the ends)",
    ]


def request_lines(seen: Seen, d: Path) -> tuple[list[str], list[Came]]:
    """Each request's tokens against the reference, a line each: the lines, and those that started"""
    lines, came = [], []
    for k, said in enumerate(seen.prompts):
        want = [int(x) for x in (d / f"reference{k}.txt").read_text().split()]
        prompt = (d / f"prompt{k}.txt").read_text().split()
        s = summary_of(d, k, want)
        if s.start is not None:
            came.append((k + 1, s.start, s.came))
        # one that must stop: fewer tokens than asked for, each the reference's
        good = s.first_diff is None and s.count < len(want) if seen.stops else s.same
        against = (
            "same"
            if s.same
            else f"DIFFERENT from token {s.first_diff}"
            if s.first_diff is not None
            else f"{s.count} of {len(want)} tokens, the reference's"
        )
        if seen.stops:
            against += " (stopped, as it must)" if good else " (it must stop)"
        per = f"{1 / s.rate:.2f} s a token" if s.rate else "-"
        lines.append(
            f"  request {k + 1} ({len(prompt)} prompt tokens, {said}): {against}; first token "
            f"after {s.first_ms or 0:.0f} ms, then {per}, longest pause {s.pause_ms:.0f} ms (before "
            f"token {s.pause_at})"
        )
    return lines, came


# what a real run always says of itself: one whose record does not is not passed
MUST_BE_KNOWN = ("answers", "finished")


def verdict_lines(d: Path) -> tuple[bool, list[str]]:
    """Whether the run passed, by its record (experiments/record/verdict.py: the tokens against what each request was
    to give, every request ended, no check failed, no KV cache gone back for another's sake, nothing held once the
    requests were over, no recovery longer than the plan allows, and nothing wrong with the run itself); and a line
    for each rule that is not ok"""
    rules = verdict.verdict(record.read(d))
    ok = all(rule.state == verdict.OK if rule.name in MUST_BE_KNOWN else rule.state != verdict.BROKEN for rule in rules)
    return ok, [
        f"  the record's verdict, {rule.name}: {rule.state}{': ' if rule.first else ''}{rule.first}"
        for rule in rules
        if rule.state != verdict.OK
    ]


def ending_lines(seen: Seen) -> list[str]:
    """how the processes ended and what they lacked"""
    lines = []
    if seen.crashed:
        lines.append(f"  nodes that ended by themselves: {seen.crashed} (see their logs)")
    if seen.oom:
        lines.append(f"  nodes killed for memory (their cgroup's oom_kill): {seen.oom}")
    if seen.container_oom:
        lines.append(
            f"  the container itself was out of memory {seen.container_oom} time(s) while the run went "
            f"(its own limit, shared with what else runs in it): the kernel kills the run's processes "
            f"first, and what the run measured does not count"
        )
    if seen.tasks:
        lines.append(f"  a node's processes and threads at once: at most {seen.tasks} (its cgroup's pids.peak)")
    lines += network_lines(seen.network)
    if seen.unanswered:
        lines.append(
            f"  nodes that did not write their counts when asked at the end (theirs below are older): "
            f"{fmt_list(seen.unanswered)}"
        )
    return lines


def traffic_lines(counts: Counts) -> list[str]:
    """what the nodes sent and took in, summed by the names they wrote: a name no node wrote fails the report (named
    once, in C++)"""
    tot: dict[str, int] = {}
    for c in counts.values():
        for name, n in c.items():
            tot[name] = tot.get(name, 0) + n
    if not tot:
        return ["  no node wrote its counts"]
    full = f" ({tot['lost_at_buffer']} with no room in the send buffer)" if tot["lost_at_buffer"] else ""
    # the protocol's own (protocol/node/node.h, Node::Counts): a piece unused is one of a value the node held or no
    # longer asked (a copy, or one that crossed a later answer)
    return [
        f"  sent, all nodes: {tot['out_bytes'] / 1e6:.1f} MB in {tot['out_udp']} datagrams, dropped going "
        f"out {tot['lost']}{full}",
        f"  the protocol, all nodes: datagrams in {tot['datagrams_in']}, out {tot['datagrams_out']} "
        f"({tot['bytes_out'] / 1e6:.1f} MB); pieces in {tot['pieces_in']}, unused {tot['pieces_unused']}",
    ]


def load_lines(logs: dict[int, list[line.Line]], started: dict[int, int]) -> list[str]:
    """the shards loaded after the first (each node loads its home shard at the start), and the nodes restarted"""
    lines = []
    for i, log in logs.items():
        loads = shards_loaded(log)
        if len(loads) > 1 or started.get(i, 1) > 1:
            lines.append(
                f"  node {i}: "
                + "; ".join(
                    f"loaded shard {q} in {sec:.1f} s"
                    + (f" ({gib:.2f} GiB, {gib * 1073.741824 / sec:.0f} MB/s)" if gib and sec else "")
                    for q, sec, gib in loads
                )
            )
    return lines


def report(seen: Seen, d: Path) -> tuple[bool, list[str], Counts]:
    """The summary's report lines and the verdict: every request's tokens against the reference, what was held of
    the requests once they were done, the checks that failed at a node, how the processes ended; then the memory, what
    the nodes sent and pulled, a token's time, the shards loaded, the noise; and the verdict (verdict_lines()). From the
    run directory d's files and what the run saw. Returns ok, the lines and every node's counts."""
    logs = {i: lines_of(d / f"node{i}.log") for i in range(seen.nodes)}
    lines, came = request_lines(seen, d)
    if not seen.stops:
        lines.append(describe_release(seen.left))
    # a node that left its shard for another (was -1: the shard it starts on)
    assigns = sum(1 for xs in logs.values() for x in xs if x.kind == "assigned" and x.values["was"] >= 0)
    if assigns:
        lines.append(f"  shards assigned {assigns}")
    wrong = [(i, x) for i, xs in logs.items() for x in xs if x.kind == "wrong"]
    lines.append(
        f"  checks that failed at the nodes: {len(wrong)}"
        + (f" (first: node {wrong[0][0]} at {wrong[0][1].time:.3f} s: {wrong[0][1].values['text']})" if wrong else "")
    )
    lines += ending_lines(seen)
    stages, P = seen.stages, seen.shards_per_stage
    lines += memory_lines(seen.memory, stages, P, stage_bytes_of((d / "budget.txt").read_text()))
    counts = {i: counts_of(xs) for i, xs in logs.items()}
    lines += traffic_lines(counts)
    lines += step_times(counts, stages, P)
    lines += core_lines(counts, seen.emulate)
    lines += device_time(counts, seen.took, *stood_still(logs, P), came)
    lines += load_lines(logs, dict(seen.started))
    if seen.pending:  # the run ended first: it did not test what it was asked to
        lines.append(
            "  faults that never happened (the requests ended first): "
            + ", ".join(f"{what}:{seen.cuts[i] if what in faults.CUT else i}@{t:g}" for t, what, i in seen.pending)
        )
    lines += ["  " + said for said in noise_lines(seen.noise)]
    ok, said = verdict_lines(d)
    lines += said
    lines.append(f"{'PASS' if ok else 'FAIL'}: {d} ({seen.took:.1f} s of requests)")
    return ok, lines, counts
