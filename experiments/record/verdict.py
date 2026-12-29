"""Whether a run passed, by its record alone, a simulation's and a real run's alike.

  uv run -m experiments.record.verdict a.events runs/runtime/<run> ...     each run's rules, a line each; exit 0 if
                                                                           every run passed, else 1

  answers      each request's tokens are those it was to give (the run's `expected`), as far as it has them
  finished     every request has all its tokens, but one whose requester went, or asked another before it had them
               (a requester asks one at a time); of a run made so that its requests cannot end (the run's `stops`),
               none has
  checks       no process said that a check failed (`wrong`)
  rollbacks    no node's KV cache of a request it goes on with went back for another's sake: before each that did, the
               node moved to another shard, or its compute side lost the KV cache
  steps        of each process, at each of its counts: the steps its events say it was through by then are no more
               than those its compute side counted, and those no more than the steps its events say it had begun
  released     once the requests are over, no node that runs and can be reached holds anything of a request: by its
               last counts after the run's `end`, no request, no KV cache, no byte of a log or of a snapshot.
               Unknown when a requester's process ended with its request under way: the nodes hold that one on
  recoveries   no stall of a recovery (experiments/record/recoveries.py) lasted longer than the run's `bound` allows
  problems     the run's own judges found nothing wrong (`problem`)

A rule is ok, broken, or unknown: the record does not say what the rule needs. A run passed if no rule is broken.

The run's own judges see what no record tells. A real run's runner says a process that ended by itself, a container
out of memory, a fault that never happened. A simulation's oracle (simulator/oracle/oracle.h) says a node's rules
broken, a record that says more than the node holds, a wrong token in a node's log, an idle node, a shard left with
no node by a move, a part of a recovery that took too long, and the simulation's own accounts. The oracle also
judges for itself what the rules here judge, while the run goes: tests/experiments/record/test_verdict.py holds
the two to the same verdict."""

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from common import line
from common.line import Line
from experiments import record
from experiments.record.recoveries import Recovery, Stall, last_time, recoveries

OK, BROKEN, UNKNOWN = "ok", "broken", "unknown"


@dataclass(frozen=True)
class Rule:
    name: str
    state: str
    count: int = 0  # how many it was held to: requests, processes, recoveries
    first: str = ""  # the first that broke it, or why it is unknown


# ---- the tokens


def answers(run: record.Run) -> Rule:
    known = 0
    for request in run.requests.values():
        want, got = run.expected_tokens(request), request.values
        if want is None or None in got:
            continue
        known += 1
        if got != want[: len(got)]:
            n = next((n for n, pair in enumerate(zip(got, want, strict=False)) if pair[0] != pair[1]), len(want))
            return Rule(
                "answers",
                BROKEN,
                known,
                f"request {request.number} of requester {request.requester}: token {n + 1} is {got[n]}, "
                + (f"not {want[n]}" if n < len(want) else f"past the {len(want)} it was to give"),
            )
    if known < len(run.requests) or not known:
        return Rule("answers", UNKNOWN, known, "the run does not say what each request was to give, or its tokens")
    return Rule("answers", OK, known)


def gone_requesters(run: record.Run) -> set[int]:
    """the requesters whose processes were ended"""
    return {values["requester"] for _, kind, values in run.faults if kind == "off" and "requester" in values}


def complete(run: record.Run) -> set[tuple[int, int]]:
    """{(requester, which of its requests)} of the requests that have all their tokens"""
    want = run.run.get("tokens", 0)
    return {(r.requester, r.ask) for r in run.requests.values() if len(r.tokens) >= want}


def unfinished(run: record.Run) -> int | None:
    """the requests that were to end and did not: how many, or None when the run does not say what it asked"""
    want = run.run.get("tokens")
    if want is None:
        return None
    gone, have = gone_requesters(run), complete(run)
    if run.expected:
        return sum(
            (requester, ask) not in have
            for requester, ask in run.expected
            if requester not in gone and ask >= len(run.asks[requester])
        )
    return None if gone else max(0, run.run.get("requests", 0) - len(have))


def finished(run: record.Run) -> Rule:
    left, asked = unfinished(run), run.run.get("requests", 0)
    if left is None:
        return Rule("finished", UNKNOWN, 0, "the run does not say what it asked")
    if run.stops:
        ended = len(complete(run))
        return Rule(
            "finished",
            BROKEN if ended else OK,
            asked,
            f"{ended} request(s) ended, of a run made so that none can" if ended else "",
        )
    return Rule("finished", BROKEN if left else OK, asked, f"{left} request(s) did not end" if left else "")


def checks(run: record.Run) -> Rule:
    first = f"{run.wrong[0][1]} at {run.wrong[0][0]:.3f} s: {run.wrong[0][2]}" if run.wrong else ""
    return Rule("checks", BROKEN if run.wrong else OK, len(run.wrong), first)


# ---- a node's KV cache

# The order in which a node says what one input did to it (protocol/node/state.h; tests/experiments/record/
# test_verdict.py holds this copy to it). `pulled` is said before `storage` or after it.
EVENT_ORDER = {
    "assigned": 0,
    "pulled": 1,
    "storage": 1,
    "ready": 2,
    "request_started": 3,
    "dropped": 4,
    "allreduce_done": 5,
    "step_done": 6,
    "installed": 6,
    "step_started": 7,
    "allreduce_started": 8,
}


@dataclass
class InputEffects:
    """What one input did to a node, as far as its events have said it."""

    time: float
    order: int = 0  # the place in EVENT_ORDER of the last of these events
    moved: bool = False  # the node went to another shard
    dropped: int | None = None  # the last step of the KV cache it let go of; None if it let go of none, or had one as
    # far at once

    def includes(self, event: Line) -> bool:
        """whether the node's next event is of this input too: it has the same time and comes later in the order"""
        order = EVENT_ORDER[event.kind]
        both_of_storage = order == self.order == EVENT_ORDER["storage"]  # `pulled` and `storage`, either first
        return event.time == self.time and (order > self.order or both_of_storage)

    def add(self, event: Line) -> None:
        """the node's next event is of this input: what it says the input did"""
        self.order = EVENT_ORDER[event.kind]
        if event.kind == "assigned":
            self.moved = True
        elif event.kind == "dropped" and event.values["cache"] >= 0:
            self.dropped = event.values["cache"]
        elif (
            event.kind in ("step_done", "installed")
            and self.dropped is not None
            and event.values["step"] >= self.dropped
        ):
            self.dropped = None  # it did not go back: it has another as far


def count_rollbacks(lines: Iterable[line.Line]) -> tuple[int, list[str]]:
    """the KV caches that went back, to an earlier step or to none, while their node went on with the request: (how
    many, [each that was by nothing of the node's own])"""
    count, for_others = 0, []
    last_input: dict[int, InputEffects] = {}  # by node: what its last input did
    lost = set()  # the nodes whose compute side said it lost a KV cache, and which have let go of none since

    def end_input(node: int) -> None:
        nonlocal count
        effects = last_input.pop(node, None)
        if effects is None or effects.dropped is None:
            return
        count += 1
        if not effects.moved and node not in lost:
            for_others.append(f"node {node} at {effects.time:.3f} s let go of its KV cache of step {effects.dropped}")
        lost.discard(node)

    for x in lines:
        if not x.speaker.startswith("node "):
            continue
        node = x.number
        if x.kind == "kv_cache_lost":
            lost.add(node)
        elif x.kind == "start":
            end_input(node)
            lost.discard(node)
        elif x.kind in EVENT_ORDER:
            if node not in last_input or not last_input[node].includes(x):
                end_input(node)
                last_input[node] = InputEffects(x.time)
            last_input[node].add(x)
            if x.kind == "request_started":
                lost.discard(node)
    for node in list(last_input):
        end_input(node)
    return count, for_others


def rollbacks(run: record.Run) -> Rule:
    count, for_others = count_rollbacks(run.lines)
    first = f"{for_others[0]}, and it neither moved nor lost it" if for_others else ""
    return Rule("rollbacks", BROKEN if for_others else OK, count, first)


def steps(run: record.Run) -> Rule:
    """A process's lines are in its own order, and it writes its counts now and then, each from its own start: one
    that was killed has none at its end."""
    done: Counter[int] = Counter()
    started: Counter[int] = Counter()
    looked, wrong = set(), []
    for x in run.lines:
        if not x.speaker.startswith("node "):
            continue
        node = x.number
        if x.kind == "start":
            done[node] = started[node] = 0
        elif x.kind == "step_done":
            done[node] += 1
        elif x.kind == "step_started":
            started[node] += 1
        elif x.kind == "counts steps" and "decode_steps" in x.values:
            # decode's and the prompt's. (An older simulation's record has one `steps`, of the device over all its
            # processes: not held to this.)
            looked.add(node)
            counted = x.values["decode_steps"] + x.values.get("prompt_steps", 0)
            if not done[node] <= counted <= started[node]:
                wrong.append(
                    f"node {node} at {x.time:.3f} s: through {done[node]} steps, its compute side counted "
                    f"{counted}, begun {started[node]}"
                )
    if not looked:
        return Rule("steps", UNKNOWN, 0, "no node wrote the steps its process computed")
    return Rule("steps", BROKEN if wrong else OK, len(looked), wrong[0] if wrong else "")


# ---- after the requests


def cut_off(run: record.Run) -> set[int]:
    """the endpoints that a cut never healed keeps from the others: its first side"""
    healed = {values["id"] for _, kind, values in run.faults if kind == "heal"}
    return {
        endpoint
        for _, kind, values in run.faults
        if kind == "cut" and values.get("for_good") and values["id"] not in healed
        for endpoint in values["a"]
    }


def released(run: record.Run) -> Rule:
    if run.ended != run.ended or run.stops or unfinished(run) != 0:
        return Rule("released", UNKNOWN, 0, "a request did not end, or the run does not say when they had")
    left = sorted(
        requester
        for requester in gone_requesters(run)
        if run.asks[requester] and (requester, len(run.asks[requester])) not in complete(run)
    )
    if left:
        return Rule(
            "released",
            UNKNOWN,
            0,
            f"requester {left[0]}'s process ended before its request did: no node "
            f"was told that one is over, and a node's counts do not tell it apart",
        )
    apart, looked, held = cut_off(run), 0, []
    for node, last in sorted(run.counts_after_end.items()):
        if node in run.off or node in apart or "counts held" not in last:
            continue
        looked += 1
        kept = {name: value for name, value in last["counts held"].items() if value}
        kept |= {
            name: value
            for name, value in last.get("counts storage", {}).items()
            if name in ("stored_log_bytes", "stored_snapshots_bytes") and value
        }
        if kept:
            held.append(f"node {node} still holds " + ", ".join(f"{name} {value}" for name, value in kept.items()))
    if not looked:
        return Rule("released", UNKNOWN, 0, "no node said what it held after the requests were over")
    return Rule("released", BROKEN if held else OK, looked, held[0] if held else "")


# ---- a recovery's time


def step_seconds(run: record.Run, request: record.Request | None, bound: record.Values) -> Callable[[int], float]:
    """how long a step of the request may take by the bound, by step: a chunk of the prompt, or a token"""
    prompt = request.prompt if request else run.run.get("prompt", 0)
    chunk = run.chunk or 1

    def seconds(step: int) -> float:
        return bound["chunk_s"] if min(chunk, prompt - step * chunk) > 1 else bound["token_s"]

    return seconds


def catch_up_limit(
    run: record.Run, request: record.Request | None, bound: record.Values, next_step: int, behind: int
) -> float:
    """the steps before `next_step` made again by the shard furthest behind, and that step through every stage"""
    prompt = request.prompt if request else run.run.get("prompt", 0)
    last = max(0, -(-prompt // (run.chunk or 1)) + run.run.get("tokens", 1) - 2)
    seconds, next_step = step_seconds(run, request, bound), min(max(next_step, 0), last)
    return (run.stages - 1) * seconds(next_step) + sum(
        seconds(step) for step in range(max(next_step - behind, 0), next_step + 1)
    )


def limits(run: record.Run, recovery: Recovery, stall: Stall) -> list[float]:
    """how long by the run's `bound` a stall of the recovery may take in each part: until the loss is found, until
    the weights are pulled and loaded, until the shard behind has caught up. Their sum is RecoveryBound::longest_s
    (planning/recovery_bound.h), by which the simulator's oracle goes; tests/experiments/record/test_verdict.py
    holds this copy to it."""
    bound, request = run.bound, run.requests.get(recovery.request)
    return [
        bound["detect_s"],
        min(stall.pulls, bound["max_pulls"]) * bound["pull_s"] + bound["load_s"],
        catch_up_limit(run, request, bound, stall.next, stall.behind),
    ]


def stalls_timed(run: record.Run, found: Iterable[Recovery]) -> list[tuple[Recovery, Stall, float, float]]:
    """[(recovery, stall, how long the request stood, how long it may at the most)] of the recoveries that are timed"""
    return [
        (
            recovery,
            stall,
            (stall.until if stall.until == stall.until else last_time(run)) - stall.since,
            sum(limits(run, recovery, stall)),
        )
        for recovery in found
        if recovery.is_timed
        for stall in recovery.stalls
    ]


def recovery_times(run: record.Run) -> Rule:
    found = recoveries(run)
    if not found:
        return Rule("recoveries", OK)
    if not run.bound:
        return Rule("recoveries", UNKNOWN, 0, "the run does not say how long a recovery may take")
    timed = sum(recovery.is_timed for recovery in found)
    for recovery, stall, took, limit in stalls_timed(run, found):
        if took > limit:
            return Rule(
                "recoveries",
                BROKEN,
                timed,
                f"request {recovery.request[1]} from {stall.since:.3f} s stood for {took:.1f} s; a "
                f"recovery takes {limit:.1f} s at the most",
            )
    return Rule("recoveries", OK, timed)


def problems(run: record.Run) -> Rule:
    kinds = Counter(kind for _, kind, _ in run.problems)
    first = "; ".join(f"{kind}: {next(text for _, k, text in run.problems if k == kind)}" for kind in kinds)
    return Rule("problems", BROKEN if kinds else OK, len(run.problems), first)


RULES = (answers, finished, checks, rollbacks, steps, released, recovery_times, problems)


def verdict(run: record.Run) -> list[Rule]:
    """the run's rules, each with what it came to"""
    return [rule(run) for rule in RULES]


def passed(run: record.Run) -> bool:
    return all(rule.state != BROKEN for rule in verdict(run))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("outputs", nargs="+", help="a file of a simulation's events, or a real run's directory")
    args = parser.parse_args()
    failed = 0
    for output in args.outputs:
        for index, run in enumerate(record.runs_of(output)):
            rules = verdict(run)
            ok = all(rule.state != BROKEN for rule in rules)
            failed += not ok
            print(f"{output}{f' #{index + 1}' if index else ''}: {'passed' if ok else 'FAILED'}")
            for rule in rules:
                print(f"  {rule.name:<11}{rule.state:<8}{rule.count:>6}  {rule.first}".rstrip())
    sys.stdout.flush()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
