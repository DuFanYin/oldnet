"""A run in one row, of its own record: what its first request took, and what the first fault cost it.

  uv run -m experiments.record.table a.events b.events runs/runtime/<run> ...      a row a run, tab-separated
  uv run -m experiments.record.table --requests a.events ...                       a row a request
  uv run -m experiments.record.table --faults a.events ...                         a row a fault

  nodes, shards        of the layout
  destroyed            the nodes whose processes were ended and not started again
  alive                the nodes whose processes were not
  requests, done       how many requests the run heard of, and how many had their done
  first                s from the first request's start to its first token
  token                s a token after the one before, the median of those before the first fault (of all without one)
  token_mean           ... the mean of them all
  fault_at             s into the first request when the first fault began
  next_token           s from the first fault to the first request's next token
  token_after          s a token after the one before, the mean of those after that next token
  pause                the longest wait between two tokens of one request
  moves                the times a node went to another shard
  pulls, pullers       the shards' weights that nodes pulled whole after the first fault, and how many nodes did
  last_ready           s from the first fault to the last time a node had the weights loaded of a shard it moved to
  last_ready_any       ... of any shard
  recovery_finding, recovery_loading, recovery_catching_up
                       s the run's recoveries were in each of their parts (experiments/record/recoveries.py)
  total                s from the first request's start to its last token
  wrong                the checks that a process said failed
  problems             what the run's own judges found wrong, by kind, how many of each (stall:1,idle:2; 0: nothing)
  possible             a simulation's: the nodes left at its end could compute a request
  ok                   whether it passed (experiments/record/verdict.py)

With --requests, of each request: its requester and number, s from the run's origin to when it was asked, s from then
to its first token and to its last, how many tokens it has, and whether it had its done.

With --faults, of each fault that fell while the first request had tokens to come, those within SAME_FAULT_S one:

  kind, count          what it was, and of how many nodes the run says it
  at                   s into the first request
  after_token          the token it fell after, and s from it (into)
  next_token           s from it to the next token
  later                how much longer than a token usually takes the one was that it fell in
  moves, last_ready    from it to the next fault: the times a node went to another shard, and s to the last time a node
                       had the weights loaded of a shard it moved to

A number the run does not have is left empty. A file that holds several runs has a row for each."""

import argparse
import math
import statistics
import sys
from collections import Counter
from collections.abc import Iterator
from itertools import pairwise

from experiments import record
from experiments.record.recoveries import PARTS, last_time, recoveries
from experiments.record.verdict import passed

COLUMNS = (
    "nodes",
    "shards",
    "destroyed",
    "alive",
    "requests",
    "done",
    "first",
    "token",
    "token_mean",
    "fault_at",
    "next_token",
    "token_after",
    "pause",
    "moves",
    "pulls",
    "pullers",
    "last_ready",
    "last_ready_any",
    *(f"recovery_{part}" for part in PARTS),
    "total",
    "wrong",
    "problems",
    "possible",
    "ok",
)
FAULT_COLUMNS = ("kind", "count", "at", "after_token", "into", "next_token", "later", "moves", "last_ready")
SAME_FAULT_S = 0.5
REQUEST_COLUMNS = ("requester", "number", "asked", "first", "total", "tokens", "done")


def row(run: record.Run) -> dict[str, float | str]:
    """the run's row: {column: number or text}, without the columns it has no number for"""
    kinds = Counter(kind for _, kind, _ in run.problems)
    found = {
        "nodes": run.node_count,
        "shards": run.shards,
        "destroyed": len(run.off),
        "alive": run.node_count - len(run.off),
        "requests": len(run.requests),
        "done": sum(r.done == r.done for r in run.requests.values()),
        "moves": len(run.moves),
        "wrong": len(run.wrong),
        "ok": int(passed(run)),
        "problems": ",".join(f"{kind}:{count}" for kind, count in kinds.items()) or "0",
    }
    if "possible" in run.end:
        found["possible"] = run.end["possible"]
    spent = [recovery.spent(last_time(run)) for recovery in recoveries(run)]
    if spent:
        found |= {f"recovery_{name}": sum(of_one[part] for of_one in spent) for part, name in enumerate(PARTS)}
    pauses = [later - earlier for r in run.requests.values() for earlier, later in pairwise(r.tokens)]
    if pauses:
        found["pause"] = max(pauses)
    request = next(iter(run.requests.values()), None)
    if request is None or not request.tokens:
        return found
    fault = run.first_fault()
    found["first"], found["total"] = request.tokens[0] - request.asked, request.tokens[-1] - request.asked
    before = [later - earlier for earlier, later in pairwise(request.tokens) if fault is None or later <= fault]
    if before:
        found["token"] = statistics.median(before)
    if len(request.tokens) > 1:
        found["token_mean"] = (request.tokens[-1] - request.tokens[0]) / (len(request.tokens) - 1)
    if fault is None:
        return found
    found["fault_at"] = fault - request.asked
    found["pulls"] = sum(time > fault for time, _, _ in run.pulled)
    found["pullers"] = len({node for time, node, _ in run.pulled if time > fault})
    moved = {(node, shard) for time, node, shard, _ in run.moves if time >= fault}
    ready = [time for time, node, shard in run.ready if time >= fault and (node, shard) in moved]
    if ready:
        found["last_ready"] = max(ready) - fault
    ready_any = [time for time, _, _ in run.ready if time >= fault]
    if ready_any:
        found["last_ready_any"] = max(ready_any) - fault
    after = [time for time in request.tokens if time > fault]
    if after:
        found["next_token"] = after[0] - fault
    if len(after) > 1:
        found["token_after"] = statistics.mean(later - earlier for earlier, later in pairwise(after))
    return found


def request_rows(run: record.Run) -> Iterator[dict[str, float | str]]:
    """the run's requests, a row each: {column: number}, without the columns it has no number for"""
    for request in run.requests.values():
        found: dict[str, float | str] = {
            "requester": request.requester,
            "number": request.number,
            "tokens": len(request.tokens),
            "done": int(request.done == request.done),
        }
        if request.asked == request.asked:
            found["asked"] = request.asked
            if request.tokens:
                found["first"], found["total"] = request.tokens[0] - request.asked, request.tokens[-1] - request.asked
        yield found


def fault_rows(run: record.Run) -> Iterator[dict[str, float | str]]:
    """the run's faults, a row each: {column: number or text}, without the columns it has no number for"""
    request = next(iter(run.requests.values()), None)
    faults: list[list[tuple[float, str]]] = []  # those of one moment together
    for time, kind, _ in run.faults:
        if kind not in record.FAULTS:
            continue
        if faults and time - faults[-1][-1][0] < SAME_FAULT_S:
            faults[-1].append((time, kind))
        else:
            faults.append([(time, kind)])
    if request is None or len(request.tokens) < 2:
        return
    usual = statistics.median(later - earlier for earlier, later in pairwise(request.tokens))
    ends = [together[0][0] for together in faults[1:]] + [math.inf]
    for together, end in zip(faults, ends, strict=True):
        time = together[0][0]
        before, after = [t for t in request.tokens if t <= time], [t for t in request.tokens if t > time]
        if not before or not after:
            continue
        moved = {(node, shard) for t, node, shard, _ in run.moves if time <= t < end}
        found: dict[str, float | str] = {
            "kind": "+".join(sorted({kind for _, kind in together})),
            "count": len(together),
            "at": time - request.asked,
            "after_token": len(before),
            "into": time - before[-1],
            "next_token": after[0] - time,
            "later": after[0] - before[-1] - usual,
            "moves": sum(time <= t < end for t, _, _, _ in run.moves),
        }
        ready = [t for t, node, shard in run.ready if time <= t < end and (node, shard) in moved]
        if ready:
            found["last_ready"] = max(ready) - time
        yield found


def text_of(value: str | float) -> str:
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("outputs", nargs="+", help="a file a run's processes wrote, or a real run's directory")
    of = parser.add_mutually_exclusive_group()
    of.add_argument("--requests", action="store_true", help="a row a request, not a row a run")
    of.add_argument("--faults", action="store_true", help="a row a fault, not a row a run")
    args = parser.parse_args()
    columns = REQUEST_COLUMNS if args.requests else FAULT_COLUMNS if args.faults else COLUMNS
    print("run", *columns, sep="\t")
    for output in args.outputs:
        for index, run in enumerate(record.runs_of(output)):
            name = f"{output}#{index + 1}" if index else output
            rows = request_rows(run) if args.requests else fault_rows(run) if args.faults else [row(run)]
            for found in rows:
                print(name, *(text_of(found[column]) if column in found else "" for column in columns), sep="\t")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
