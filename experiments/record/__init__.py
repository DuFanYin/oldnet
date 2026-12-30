"""A run's record, read: the events its processes wrote (common/line.h), a simulation's or a real run's alike, as what
happened to each request, each node and each step. What is asked of a run afterwards is answered from here, so that
no run has to be made again to ask it.

  steps        says where the time of a request's steps went, stage by stage
  table        says a run in one row: its first token, a token's time, what a fault cost
  recoveries   says each recovery of a run: when it began, and how long it was in each of its three parts
  verdict      says whether a run passed: each rule the record can be held to, and what the run's own judges found
  parts        says, of a batch of simulated runs, how long the parts of their recoveries took against what was due

An output is a file a process wrote (the simulator's --events file, or what it printed with --verbose; a node's log),
or a real run's directory, which stands for its run.log, node<i>.log and requester<k>.log. A simulation's events file
may hold several runs, one after another, each from its `run` event on (runs_of)."""

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common import line

# How a node's events number the two all-reduces that are not one of a stage's own (protocol/base/names.h;
# tests/experiments/record/test_record.py holds this copy to it).
HANDOFF_ALLREDUCE, HEAD_ALLREDUCE = 254, 255

type RequestName = tuple[int, int]  # (requester, number)
type Values = dict[str, Any]  # what an event carries, by name

# What whoever runs the experiment does to a run: a fault begins with one of these.
FAULTS = ("off", "stop", "cut", "corrupt", "hang", "forget", "unreadable")


def outputs(path: str | Path) -> list[Path]:
    """the files an output stands for: itself, or a run directory's, the experiment's first"""
    path = Path(path)
    if not path.is_dir():
        return [path]

    def numbered(pattern: str) -> list[Path]:
        return sorted(path.glob(pattern), key=lambda log: int("".join(c for c in log.stem if c.isdigit()) or 0))

    return [log for log in [path / "run.log"] if log.exists()] + numbered("node*.log") + numbered("requester*.log")


def lines_in(path: str | Path) -> list[line.Line]:
    """the Lines of one file, in its own order"""
    with open(path, errors="replace") as f:
        return [x for x in map(line.read, f) if x]


def in_time(lines: Iterable[line.Line]) -> list[line.Line]:
    """the Lines in the order of their times; those of one time in the order given"""
    return sorted(lines, key=lambda x: x.time)


def lines_of(paths: Iterable[str | Path]) -> list[line.Line]:
    """the Lines of the outputs, in the order of their times; those of one time in the order of the files, and of
    one file in its own"""
    return in_time([x for path in paths for x in lines_in(path)])


def is_first_of_run(x: line.Line) -> bool:
    return x.speaker == "run" and x.kind == "run"


@dataclass(slots=True)
class Step:
    """One step of a request as one node computed it to its end."""

    node: int
    shard: int
    request: RequestName | None
    step: int
    started: float  # the protocol asked the compute side for it
    ended: float = math.nan
    waits: list[tuple[int, float, float]] = field(
        default_factory=list
    )  # (all-reduce, from, until): the step waited for its sum

    @property
    def handoff_wait(self) -> float:
        """for the handoff of the stage before"""
        return sum(until - since for allreduce, since, until in self.waits if allreduce == HANDOFF_ALLREDUCE)

    @property
    def allreduce_waits(self) -> tuple[float, int]:
        """at its stage's own all-reduces and the head's: (how long in all, how many)"""
        own = [until - since for allreduce, since, until in self.waits if allreduce != HANDOFF_ALLREDUCE]
        return sum(own), len(own)

    @property
    def rest(self) -> float:
        """computing, or waiting for the node's core"""
        return self.ended - self.started - sum(until - since for _, since, until in self.waits)


@dataclass(slots=True)
class Request:
    requester: int
    number: int
    asked: float  # its requester began to ask
    prompt: int  # tokens
    ask: int = 0  # which of its requester's requests it is, from 1 (0: its requester said no `request`)
    tokens: list[float] = field(default_factory=list)  # when its requester had each
    values: list[int | None] = field(default_factory=list)  # the tokens (None: of a record whose `token` does not say)
    done: float = math.nan


class Run:
    """What a run's Lines say happened.

    lines          the Lines themselves, in the order of their times
    run, end       the values of the events `run` and `end` ({}: none)
    ended          the time of `end`: when the requests were over (nan: none)
    stops          the run was made so that its requests cannot end
    stages, per_stage, shards, node_count, chunk
    requests       {(requester, number): Request}, in the order they were first heard of
    asks           {requester: [(time, prompt tokens)]}: each `request` it said; a requester asks one at a time, and
                   one it asks ends the one before
    steps          {((requester, number), step): [Step]}: each node's, in the order they ended
    shards_of      {node: [(time, shard)]}: the shard it was assigned, each time
    moves          [(time, node, shard, the shard it left)]
    ready          [(time, node, shard)]: a shard's weights loaded
    pulled         [(time, node, shard)]: a shard's weights whole in a node's storage after a pull
    installed      [(time, node, step)]: a node's KV cache made from the snapshot of this step
    faults         [(time, kind, values)], FAULTS and what ends them
    off            {node: time}: its process ended and none started since
    counts         {node: [(time, kind, values)]}
    counts_after_end   {node: {kind: values}}: each node's last counts of each kind among those after the run's
                   `end` in the order of the lines: what it said once the requests were over
    expected       {(requester, ask): [token]}: what each request is to give
    bound          the values of the event `bound`: how long the parts of a recovery may take ({}: none)
    problems       [(time, kind, text)]: what the run's judges found wrong
    wrong          [(time, speaker, text)]: the checks that a process said failed
    parts          [(time, values)]: the parts of its recoveries that the simulator timed
    unjudged       {(part, reason): count}: those that it did not judge"""

    def __init__(self, lines: list[line.Line]) -> None:
        self.lines = lines
        self.run: Values = {}
        self.end: Values = {}
        self.ended = math.nan
        self.requests: dict[RequestName, Request] = {}
        self.asks: defaultdict[int, list[tuple[float, int]]] = defaultdict(list)
        self.steps: defaultdict[tuple[RequestName | None, int], list[Step]] = defaultdict(list)
        self.shards_of: defaultdict[int, list[tuple[float, int]]] = defaultdict(list)
        self.moves: list[tuple[float, int, int, int]] = []
        self.ready: list[tuple[float, int, int]] = []
        self.pulled: list[tuple[float, int, int]] = []
        self.installed: list[tuple[float, int, int]] = []
        self.faults: list[tuple[float, str, Values]] = []
        self.off: dict[int, float] = {}
        self.counts: defaultdict[int, list[tuple[float, str, Values]]] = defaultdict(list)
        self.counts_after_end: defaultdict[int, dict[str, Values]] = defaultdict(dict)
        self.expected: dict[tuple[int, int], list[int]] = {}
        self.bound: Values = {}
        self.problems: list[tuple[float, str, str]] = []
        self.wrong: list[tuple[float, str, str]] = []
        self.parts: list[tuple[float, Values]] = []
        self.unjudged: dict[tuple[str, str], int] = {}
        reader = _Reader(self)
        for x in lines:
            reader.read(x)
        for request in self.requests.values():  # heard of before its requester's first `request` was read
            if request.asked != request.asked and self.asks[request.requester]:
                request.asked, request.prompt = self.asks[request.requester][0]
                request.ask = 1
        self.stages: int = self.run.get("stages", 0)
        self.per_stage: int = self.run.get("shards_per_stage", 0)
        self.shards = self.stages * self.per_stage
        self.node_count: int = self.run.get("nodes", 0)
        self.chunk: int = self.run.get("chunk", 0)
        self.stops = bool(self.run.get("stops", 0))

    def expected_tokens(self, request: Request) -> list[int] | None:
        """the tokens the request is to give (None: the run does not say)"""
        return self.expected.get((request.requester, request.ask))

    def stage_of(self, shard: int) -> int:
        return shard // self.per_stage

    def home_shard(self, node: int) -> int:
        """the shard a node starts on (protocol/base/layout.h)"""
        return node % self.shards

    def prompt_steps(self, request: Request) -> int:
        """how many steps the request's prompt is, a chunk a step"""
        return math.ceil(request.prompt / self.chunk) if self.chunk else 0

    def first_fault(self) -> float | None:
        """when the first fault began (None: the run has none)"""
        return next((time for time, kind, _ in self.faults if kind in FAULTS), None)


@dataclass(slots=True)
class _NodeState:
    """Where a node is, by its lines so far."""

    shard: int = -1
    request: RequestName | None = None  # the one it computes
    step: Step | None = None  # under way


class _Reader:
    """Fills a Run from its Lines, given in their order: a method for each kind of event that the run is made of."""

    def __init__(self, run: Run) -> None:
        self.run = run
        self.nodes: defaultdict[int, _NodeState] = defaultdict(_NodeState)
        self.named_by_requester: dict[RequestName, bool] = {}  # whether its requester's own line named it

    def read(self, x: line.Line) -> None:
        if x.kind == "wrong":
            self.run.wrong.append((x.time, x.speaker, x.values["text"]))
        elif x.speaker == "run":
            self.OF_THE_RUN.get(x.kind, _Reader._fault)(self, x)
        elif x.speaker.startswith("requester "):
            if x.kind in self.OF_A_REQUESTER:
                self.OF_A_REQUESTER[x.kind](self, x)
        elif x.is_counts:
            self.run.counts[x.number].append((x.time, x.kind, x.values))
            if self.run.end:
                self.run.counts_after_end[x.number][x.kind] = x.values
        elif x.kind in self.OF_A_NODE:
            self.OF_A_NODE[x.kind](self, x)

    def _run(self, x: line.Line) -> None:
        self.run.run = dict(x.values)

    def _end(self, x: line.Line) -> None:
        self.run.end, self.run.ended = dict(x.values), x.time

    def _expected(self, x: line.Line) -> None:
        self.run.expected[x.values["requester"], x.values["ask"]] = x.values["tokens"]

    def _bound(self, x: line.Line) -> None:
        self.run.bound = dict(x.values)

    def _problem(self, x: line.Line) -> None:
        self.run.problems.append((x.time, x.values["kind"], x.values["text"]))

    def _part(self, x: line.Line) -> None:
        self.run.parts.append((x.time, x.values))

    def _unjudged(self, x: line.Line) -> None:
        self.run.unjudged[x.values["name"], x.values["reason"]] = x.values["count"]

    def _fault(self, x: line.Line) -> None:
        self.run.faults.append((x.time, x.kind, x.values))
        if x.kind == "off" and "node" in x.values:
            self.run.off[x.values["node"]] = x.time
        elif x.kind == "on" and "node" in x.values:
            self.run.off.pop(x.values["node"], None)

    def _asked(self, x: line.Line) -> None:
        self.run.asks[x.values["requester"]].append((x.time, x.values.get("prompt", 0)))

    def _token(self, x: line.Line) -> None:
        request = self._request(x, own=True)
        request.tokens.append(x.time)
        request.values.append(x.values.get("value"))

    def _done(self, x: line.Line) -> None:
        self._request(x, own=True).done = x.time

    def _start(self, x: line.Line) -> None:
        self.nodes[x.number] = _NodeState()

    def _assigned(self, x: line.Line) -> None:
        shard, was = x.values["shard"], x.values["was"]
        self.run.shards_of[x.number].append((x.time, shard))
        if was >= 0:
            self.run.moves.append((x.time, x.number, shard, was))
        node = self.nodes[x.number]
        node.shard, node.step = shard, None

    def _ready(self, x: line.Line) -> None:
        self.run.ready.append((x.time, x.number, x.values["shard"]))

    def _pulled(self, x: line.Line) -> None:
        if x.values["done"] == x.values["of"]:
            self.run.pulled.append((x.time, x.number, x.values["shard"]))

    def _request_started(self, x: line.Line) -> None:
        node = self.nodes[x.number]
        node.request = node.step = None
        if x.values["requester"] >= 0:
            self._request(x)
            node.request = (x.values["requester"], x.values["request"])

    def _dropped(self, x: line.Line) -> None:
        self.nodes[x.number].step = None

    def _installed(self, x: line.Line) -> None:
        self.run.installed.append((x.time, x.number, x.values["step"]))

    def _step_started(self, x: line.Line) -> None:
        node = self.nodes[x.number]
        node.step = Step(x.number, node.shard, node.request, x.values["step"], x.time)

    def _step_under_way(self, x: line.Line) -> Step | None:
        """the step an event is of (None: it did not start here, it was taken from the log)"""
        step = self.nodes[x.number].step
        return step if step and step.step == x.values.get("step") else None

    def _allreduce_started(self, x: line.Line) -> None:
        if step := self._step_under_way(x):
            step.waits.append((x.values["allreduce"], x.time, math.nan))

    def _allreduce_done(self, x: line.Line) -> None:
        if step := self._step_under_way(x):
            allreduce, since, _ = step.waits[-1]
            step.waits[-1] = (allreduce, since, x.time)

    def _step_done(self, x: line.Line) -> None:
        if step := self._step_under_way(x):
            step.ended = x.time
            self.run.steps[step.request, step.step].append(step)
            self.nodes[x.number].step = None

    def _request(self, x: line.Line, own: bool = False) -> Request:
        """The Request a line names, made when first heard of. It is the one its requester began to ask last: a
        requester asks a request at a time, and says `request` before it has the request's number. own: the line
        that names it is its requester's, whose lines are in the order it wrote them, so that is certain. A node's
        line is another process's, with its own time to the millisecond: the request it names may be one whose
        `request` is read only after it, and what a node's line gave, the requester's own line corrects."""
        name = (x.values["requester"], x.values["request"])
        asks = self.run.asks[name[0]]
        asked, prompt = asks[-1] if asks else (math.nan, 0)
        if name not in self.run.requests:
            self.run.requests[name] = Request(*name, asked, prompt, len(asks))
            self.named_by_requester[name] = own
        elif own and not self.named_by_requester[name]:
            request = self.run.requests[name]
            request.asked, request.prompt, request.ask = asked, prompt, len(asks)
            self.named_by_requester[name] = True
        return self.run.requests[name]

    # by who says it: the kinds of events, and what each does. Any other of the run's own is a fault, or a fault's end
    OF_THE_RUN = {
        "run": _run,
        "end": _end,
        "expected": _expected,
        "bound": _bound,
        "problem": _problem,
        "part": _part,
        "unjudged": _unjudged,
    }
    OF_A_REQUESTER = {"request": _asked, "token": _token, "done": _done}
    OF_A_NODE = {
        "start": _start,
        "assigned": _assigned,
        "ready": _ready,
        "pulled": _pulled,
        "request_started": _request_started,
        "dropped": _dropped,
        "installed": _installed,
        "step_started": _step_started,
        "allreduce_started": _allreduce_started,
        "allreduce_done": _allreduce_done,
        "step_done": _step_done,
    }


def read(*paths: str | Path) -> Run:
    """the Run of these outputs. ValueError when one of them holds several runs: runs_of reads those."""
    found = []
    for file in (file for path in paths for file in outputs(path)):
        lines = lines_in(file)
        if sum(map(is_first_of_run, lines)) > 1:
            raise ValueError(f"{file} holds several runs: experiments.record.runs_of reads them")
        found += lines
    return Run(in_time(found))


def runs_of(path: str | Path) -> list[Run]:
    """the Runs of one output, in its order: a real run's directory is one; a file is one from each `run` event on,
    which a simulation of several runs writes one after another, each counting its time from 0"""
    if Path(path).is_dir():
        return [read(path)]
    runs: list[list[line.Line]] = [[]]
    for x in lines_in(path):
        if is_first_of_run(x) and runs[-1]:
            runs.append([])
        runs[-1].append(x)
    return [Run(in_time(lines)) for lines in runs if lines]
