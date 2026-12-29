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
from dataclasses import dataclass, field
from pathlib import Path

from common import line

# How a node's events number the two all-reduces that are not one of a stage's own (protocol/base/names.h;
# tests/experiments/record/test_record.py holds this copy to it).
HANDOFF_ALLREDUCE, HEAD_ALLREDUCE = 254, 255

# What whoever runs the experiment does to a run: a fault begins with one of these.
FAULTS = ("off", "stop", "cut", "corrupt", "hang", "forget", "unreadable")


def outputs(path):
    """the files an output stands for: itself, or a run directory's, the experiment's first"""
    path = Path(path)
    if not path.is_dir():
        return [path]

    def numbered(pattern):
        return sorted(path.glob(pattern), key=lambda log: int("".join(c for c in log.stem if c.isdigit()) or 0))

    return [log for log in [path / "run.log"] if log.exists()] + numbered("node*.log") + numbered("requester*.log")


def lines_in(path):
    """the Lines of one file, in its own order"""
    with open(path, errors="replace") as f:
        return [x for x in map(line.read, f) if x]


def in_time(lines):
    """the Lines in the order of their times; those of one time in the order given"""
    return sorted(lines, key=lambda x: x.time)


def lines_of(paths):
    """the Lines of the outputs, in the order of their times; those of one time in the order of the files, and of
    one file in its own"""
    return in_time([x for path in paths for x in lines_in(path)])


def is_first_of_run(x):
    return x.speaker == "run" and x.kind == "run"


@dataclass(slots=True)
class Step:
    """One step of a request as one node computed it to its end."""
    node: int
    shard: int
    request: tuple          # (requester, number)
    step: int
    started: float          # the protocol asked the compute side for it
    ended: float = math.nan
    waits: list = field(default_factory=list)   # (all-reduce, from, until): the step waited for its sum

    @property
    def handoff_wait(self):
        """for the handoff of the stage before"""
        return sum(until - since for allreduce, since, until in self.waits if allreduce == HANDOFF_ALLREDUCE)

    @property
    def allreduce_waits(self):
        """at its stage's own all-reduces and the head's: (how long in all, how many)"""
        own = [until - since for allreduce, since, until in self.waits if allreduce != HANDOFF_ALLREDUCE]
        return sum(own), len(own)

    @property
    def rest(self):
        """computing, or waiting for the node's core"""
        return self.ended - self.started - sum(until - since for _, since, until in self.waits)


@dataclass(slots=True)
class Request:
    requester: int
    number: int
    asked: float            # its requester began to ask
    prompt: int             # tokens
    ask: int = 0            # which of its requester's requests it is, from 1 (0: its requester said no `request`)
    tokens: list = field(default_factory=list)  # when its requester had each
    values: list = field(default_factory=list)  # the tokens (None: of a record whose `token` does not say)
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
    parts          [(time, values)]: the parts of its recoveries that the simulator timed"""

    def __init__(self, lines):
        self.lines = lines
        self.run, self.end, self.ended = {}, {}, math.nan
        self.requests, self.steps = {}, defaultdict(list)
        self.is_asked_for_certain = {}  # by request: its requester's own line named it
        self.shards_of, self.moves, self.ready, self.pulled = defaultdict(list), [], [], []
        self.installed = []
        self.faults, self.off, self.counts, self.counts_after_end = [], {}, defaultdict(list), defaultdict(dict)
        self.expected, self.bound, self.problems, self.parts, self.wrong = {}, {}, [], [], []
        asks = self.asks = defaultdict(list)
        at = {}                         # by node: [its shard, the request it computes, its step under way]
        for x in lines:
            kind, values, time = x.kind, x.values, x.time
            if kind == "wrong":
                self.wrong.append((time, x.speaker, values["text"]))
                continue
            if x.speaker == "run":
                if kind == "run":
                    self.run = dict(values)
                elif kind == "end":
                    self.end, self.ended = dict(values), time
                elif kind == "expected":
                    self.expected[values["requester"], values["ask"]] = values["tokens"]
                elif kind == "bound":
                    self.bound = dict(values)
                elif kind == "problem":
                    self.problems.append((time, values["kind"], values["text"]))
                elif kind == "part":
                    self.parts.append((time, values))
                else:
                    self.faults.append((time, kind, values))
                    if kind == "off" and "node" in values:
                        self.off[values["node"]] = time
                    elif kind == "on":
                        self.off.pop(values.get("node"), None)
                continue
            if x.speaker.startswith("requester "):
                if kind == "request":
                    asks[values["requester"]].append((time, values.get("prompt", 0)))
                elif kind == "token":
                    request = self.request_of((values["requester"], values["request"]), asks, own=True)
                    request.tokens.append(time)
                    request.values.append(values.get("value"))
                elif kind == "done":
                    self.request_of((values["requester"], values["request"]), asks, own=True).done = time
                continue
            node = x.number
            if x.is_counts:
                self.counts[node].append((time, kind, values))
                if self.end:
                    self.counts_after_end[node][kind] = values
                continue
            state = at.setdefault(node, [-1, None, None])
            if kind == "start":
                state[:] = [-1, None, None]
            elif kind == "assigned":
                self.shards_of[node].append((time, values["shard"]))
                if values["was"] >= 0:
                    self.moves.append((time, node, values["shard"], values["was"]))
                state[0], state[2] = values["shard"], None
            elif kind == "ready":
                self.ready.append((time, node, values["shard"]))
            elif kind == "pulled":
                if values["done"] == values["of"]:
                    self.pulled.append((time, node, values["shard"]))
            elif kind == "request_started":
                state[1] = (values["requester"], values["request"]) if values["requester"] >= 0 else None
                state[2] = None
                if state[1]:
                    self.request_of(state[1], asks)
            elif kind == "dropped":
                state[2] = None
            elif kind == "installed":
                self.installed.append((time, node, values["step"]))
            elif kind == "step_started":
                state[2] = Step(node, state[0], state[1], values["step"], time)
            elif state[2] is None or values.get("step") != state[2].step:
                continue                # an event of a step that did not start here: a step taken from the log
            elif kind == "allreduce_started":
                state[2].waits.append((values["allreduce"], time, math.nan))
            elif kind == "allreduce_done":
                allreduce, since, _ = state[2].waits[-1]
                state[2].waits[-1] = (allreduce, since, time)
            elif kind == "step_done":
                state[2].ended = time
                self.steps[state[2].request, state[2].step].append(state[2])
                state[2] = None
        for request in self.requests.values():      # heard of before its requester's first `request` was read
            if request.asked != request.asked and asks[request.requester]:
                request.asked, request.prompt = asks[request.requester][0]
                request.ask = 1
        self.stages = self.run.get("stages", 0)
        self.per_stage = self.run.get("shards_per_stage", 0)
        self.shards = self.stages * self.per_stage
        self.node_count = self.run.get("nodes", 0)
        self.chunk = self.run.get("chunk", 0)
        self.stops = bool(self.run.get("stops", 0))

    def request_of(self, name, asks, own=False):
        """The Request of this name, made when first heard of. It is the one its requester began to ask last: a
        requester asks a request at a time, and says `request` before it has the request's number. own: the line
        that names it is its requester's, whose lines are in the order it wrote them, so that is certain. A node's
        line is another process's, with its own time to the millisecond: the request it names may be one whose
        `request` is read only after it, and what a node's line gave, the requester's own line corrects."""
        asked, prompt = asks[name[0]][-1] if asks[name[0]] else (math.nan, 0)
        if name not in self.requests:
            self.requests[name] = Request(name[0], name[1], asked, prompt, len(asks[name[0]]))
            self.is_asked_for_certain[name] = own
        elif own and not self.is_asked_for_certain[name]:
            request = self.requests[name]
            request.asked, request.prompt, request.ask = asked, prompt, len(asks[name[0]])
            self.is_asked_for_certain[name] = True
        return self.requests[name]

    def expected_tokens(self, request):
        """the tokens the request is to give (None: the run does not say)"""
        return self.expected.get((request.requester, request.ask))

    def stage_of(self, shard):
        return shard // self.per_stage

    def home_shard(self, node):
        """the shard a node starts on (protocol/base/layout.h)"""
        return node % self.shards

    def prompt_steps(self, request):
        """how many steps the request's prompt is, a chunk a step"""
        return math.ceil(request.prompt / self.chunk) if self.chunk else 0

    def first_fault(self):
        """when the first fault began (None: the run has none)"""
        return next((time for time, kind, _ in self.faults if kind in FAULTS), None)


def read(*paths):
    """the Run of these outputs. ValueError when one of them holds several runs: runs_of reads those."""
    found = []
    for file in (file for path in paths for file in outputs(path)):
        lines = lines_in(file)
        if sum(map(is_first_of_run, lines)) > 1:
            raise ValueError(f"{file} holds several runs: experiments.record.runs_of reads them")
        found += lines
    return Run(in_time(found))


def runs_of(path):
    """the Runs of one output, in its order: a real run's directory is one; a file is one from each `run` event on,
    which a simulation of several runs writes one after another, each counting its time from 0"""
    if Path(path).is_dir():
        return [read(path)]
    runs = [[]]
    for x in lines_in(path):
        if is_first_of_run(x) and runs[-1]:
            runs.append([])
        runs[-1].append(x)
    return [Run(in_time(lines)) for lines in runs if lines]
