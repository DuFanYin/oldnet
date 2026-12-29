"""The recoveries of a run, from its record: each from when a shard has no node that can compute, while a request is
asked and not answered, until every shard has one again and none is behind its stage; and how long it was in each of
its three parts.

  uv run -m experiments.record.recoveries a.events runs/runtime/<run> ...      a line a recovery

  finding       a shard has no node, and no node is on its way to a shard that has none
  loading       a node is on its way to such a shard: it pulls the shard's weights, or loads them
  catching_up   every shard has a node, and the nodes of a shard are through fewer steps of the request than their
                stage was through before

A node can compute on a shard when its process runs and is not stopped, it is on the shard, and it has said `ready`
since it came there. It is on its way to a shard when it runs, is not stopped, is on the shard and is not ready. A
recovery is of one request: several requests that are under way when a shard is lost recover each.

Within a recovery the request stalls: a stall is from when it lost something or last went on (a token came to its
requester, or a stage was through a further step of it) until the next of these. A bound on how long a recovery may
take (the run's event `bound`) is held to each stall, as the simulator's oracle holds it (experiments/record/
verdict.py). No bound holds while a path of the network is cut, a process is stopped, or the nodes that run cannot
compute a request at all: such a recovery is not timed."""

import argparse
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field

from common import line
from experiments import record

FINDING, LOADING, CATCHING_UP = 0, 1, 2
PARTS = ("finding", "loading", "catching_up")


@dataclass
class Stall:
    since: float
    next: int  # the request's step that its last stage was not through
    until: float = math.nan  # nan: the run's record ends first
    behind: int = 0  # the most steps that a shard was behind its stage; a shard with no node, by all
    pulls: int = 0  # the most weights to come at once: a node on a shard that its storage lacks, and
    # a shard that no node is on


@dataclass
class Recovery:
    request: record.RequestName  # number 0: no line named it
    begins: float
    parts: list[tuple[float, int]] = field(default_factory=list)  # (since, part), no two in a row of the same part
    ends: float = math.nan  # every shard has a node and none is behind, or the request was over first (nan:
    # the run's record ends first)
    next_token: float = math.nan  # the request's first token at or after `ends`
    stalls: list[Stall] = field(default_factory=list)  # one after another from `begins`
    is_timed: bool = True

    def end(self, time: float) -> None:
        self.ends = self.stalls[-1].until = time

    def spent(self, until: float) -> list[float]:
        """seconds in each part, up to its end or, of one that did not end, `until`"""
        end = self.ends if self.ends == self.ends else until
        spent = [0.0, 0.0, 0.0]
        for (since, part), (to, _) in zip(self.parts, [*self.parts[1:], (end, None)], strict=True):
            spent[part] += to - since
        return spent

    @property
    def pulls(self) -> int:
        return max((stall.pulls for stall in self.stalls), default=0)

    @property
    def behind(self) -> int:
        return max((stall.behind for stall in self.stalls), default=0)


@dataclass(slots=True, eq=False)
class _Node:
    runs: bool = False
    stopped: bool = False
    ready: bool = False
    shard: int = -1
    asks: int = -1  # the requester whose request its lane computes
    through: int = -1  # the step of that request its KV cache includes
    shards: tuple[int, ...] = ()  # the shards whose weights its storage holds
    tables: tuple[int, ...] = ()  # the stages whose tables it holds

    def computes(self) -> bool:
        return self.runs and not self.stopped and self.ready

    def comes(self) -> bool:
        return self.runs and not self.stopped and not self.ready and self.shard >= 0


class _Running:
    """What the nodes whose processes run add up to, kept as each one changes: a record of a large run has a line a
    node many times over, so no line is answered by going through the nodes."""

    def __init__(self, shards: int, stages: int) -> None:
        self.count = self.stopped = 0
        self.pulling = 0  # on a shard that their storage lacks
        self.asking: defaultdict[int, int] = defaultdict(int)  # by requester: whose lane computes its request
        self.storing, self.with_tables = [0] * shards, [0] * stages  # by shard, by stage: whose storage holds it
        self.table_stages: set[int] = set()  # the stages that have tables: those a node said it holds
        self.on, self.coming = [0] * shards, [0] * shards  # by shard: on it; on their way to it
        self.computing: list[set[_Node]] = [set() for _ in range(shards)]  # by shard: the nodes that can compute on it
        self.empty = set(range(shards))  # the shards that none can compute on, as last asked
        self.changed: set[int] = set()  # the shards whose nodes that can compute changed since

    def add(self, node: _Node, sign: int = 1) -> None:
        """counts a node in, or with sign -1 out: around each change of it"""
        if not node.runs:
            return
        self.count += sign
        self.stopped += sign * node.stopped
        self.asking[node.asks] += sign
        for shard in node.shards:
            self.storing[shard] += sign
        for stage in node.tables:
            self.with_tables[stage] += sign
        self.table_stages.update(node.tables)
        shard = node.shard
        if shard < 0:
            return
        self.on[shard] += sign
        self.pulling += sign * (shard not in node.shards)
        self.coming[shard] += sign * node.comes()
        if node.computes():
            (self.computing[shard].add if sign > 0 else self.computing[shard].discard)(node)
            self.changed.add(shard)

    def has_lost_more(self) -> bool:
        """brings `empty` up to date: whether a shard came to be empty since this was last asked"""
        lost_more = False
        for shard in self.changed:
            if self.computing[shard]:
                self.empty.discard(shard)
            elif shard not in self.empty:
                self.empty.add(shard)
                lost_more = True
        self.changed.clear()
        return lost_more

    def best(self, shard: int, requester: int) -> int:
        """the step of the requester's request that a node computing on the shard is through (-1: none)"""
        return max((node.through for node in self.computing[shard] if node.asks == requester), default=-1)


@dataclass
class _Asked:
    number: int = 0
    through: list[int] = field(default_factory=list)  # by stage: the step each of its shards had a node through
    recovery: Recovery | None = None


class _Reader:
    """Reads a run's Lines for its recoveries: a method for each kind of event that says where a node or a request is,
    and after each such line what it made of the requests under way (_look)."""

    def __init__(self, run: record.Run) -> None:
        self.shards, self.per_stage, self.stages = run.shards, run.per_stage, run.stages
        self.nodes = [_Node() for _ in range(run.node_count)]
        self.running = _Running(run.shards, run.stages)
        self.asked: dict[int, _Asked] = {}  # by requester: its request under way
        self.found: list[Recovery] = []
        self.was_whole = False  # every shard had a node that can compute, once
        self.cuts: set[int] = set()  # those not healed
        self.stopped_requesters: set[int] = set()

    def read(self, x: line.Line) -> None:
        went_on = None  # the requester whose request this line took further
        if x.speaker == "run":
            if x.kind not in self.OF_THE_RUN:
                return
            self.OF_THE_RUN[x.kind](self, x)
        elif x.speaker.startswith("requester "):
            if x.kind not in self.OF_A_REQUESTER:
                return
            went_on = self.OF_A_REQUESTER[x.kind](self, x)
        elif x.kind in self.OF_A_NODE and x.number < len(self.nodes):
            self.running.add(self.nodes[x.number], -1)
            self.OF_A_NODE[x.kind](self, x)
            node = self.nodes[x.number]
            self.running.add(node)
            if x.kind == "step_done":
                went_on = self._stage_went_on(node)
        else:
            return
        self._look(x.time, went_on)

    def _cut(self, x: line.Line) -> None:
        self.cuts.add(x.values["id"])

    def _heal(self, x: line.Line) -> None:
        self.cuts.discard(x.values["id"])

    def _off(self, x: line.Line) -> None:
        if "requester" in x.values:
            self._over(x.values["requester"], x.time)
        elif node := self._node_named(x):
            self.running.add(node, -1)
            node.runs = node.ready = False

    def _stop(self, x: line.Line) -> None:
        if "requester" in x.values:
            self.stopped_requesters.add(x.values["requester"])
        elif node := self._node_named(x):
            self.running.add(node, -1)
            node.stopped = True
            self.running.add(node)

    def _cont(self, x: line.Line) -> None:
        if "requester" in x.values:
            self.stopped_requesters.discard(x.values["requester"])
        elif node := self._node_named(x):
            self.running.add(node, -1)
            node.stopped = False
            self.running.add(node)

    def _node_named(self, x: line.Line) -> _Node | None:
        number = x.values.get("node", len(self.nodes))
        return self.nodes[number] if number < len(self.nodes) else None

    def _request(self, x: line.Line) -> None:
        requester = x.values["requester"]
        self._over(requester, x.time)
        self.asked[requester] = _Asked(x.values.get("request", 0), [-1] * self.stages)

    def _token(self, x: line.Line) -> int | None:
        requester: int = x.values["requester"]
        if requester not in self.asked:
            return None
        self.asked[requester].number = x.values["request"]
        for recovery in self.found:  # the token that follows a recovery's end
            has_next = recovery.next_token == recovery.next_token
            if recovery.request[0] == requester and recovery.ends <= x.time and not has_next:
                recovery.next_token = x.time
        return requester

    def _done(self, x: line.Line) -> None:
        self._over(x.values["requester"], x.time)

    def _over(self, requester: int, time: float) -> None:
        """the requester's request is under way no more"""
        request = self.asked.pop(requester, None)
        if request and request.recovery:
            request.recovery.end(time)

    def _start(self, x: line.Line) -> None:
        self.nodes[x.number] = _Node(runs=True)

    def _assigned(self, x: line.Line) -> None:
        node = self.nodes[x.number]
        node.shard, node.ready = x.values["shard"], False

    def _ready(self, x: line.Line) -> None:
        node = self.nodes[x.number]
        node.shard, node.ready = x.values["shard"], True

    def _storage(self, x: line.Line) -> None:
        node = self.nodes[x.number]
        node.shards, node.tables = tuple(x.values["shards"]), tuple(x.values.get("tables", ()))

    def _request_started(self, x: line.Line) -> None:
        node = self.nodes[x.number]
        node.asks, node.through = x.values["requester"], -1
        if node.asks in self.asked:
            self.asked[node.asks].number = x.values["request"]

    def _dropped(self, x: line.Line) -> None:
        self.nodes[x.number].through = -1

    def _through(self, x: line.Line) -> None:
        """a KV cache made from a snapshot is through the snapshot's step as one that computed it is"""
        self.nodes[x.number].through = x.values["step"]

    def _stage_went_on(self, node: _Node) -> int | None:
        """The requester of the request that a node computed a step of, if each shard of the node's stage has now a
        node through a further step of it."""
        request = self.asked.get(node.asks)
        if not request or not node.computes():
            return None
        stage = node.shard // self.per_stage
        of_stage = range(stage * self.per_stage, (stage + 1) * self.per_stage)
        least = min(self.running.best(shard, node.asks) for shard in of_stage)
        if least <= request.through[stage]:
            return None
        request.through[stage] = least
        return node.asks

    def _look(self, time: float, went_on: int | None) -> None:
        """Begins a recovery of each request under way when a shard is lost, and brings those under way up to date."""
        lost_more, empty = self.running.has_lost_more(), self.running.empty
        self.was_whole = self.was_whole or not empty
        is_lost = self.was_whole and bool(empty)
        if not is_lost and not any(request.recovery for request in self.asked.values()):
            return
        is_timed = self._is_timed()
        pulls = self.running.pulling + self.running.on.count(0)
        for requester, request in self.asked.items():
            if request.recovery is None:
                if not is_lost:
                    continue
                request.recovery = Recovery((requester, request.number), time)
                self.found.append(request.recovery)
            recovery, behind = request.recovery, self._behind(requester, request)
            part = self._part(behind)
            if part is None:
                recovery.end(time)
                request.recovery = None
                continue
            if not recovery.parts or recovery.parts[-1][1] != part:
                recovery.parts.append((time, part))
            if not recovery.stalls or lost_more or went_on == requester:
                if recovery.stalls:
                    recovery.stalls[-1].until = time
                recovery.stalls.append(Stall(time, request.through[-1] + 1))
            stall = recovery.stalls[-1]
            stall.behind, stall.pulls = max(stall.behind, behind), max(stall.pulls, pulls)
            if not is_timed or requester in self.stopped_requesters or self.running.asking[requester] == 0:
                recovery.is_timed = False

    def _is_timed(self) -> bool:
        """whether a bound holds for a recovery now, as far as the network and the nodes go"""
        running = self.running
        can_compute = (
            running.count >= self.shards
            and all(running.storing)
            and all(running.with_tables[stage] for stage in running.table_stages)
        )
        return can_compute and not self.cuts and not running.stopped

    def _behind(self, requester: int, request: _Asked) -> int:
        """the most steps of the request that a shard is behind its stage"""
        return max(
            (
                request.through[shard // self.per_stage] - self.running.best(shard, requester)
                for shard in range(self.shards)
            ),
            default=0,
        )

    def _part(self, behind: int) -> int | None:
        """the part that a recovery is in, its shards behind by so many steps (None: it is over)"""
        if self.running.empty:
            return LOADING if any(self.running.coming[shard] for shard in self.running.empty) else FINDING
        return CATCHING_UP if behind > 0 else None

    # by who says it: the kinds of events, and what each does
    OF_THE_RUN = {"cut": _cut, "heal": _heal, "off": _off, "stop": _stop, "cont": _cont}
    OF_A_REQUESTER = {"request": _request, "token": _token, "done": _done}
    OF_A_NODE = {
        "start": _start,
        "assigned": _assigned,
        "ready": _ready,
        "storage": _storage,
        "request_started": _request_started,
        "dropped": _dropped,
        "step_done": _through,
        "installed": _through,
    }


def recoveries(run: record.Run) -> list[Recovery]:
    """the run's recoveries, in the order they began"""
    reader = _Reader(run)
    for x in run.lines:
        reader.read(x)
    for recovery in reader.found:
        requester, number = recovery.request
        recovery.request = requester, number or next((n for (r, n) in run.requests if r == requester), 0)
    return reader.found


def last_time(run: record.Run) -> float:
    """when the run's requests were over, or of a run that does not say, its last line's time"""
    return run.ended if run.ended == run.ended else run.lines[-1].time if run.lines else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("outputs", nargs="+", help="a file of a simulation's events, or a real run's directory")
    args = parser.parse_args()
    print("run", "request", "begins", *PARTS, "next_token", "moves", "pulls", "behind", "timed", sep="\t")
    for output in args.outputs:
        for run in record.runs_of(output):
            for found in recoveries(run):
                until = found.ends if found.ends == found.ends else last_time(run)
                token = found.next_token - found.ends
                moves = sum(found.begins <= time <= until for time, _, _, _ in run.moves)
                print(
                    output,
                    found.request[1],
                    f"{found.begins:.3f}",
                    *(f"{s:.3f}" for s in found.spent(last_time(run))),
                    f"{token:.3f}" if token == token else "",
                    moves,
                    found.pulls,
                    found.behind,
                    int(found.is_timed),
                    sep="\t",
                )
    sys.stdout.flush()


if __name__ == "__main__":
    main()
