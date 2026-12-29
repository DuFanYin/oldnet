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

from experiments import record

FINDING, LOADING, CATCHING_UP = 0, 1, 2
PARTS = ("finding", "loading", "catching_up")


@dataclass
class Stall:
    since: float
    next: int                       # the request's step that its last stage was not through
    until: float = math.nan         # nan: the run's record ends first
    behind: int = 0                 # the most steps that a shard was behind its stage; a shard with no node, by all
    pulls: int = 0                  # the most weights to come at once: a node on a shard that its storage lacks, and
                                    # a shard that no node is on


@dataclass
class Recovery:
    request: tuple                  # (requester, number); number 0: no line named it
    begins: float
    parts: list = field(default_factory=list)   # [(since, part)], no two in a row of the same part
    ends: float = math.nan          # every shard has a node and none is behind, or the request was over first (nan:
                                    # the run's record ends first)
    next_token: float = math.nan    # the request's first token at or after `ends`
    stalls: list = field(default_factory=list)  # [Stall], one after another from `begins`
    is_timed: bool = True

    def spent(self, until):
        """seconds in each part, up to its end or, of one that did not end, `until`"""
        end = self.ends if self.ends == self.ends else until
        spent = [0.0, 0.0, 0.0]
        for (since, part), (to, _) in zip(self.parts, [*self.parts[1:], (end, None)], strict=True):
            spent[part] += to - since
        return spent

    @property
    def pulls(self):
        return max((stall.pulls for stall in self.stalls), default=0)

    @property
    def behind(self):
        return max((stall.behind for stall in self.stalls), default=0)


@dataclass(slots=True, eq=False)
class _Node:
    runs: bool = False
    stopped: bool = False
    ready: bool = False
    shard: int = -1
    asks: int = -1                  # the requester whose request its lane computes
    through: int = -1               # the step of that request its KV cache includes
    shards: tuple = ()              # the shards whose weights its storage holds
    tables: tuple = ()              # the stages whose tables it holds

    def computes(self):
        return self.runs and not self.stopped and self.ready

    def comes(self):
        return self.runs and not self.stopped and not self.ready and self.shard >= 0


class _Running:
    """What the nodes whose processes run add up to, kept as each one changes: a record of a large run has a line a
    node many times over, so no line is answered by going through the nodes."""

    def __init__(self, shards, stages):
        self.count = self.stopped = 0
        self.pulling = 0                                # on a shard that their storage lacks
        self.asking = defaultdict(int)                  # by requester: whose lane computes its request
        self.storing, self.with_tables = [0] * shards, [0] * stages    # by shard, by stage: whose storage holds it
        self.table_stages = set()                       # the stages that have tables: those a node said it holds
        self.on, self.coming = [0] * shards, [0] * shards              # by shard: on it; on their way to it
        self.computing = [set() for _ in range(shards)]                # by shard: the nodes that can compute on it
        self.empty = set(range(shards))                 # the shards that none can compute on, as last asked
        self.changed = set()                            # the shards whose nodes that can compute changed since

    def add(self, node, sign=1):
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

    def has_lost_more(self):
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

    def best(self, shard, requester):
        """the step of the requester's request that a node computing on the shard is through (-1: none)"""
        return max((node.through for node in self.computing[shard] if node.asks == requester), default=-1)


@dataclass
class _Asked:
    number: int = 0
    through: list = field(default_factory=list)     # by stage: the step each of its shards had a node through
    recovery: Recovery | None = None


# The events of a node that change what it counts for here. A KV cache made from a snapshot is through the snapshot's
# step as one that computed it is (`installed`).
_OF_A_NODE = frozenset(("start", "assigned", "ready", "storage", "request_started", "dropped", "step_done",
                        "installed"))


def recoveries(run):
    """the run's recoveries, in the order they began"""
    shards, per_stage, stages = run.shards, run.per_stage, run.stages
    nodes = [_Node() for _ in range(run.node_count)]
    running = _Running(shards, stages)
    asked, found = {}, []       # by requester: its request under way
    was_whole = False
    cuts, away = set(), set()   # the cuts not healed; the requesters stopped

    def over(requester, time):
        """the requester's request is under way no more"""
        request = asked.pop(requester, None)
        if request and request.recovery:
            request.recovery.ends = request.recovery.stalls[-1].until = time

    def look(time, went_on=None):
        """went_on: the requester whose request this line took further"""
        nonlocal was_whole
        lost_more, empty = running.has_lost_more(), running.empty
        was_whole = was_whole or not empty
        if not (was_whole and empty) and not any(request.recovery for request in asked.values()):
            return
        can_compute = running.count >= shards and all(running.storing) and \
            all(running.with_tables[stage] for stage in running.table_stages)
        untimed = bool(cuts) or running.stopped > 0 or not can_compute
        pulls = running.pulling + running.on.count(0)
        comes = any(running.coming[shard] for shard in empty)
        for requester, request in asked.items():
            recovery, begins = request.recovery, False
            if recovery is None:
                if not (was_whole and empty):
                    continue
                recovery = request.recovery = Recovery((requester, request.number), time)
                found.append(recovery)
                begins = True
            behind = max((request.through[shard // per_stage] - running.best(shard, requester)
                          for shard in range(shards)), default=0)
            part = (LOADING if comes else FINDING) if empty else CATCHING_UP if behind > 0 else None
            if part is None:
                recovery.ends = recovery.stalls[-1].until = time
                request.recovery = None
                continue
            if not recovery.parts or recovery.parts[-1][1] != part:
                recovery.parts.append((time, part))
            if begins or lost_more or went_on == requester:
                if recovery.stalls:
                    recovery.stalls[-1].until = time
                recovery.stalls.append(Stall(time, request.through[-1] + 1))
            stall = recovery.stalls[-1]
            stall.behind, stall.pulls = max(stall.behind, behind), max(stall.pulls, pulls)
            recovery.is_timed = recovery.is_timed and not untimed and requester not in away and \
                running.asking[requester] > 0

    for x in run.lines:
        kind, values, went_on = x.kind, x.values, None
        if x.speaker == "run":
            if kind == "cut":
                cuts.add(values["id"])
            elif kind == "heal":
                cuts.discard(values["id"])
            elif kind in ("stop", "cont") and "requester" in values:
                (away.add if kind == "stop" else away.discard)(values["requester"])
            elif kind == "off" and "requester" in values:
                over(values["requester"], x.time)
            elif kind in ("off", "stop", "cont") and values.get("node", len(nodes)) < len(nodes):
                node = nodes[values["node"]]
                running.add(node, -1)
                if kind == "off":
                    node.runs = node.ready = False
                else:
                    node.stopped = kind == "stop"
                running.add(node)
            else:
                continue
        elif x.speaker.startswith("requester "):
            requester = values.get("requester")
            if kind == "request":
                over(requester, x.time)
                asked[requester] = _Asked(values.get("request", 0), [-1] * stages)
            elif requester in asked and kind == "token":
                asked[requester].number = values["request"]
                went_on = requester
                for recovery in found:      # the token that follows a recovery's end
                    if recovery.request[0] == requester and recovery.ends <= x.time and \
                            recovery.next_token != recovery.next_token:
                        recovery.next_token = x.time
            elif requester in asked and kind == "done":
                over(requester, x.time)
            else:
                continue
        elif x.is_counts or kind not in _OF_A_NODE or x.number >= len(nodes):
            continue
        else:
            node = nodes[x.number]
            running.add(node, -1)
            if kind == "start":
                nodes[x.number] = node = _Node(runs=True)
            elif kind == "assigned":
                node.shard, node.ready = values["shard"], False
            elif kind == "ready":
                node.shard, node.ready = values["shard"], True
            elif kind == "storage":
                node.shards, node.tables = tuple(values["shards"]), tuple(values.get("tables", ()))
            elif kind == "request_started":
                node.asks, node.through = values["requester"], -1
                if node.asks in asked:
                    asked[node.asks].number = values["request"]
            elif kind == "dropped":
                node.through = -1
            else:
                node.through = values["step"]
            running.add(node)
            request = asked.get(node.asks)
            if kind == "step_done" and request and node.computes():
                stage = node.shard // per_stage
                least = min(running.best(shard, node.asks)
                            for shard in range(stage * per_stage, (stage + 1) * per_stage))
                if least > request.through[stage]:
                    request.through[stage], went_on = least, node.asks
        look(x.time, went_on)
    for recovery in found:
        recovery.request = (recovery.request[0], recovery.request[1] or
                            next((number for (r, number) in run.requests if r == recovery.request[0]), 0))
    return found


def last_time(run):
    """when the run's requests were over, or of a run that does not say, its last line's time"""
    return run.ended if run.ended == run.ended else run.lines[-1].time if run.lines else 0.0


def main():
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
                print(output, found.request[1], f"{found.begins:.3f}",
                      *(f"{s:.3f}" for s in found.spent(last_time(run))), f"{token:.3f}" if token == token else "",
                      moves, found.pulls, found.behind, int(found.is_timed), sep="\t")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
