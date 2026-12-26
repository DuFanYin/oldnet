"""A run's faults: what --fault asks for (parse()), the line that says one happened (line(), and happened(), which reads
it back), and the recomputations judged by them (recomputations()): between two faults a request is computed again once
at most, and never with no fault before it.

  kill:I@T                 node I's process killed, not started again
  restart:I@T[-U]          killed at T, started again at U (at once with no U): its storage kept, its memory empty
  wipe:I@T[-U]             the same, its storage emptied before it starts again
  stop:I@T-U               stopped (SIGSTOP) from T to U
  cut:A@T[-U]              from T to U (for good with no U) no datagram between the endpoints A and the rest arrives
  cut:A|B@T[-U]            ... between A and B
  oneway:A|B@T[-U]         ... of A's to B; B's to A do

The simulation's spelling (simulator/cluster/faults.cpp), so that one fault given to both is the same. I: a node or a
set of them, 0-3,7; A and B: sets of endpoints, the nodes and the requesters: r every one, r0 the first."""
import re
from typing import NamedTuple

from emulator.host import fmt_list, parse_list


class Event(NamedTuple):
    t: float        # the device's seconds since the requesters started
    what: str       # of a node: kill, restart, wipe, stop, cont; of a cut: cut, oneway, heal
    which: int      # the node, or the cut's number


class Cut(NamedTuple):
    a: tuple        # the endpoints of one side
    b: tuple        # ... and of the other
    oneway: bool    # a's datagrams to b alone
    said: str       # its two sides as --fault said them


NODE = ("kill", "restart", "wipe", "stop", "cont")
CUT = ("cut", "oneway", "heal")


def endpoints(text, N, requests):
    """the endpoints a set names (ValueError if it names one there is not, or none)"""
    out = set()
    for part in text.split(","):
        if part == "r":
            out |= set(range(N, N + requests))
        elif part.startswith("r"):
            out.add(N + int(part[1:]))
        else:
            out |= set(parse_list(part))
    if not out or min(out) < 0 or max(out) >= N + requests:
        raise ValueError(f"no such endpoint in {text!r}")
    return tuple(sorted(out))


def parse_one(spec, N, requests, no):
    """one --fault: its events, and its cut (None: of a node); no: the number a cut takes"""
    kind, _, rest = spec.partition(":")
    who, _, when = rest.rpartition("@")
    t, _, u = when.partition("-")
    t, u = float(t), float(u) if u else None
    if u is not None and u <= t:
        raise ValueError("it ends before it begins")
    if kind in ("cut", "oneway"):
        a, bar, b = who.partition("|")
        a = endpoints(a, N, requests)
        b = endpoints(b, N, requests) if bar else tuple(i for i in range(N + requests) if i not in a)
        if not b or set(a) & set(b) or (kind == "oneway" and not bar):
            raise ValueError("its sides")
        ends = [] if u is None else [Event(u, "heal", no)]
        return [Event(t, kind, no), *ends], Cut(a, b, kind == "oneway", who)
    ids = parse_list(who)
    if not ids or any(not 0 <= i < N for i in ids):
        raise ValueError(f"no such node of {N}")
    if kind == "kill" and u is None:
        return [Event(t, "kill", i) for i in ids], None
    if kind in ("restart", "wipe"):
        if u is None:
            return [Event(t, kind, i) for i in ids], None
        return [Event(t, "kill", i) for i in ids] + [Event(u, kind, i) for i in ids], None
    if kind == "stop" and u is not None:
        return [Event(t, "stop", i) for i in ids] + [Event(u, "cont", i) for i in ids], None
    raise ValueError("no such fault")


def parse(specs, N, requests=1):
    """the events of --fault's specs in time order, and their cuts, by number (ValueError: what is wrong, with which)"""
    events, cuts = [], []
    for spec in specs:
        try:
            ev, cut = parse_one(spec, N, requests, len(cuts))
        except ValueError as e:
            raise ValueError(f"--fault {spec}: {e} (experiments/run/faults.py: kill:I@T, restart:I@T[-U], "
                             f"wipe:I@T[-U], stop:I@T-U, cut:A[|B]@T[-U], oneway:A|B@T[-U])") from e
        events += ev
        if cut:
            cuts.append(cut)
    return sorted(events), cuts


def line(what, which, cuts, now, log_time):
    """the run's line for events of one kind that happen at once"""
    whom = " ".join(cuts[k].said for k in which) if what in CUT else f"node{'s' * (len(which) > 1)} {fmt_list(which)}"
    return f"  at {now:.1f} s ({log_time:.3f} s in the logs): {what} {whom}"


HAPPENED = re.compile(rf"^\s*at [\d.]+ s \(([\d.]+) s in the logs\): ((?:{'|'.join(NODE + CUT)}) .+)$")


def happened(lines):
    """the faults that happened by a run's lines: [(when, in the logs' time; what and whom)]"""
    return [(float(m[1]), m[2]) for m in map(HAPPENED.match, lines) if m]


STARTS = re.compile(r"^\s*the requesters start at ([\d.]+) s in the logs")


def requests_start(lines):
    """when the requesters started by a run's lines, in the logs' time (a run before they said it to the ms: to 0.1 s);
    None: not said"""
    return next((float(m[1]) for m in map(STARTS.match, lines) if m), None)


# What the nodes' logs say of it (protocol/, runtime/node/node.cpp): an attempt begun, by the coordinator that begins
# it; whom a coordinator takes as absent, for how long already, and hears again; the role taken over and laid down
SAID = r"^\s*([\d.]+) node (\d+): "
ATTEMPT = re.compile(SAID + r"request (\S+): shard (\d+) stalled: attempt (\d+) from (-?\d+)", re.M)
ABSENT = re.compile(SAID + r"(?:takes node (\d+) as absent, for ([\d.]+) s now|hears node (\d+) again)", re.M)
ROLE = re.compile(SAID + r"(?:(takes the coordinator's role over)|steps down for)", re.M)


class Recomputation(NamedTuple):
    t: float            # in the logs' time
    request: str        # its requester's endpoint and number, as the logs name it
    attempt: int
    start: int          # the step after whose checkpoint it starts (-1: from nothing)
    node: int           # the coordinator that began it
    shard: int          # the shard that stalled
    fault: tuple        # the last fault before it: (when, what and whom); None: none
    nth: int            # the how many-th of its request since that fault


def judgements(logs):
    """what the coordinators judged, that counts as a fault: ({(coordinator, node): [(when taken as absent, when heard
    again)]}, {coordinator: [(when it took the role, when it laid it down)]}), an end not seen infinity"""
    absent, roles = {}, {}
    for text in logs.values():
        for t, c, x, ago, again in ABSENT.findall(text):
            spans = absent.setdefault((int(c), int(x or again)), [])
            if x:
                spans.append((float(t) - float(ago), float("inf")))
            elif spans:
                spans[-1] = (spans[-1][0], float(t))
        for t, c, takes in ROLE.findall(text):
            spans = roles.setdefault(int(c), [])
            if takes:
                spans.append((float(t), float("inf")))
            elif spans:
                spans[-1] = (spans[-1][0], float(t))
    return absent, roles


def recomputations(logs, faults):
    """Every recomputation in the nodes' logs ({node: text}) with the last fault before it: the run's own (happened()),
    one that begins or ends; a node the coordinator that begins the attempt takes as absent, from when it took it so;
    and, with two coordinators, the later's taking the role over. An attempt two coordinators begin is one, whichever
    begins it first. A run whose nodes did not say whom they take as absent is judged by the rest."""
    absent, roles = judgements(logs)
    attempts = sorted((float(t), request, int(number), int(start), int(node), int(shard))
                      for text in logs.values() for t, node, request, shard, number, start in ATTEMPT.findall(text))
    out, begun, since = [], {}, {}
    for t, request, number, start, node, shard in attempts:
        if number <= begun.get(request, 0):
            continue
        begun[request] = number
        seen = [f for f in faults if f[0] <= t]
        seen += [(at, f"node {c} takes node {x} as absent") for (c, x), spans in absent.items() if c == node
                 for at, end in spans if at <= t < end]
        holding = [(at, f"node {c} takes the coordinator's role over") for c, spans in roles.items()
                   for at, end in spans if at <= t < end]
        if len(holding) > 1:
            seen.append(max(holding))
        fault = max(seen, default=None)
        last, n = since.get(request, (None, 0))
        since[request] = (fault, n + 1 if fault == last else 1)
        out.append(Recomputation(t, request, number, start, node, shard, fault, since[request][1]))
    return out


def judged(rs):
    """the report's lines on the recomputations rs, and whether each was the first of its request since a fault"""
    bad = [r for r in rs if r.fault is None or r.nth > 1]
    if not rs:
        return ["  recomputations by the fault before them: none"], True
    lines = [f"  recomputations by the fault before them: {len(rs)}, " +
             (f"{len(bad)} NOT the first of its request since a fault" if bad else
              "each the first of its request since a fault")]
    for r in rs:
        after = (f"{r.t - r.fault[0]:.1f} s after the last fault ({r.fault[1]}, at {r.fault[0]:.1f} s)" if r.fault
                 else "NO fault before it")
        lines.append(f"    at {r.t:.1f} s in the logs, request {r.request}: attempt {r.attempt} from step {r.start}, "
                     f"shard {r.shard} stalled, by node {r.node}: {after}" +
                     (f"; number {r.nth} since it" if r.nth > 1 else ""))
    return lines, not bad
