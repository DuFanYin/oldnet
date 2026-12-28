"""A run's faults: what --fault asks for (parse()), and the sentence a person reads as some happen (describe_events());
what a program reads of them is the run's events (run.Run.happen).

  kill:I@T                 node I's process killed, not restarted
  restart:I@T[-U]          killed at T, restarted at U (at once with no U): its storage kept, its memory empty
  wipe:I@T[-U]             the same, its storage wiped before it restarts
  stop:I@T-U               stopped (SIGSTOP) from T to U
  cut:A@T[-U]              from T to U (for good with no U) no datagram between the endpoints A and the rest arrives
  cut:A|B@T[-U]            the same between A and B alone
  oneway:A|B@T[-U]         the same from A to B alone: B's to A arrive

The simulation's spelling (simulator/cluster/faults.cpp), so that one fault given to both is the same. I: a node or a
set of them, 0-3,7; A and B: sets of endpoints, the nodes and the requesters: r every one, r0 the first."""
from collections.abc import Sequence
from typing import NamedTuple

from common.ranges import fmt_list, parse_list


class Event(NamedTuple):
    t: float        # the device's seconds since the requesters started
    what: str       # of a node: kill, restart, wipe, stop, cont; of a cut: cut, oneway, heal
    which: int      # the node, or the cut's number


class Cut(NamedTuple):
    a: tuple[int, ...]      # the endpoints of one side
    b: tuple[int, ...]      # the endpoints of the other side
    oneway: bool    # a's datagrams to b alone
    given: str       # its two sides as --fault said them


NODE = ("kill", "restart", "wipe", "stop", "cont")
CUT = ("cut", "oneway", "heal")


def endpoints(text: str, N: int, requests: int) -> tuple[int, ...]:
    """the endpoints a set names (ValueError if it names one there is not, or none)"""
    out: set[int] = set()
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


def parse_one(spec: str, N: int, requests: int, no: int) -> tuple[list[Event], Cut | None]:
    """one --fault: its events, and its cut (None: of a node); no: the number a cut takes"""
    kind, _, rest = spec.partition(":")
    who, _, when = rest.rpartition("@")
    begin, _, end = when.partition("-")
    t, u = float(begin), float(end) if end else None
    if u is not None and u <= t:
        raise ValueError("it ends before it begins")
    if kind in ("cut", "oneway"):
        one, bar, other = who.partition("|")
        a = endpoints(one, N, requests)
        b = endpoints(other, N, requests) if bar else tuple(i for i in range(N + requests) if i not in a)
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


def parse(specs: Sequence[str], N: int, requests: int = 1) -> tuple[list[Event], list[Cut]]:
    """the events of --fault's specs in time order, and their cuts, by number (ValueError: what is wrong, with which)"""
    events: list[Event] = []
    cuts: list[Cut] = []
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


def describe_events(what: str, which: Sequence[int], cuts: Sequence[Cut], now: float, log_time: float) -> str:
    """the sentence for events of one kind that happen at once"""
    whom = " ".join(cuts[k].given for k in which) if what in CUT else f"node{'s' * (len(which) > 1)} {fmt_list(which)}"
    return f"  at {now:.1f} s ({log_time:.3f} s in the logs): {what} {whom}"
