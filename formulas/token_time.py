"""A decode token's time, by one formula, with any of the optimizations on (none: the core).

A token's step goes stage by stage: each stage's stretches of compute between its all-reduces, the all-reduces, the
handoff to the next stage; then the head, and the token back to stage 0. A node has one core: every datagram taken in,
every call and every tick takes it first, the compute only when it is free (device/core.h), so the compute's stretches
are drawn out to 1 / (1 - rho).

  token = model + core + own (the stage's own all-reduces) + hop (to the next stage) + token (back to stage 0) + head
          + loss + parity
  model, the stages' steps but what each still computes once it has given its output (its tail): the next stage's input
  is on its way meanwhile

  own, a whole all-reduce, no ask kept:  W + max(q, (n - 1) partial_sum - W) + partial_sum + top
      W the last of P asks that come at any time of a period, q behind the others' partial sums on the producer's link
      when it is not full; when it is full (n partial_sum over a period), the backlog of the others' partial sums, as a
      period's asks leave it: with k producers asked in turn W is longer, and it no shorter; top the latest of
      n pieces' way
  own, asks kept:                         n partial_sum + top
  in slices:                              two rounds of n slices, not waiting to be asked
  parity                                  each slice's copy leaves behind the rest of its round. The first round's come
      as the node waits for the second: the core has nothing else then. The second's take it from the compute that
      follows; those that come before the round's last slice do not, so all of them are a bound
  loss, asks kept                         an ask lost is said again T later, and waits for none: what a step's own
      all-reduces take is asked for a step before it is produced, what a stage's step begins with steps ahead. A slice
      lost is there by its copy, a round later (slices.repeated_ms); one lost twice is asked for again after T. Of a
      value of several pieces, two lost of a run are known lost as the run's parity comes, and asked for a max jitter
      after. The stage output is taken with what the handoff's first round brings: it has that round to spare

Each term is told apart by what the time goes to (ITEMS), so that the same token can be laid beside the simulation's
account of it (account) and the model's list of what a value's way is made of.

The world is the profile's (the stages' reads and ops, their all-reduces, a stage's output, the head, the rows of
the tables, the protocol's work a datagram, a piece, a tick and a call) on the device's core and storage and the
network's spec (the device's lines), its datagrams the plan's format.
"""

import math
from dataclasses import dataclass, field

from . import facts, link, slices

NAMES = ("kept_asks", "allreduce_slices", "parity")
# A decode token measured on the target layout's simulation, 320 nodes, no loss: every optimization on, every one off.
# The one place they are: every section that reckons with a token's time takes it of here
MEASURED_DEFAULT_S = 6.51
MEASURED_CORE_S = 11.77
CB_MS = 0.05  # a compute's answer reaches the protocol up to this long later, at random: the simulation's
MAX_WAKEUP_DELAY_MS = 1.0  # a wakeup a node asks for comes at most this long after its time (Timing::max_wakeup_delay)

# Two factors that are not derived, both only of a token with no ask kept: how many periods until a node of stage 0 has
# the token, asked of 2 P candidates one a period, those that ask the first to have it told so (fitted to runs of a
# small layout); how many times over the head's input leaves before the last that asks has it (its source is not known)
FOUND_PERIODS = 1.6
HEAD_QUEUED = 1.4

# What a token's time goes to: the compute; the protocol's and the kernel's work on the core, the compute waiting for
# it; from a value produced until its producer begins to provide it; its bytes behind others on the uplink; its bytes on
# the links; the way, of several at once the last by its jitter; what was lost, until it is there again
ITEMS = ("compute", "work", "know", "queue", "bytes", "way", "repair")


class Term(dict):
    """ms, by item"""

    def __add__(s, o):
        return Term({k: s.get(k, 0.0) + o.get(k, 0.0) for k in ITEMS if k in s or k in o})

    def __rmul__(s, n):
        return Term({k: n * v for k, v in s.items()})

    @property
    def ms(s):
        return sum(s.values())


@dataclass
class World:
    G: int
    P: int
    k: int = 1
    d: float = 20.0  # ms: the delay one way
    j: float = 2.0  # ms: the jitter's mean
    up_mbit: float = 20.0  # Mbit/s
    down_mbit: float = 100.0
    loss: float = 0.0
    tick: float = 25.0  # ms
    msg: float = 0.0  # ms of the core: a datagram taken in that says something, a piece taken in, a call, a tick
    pc: float = 0.0
    call: float = 0.0
    tk: float = 0.0
    cb: float = CB_MS
    allreduces: list = field(default_factory=list)  # by stage: its own all-reduces' bytes
    c: list = field(default_factory=list)  # by stage: a stretch of compute, ms
    tail: list = field(default_factory=list)  # by stage: what of its last stretches comes after it has given its
                                              # output, ms
    stage_output: int = 0
    partial_sum: int = 0
    headin: int = 0
    head_ms: float = 0.0
    rows: float = 0.0  # stage 0's rows of the tables, read of the storage
    hp: int = 0  # bytes on the wire beside a piece, and of a datagram that asks beside its asks
    ha: int = 0
    an: int = 28  # an ask's bytes
    piece: int = 896
    mtu: int = 1280
    ahead: int = 2  # steps whose inputs are asked for at once

    @property
    def A(s):
        return 2 * (s.d + 2 * s.j) + s.tick

    @property
    def T(s):  # asked again as it goes: the first tick after A
        return s.tick * math.ceil(s.A / s.tick)

    def pieces(s, b):
        return max(1, math.ceil(b / s.piece))

    def wire(s, b):
        return b + s.pieces(b) * s.hp

    def l(s, b):  # noqa: E743  ms of the uplink
        return b * 8 / s.up_mbit / 1e3


def rows_ms():
    """The rows stage 0 reads of its tables for a token: an access of the storage each."""
    p, dev = facts.profile(), facts.device()
    b = p["rows_embd"] * p["row_embd_bytes"] + p["rows_ple"] * p["row_ple_bytes"]
    return (p["rows_embd"] + p["rows_ple"]) * dev["storage_ms"] + b / dev["storage_mbs"] / 1e3


def target(k=1, loss=0.0):
    """The profile's layout, k nodes a shard."""
    p, dev, plan = facts.profile(), facts.device(), facts.plan()
    G = int(p["stages"])
    ms = [a + b for a, b in zip(p["stage_ms"], p["stage_ops_ms"], strict=True)]
    allreduces = [[own + added for own, added in p["allreduce"][g]] for g in range(G)]
    c = [m / (len(a) + (2 if g < G - 1 else 1)) for g, (m, a) in enumerate(zip(ms, allreduces, strict=True))]
    into = dev["core"][0] / 1e6
    return World(
        G,
        facts.layout()[1],
        k,
        d=dev["link_delay_ms"],
        j=dev["link_jitter_ms"],
        up_mbit=dev["link_up_mbit"],
        down_mbit=dev["link_down_mbit"],
        loss=loss,
        tick=plan.settings["tick_ms"],
        msg=into + facts.core_ms(p["work_message"]),
        pc=into + facts.core_ms(p["work_piece_in"]),
        call=facts.core_ms(p["work_call"]),
        tk=facts.core_ms(p["work_tick"]),
        allreduces=allreduces,
        c=c,
        tail=p["stage_tail_ms"],
        stage_output=int(p["handed_bytes"]),
        partial_sum=int(p["partial_bytes"]),
        headin=int(p["head_in_bytes"]),
        head_ms=p["head_ms"],
        rows=rows_ms(),
        hp=link.piece_beside_bytes(),
        ha=link.asking_bytes(0),
        an=int(plan.format["ask_bytes"]),
        piece=int(plan.format["piece_bytes"]),
        mtu=int(plan.format["min_mtu"]),
    )


def two_lost(pieces, p):
    """two or more lost of a run of so many pieces and its parity: what the parity does not make up for"""
    m = pieces + 1
    return 1 - (1 - p) ** m - m * p * (1 - p) ** (m - 1)


def late(pieces, span, each, twice, once, again):
    """So many pieces asked for over `span`, each lost with the odds `each`: how likely any is, and how much later the
    last comes then. One lost is there `once` after it was asked for; `twice`, one lost of those had again: `again`."""
    lam = pieces * each
    if lam <= 0:
        return 0.0, 0.0
    a, e, pr = 1 - math.exp(-lam), 0.0, math.exp(-lam)
    for N in range(1, 300):
        pr *= lam / N
        e += pr * max(0.0, once - span + span * N / (N + 1))
    return a, e / a + (1 - math.exp(-lam * twice)) * again


class Token:
    """The terms of a token of the world w, ms by item, with the optimizations `on` (of NAMES)."""

    def __init__(s, w, on=()):
        s.w = w
        s.kept, sliced, s.parity = (x in on for x in NAMES)
        P, T, s.n = w.P, w.T, w.P - 1
        n = s.n
        dn = w.mtu * 8 / w.down_mbit / 1e3  # the receiver's downlink
        s.says = Term(way=w.d + w.j, bytes=dn, work=w.msg)  # one way, a datagram that says something; a piece
        s.gives = Term(way=w.d + w.j, bytes=dn, work=w.pc)
        s.top = Term(way=w.d + 2 * w.j * n / P, bytes=dn, work=w.pc)  # ... of n pieces at once, the last
        # from a stretch's end to what it produced being there to give: the answer's way to the protocol, the last of P,
        # a call
        s.made = Term(work=w.call + w.cb * P / (P + 1))
        # what a node sends a period beside pieces (asks and answers), and its share of the uplink
        s.polls = 2 * ((w.ahead - (w.ahead - 1) * w.tick / T) * P + 2 + n) * (T / 1000 if s.kept else 1)
        s.beta = min(0.5, s.polls * w.l(w.ha + w.an) / T)
        s.partial_sum, s.H = s.on_link(w.partial_sum), s.on_link(w.stage_output)
        s.slice = w.l(w.partial_sum / P + w.hp) / (1 - s.beta)
        s.full = min(1.0, n * s.partial_sum / T)  # how busy an uplink is at an all-reduce of whole partial sums
        # the last of P asks that come at any time of a period. With k nodes a shard: each shard goes on with the first
        # of its k that has all, and each asks one of a partial sum's k producers a period, in turn
        least = 1 - math.exp(math.lgamma(1 + 1 / w.k) + math.lgamma(P + 1) - math.lgamma(P + 1 + 1 / w.k))
        s.W = T * (w.k + 1) / 2 * least
        s.behind = s.partial_sum * math.sqrt(math.pi * n / 8) * s.full  # the others' on the producer's link, not full
        # in slices only where asks are kept (protocol::make_group_config), and by the rule
        # (protocol::is_slicing_sooner): what they save the uplink, a datagram at its most, past a one-way delay
        max_overhead_bytes = w.mtu - w.piece
        whole = n * w.l(w.partial_sum + w.pieces(w.partial_sum) * max_overhead_bytes)
        saved = whole - 2 * n * w.l(w.partial_sum / P + max_overhead_bytes)
        s.cut = sliced and s.kept and saved > w.d + 2 * w.j
        s.round = Term(bytes=n * s.slice) + s.top
        s.large = sum(b > w.piece for a in w.allreduces for b in a)

    def on_link(s, b):
        return s.w.l(s.w.wire(b)) / (1 - s.beta)

    def terms(s):
        return dict(
            model=Term(compute=s.compute()),
            core=s.core(),
            own=s.own(),
            hop=s.hop(),
            token=s.says if s.kept else Term(know=FOUND_PERIODS * s.w.T) + s.says,
            head=s.head(),
            loss=Term(repair=s.loss() if s.w.loss else 0.0),
            parity=Term(work=s.parities() * s.w.pc if s.parity else 0.0),
        )

    def compute(s):
        ends = [2] * (s.w.G - 1) + [1]  # a stage's stretches beside its all-reduces
        return sum((len(a) + e) * x for a, e, x in zip(s.w.allreduces, ends, s.w.c, strict=True))

    def core(s):
        """what comes to a node whose own values have come, while the others' are on their way"""
        w = s.w
        rho = min(0.8, s.polls / w.T * w.msg + w.tk / w.tick)
        drawn_out = Term(work=s.compute() * rho / (1 - rho), compute=w.rows)
        return drawn_out + sum(len(a) + 1 for a in w.allreduces) * s.made

    def own(s):
        w, n = s.w, s.n
        if s.cut:
            one = Term(work=w.call) + 2 * s.round
        elif s.kept:
            one = Term(bytes=n * s.partial_sum) + s.top
        else:  # the link full: the backlog, of the period the asks before it come in with one producer a partial sum
            backlog = (n - 1) * s.partial_sum - w.T * w.P / (w.P + 1)
            one = Term(know=s.W, queue=max(s.behind, backlog), bytes=s.partial_sum) + s.top
        out = s.large * one
        for b in (b for a in w.allreduces for b in a if b <= w.piece):
            out += (Term(bytes=n * w.l(b + w.hp)) + s.top) if s.kept else (Term(know=s.W) + s.gives)
        return out

    def hop(s):
        w = s.w
        if not s.kept:
            one = Term(know=w.T, queue=s.behind, bytes=s.H) + s.gives
        elif s.cut:
            one = Term(bytes=s.H + w.P * s.slice, work=w.call) + s.top + s.round
        else:
            one = Term(bytes=s.H + w.P * s.partial_sum) + s.top
        return (w.G - 1) * one + Term(compute=-sum(min(x, s.H) for x in w.tail[:-1]))

    def head(s):
        w = s.w
        out = Term(compute=w.head_ms) + s.made + 3 * s.says
        if s.kept:
            return out + Term(bytes=(w.G - 1) * s.on_link(w.headin))
        group = max(1, math.ceil((w.G - 1) / w.P)) * w.P
        return out + Term(know=w.T + s.W, bytes=HEAD_QUEUED * group * s.on_link(w.headin))

    def loss(s):
        w, P, n, p = s.w, s.w.P, s.n, s.w.loss
        trips = 2 * s.says.ms
        again = w.T + trips + (0 if s.kept else w.tick * s.full)
        # ... of a run whose parity came with two of it missing: a max jitter, and the wakeup asked for then
        by_parity = 2 * w.j + MAX_WAKEUP_DELAY_MS / 2 + trips
        # an all-reduce: its values, the pieces of each, the time they are asked for over; in slices two rounds one
        # after the other, each of which waits for its own lost
        if s.cut:
            values, pieces, span, rounds = 2 * P * n, 1, n * s.slice, 2
        else:
            values, pieces, span, rounds = P * n, w.pieces(w.partial_sum), n * s.partial_sum if s.kept else s.W, 1
        each = (p * p if pieces == 1 else (pieces + 1) * p * p / 2) if s.parity else p
        once = by_parity if s.parity and pieces > 1 else again
        any_late, any_ms = late(values / rounds * pieces, span, each, p, once, again)
        own_late, own_ms = late(values / rounds / P * pieces, span, each, p, once, again)
        free = (1 - own_late) / (1 - own_late + any_late)  # no node late as the round begins
        own = rounds * (free * any_late * any_ms + (1 - free) * own_late * own_ms)
        # the stage output, of any of the P
        if s.parity and s.kept:
            stage_output_late = 1 - (1 - two_lost(w.pieces(w.stage_output), p)) ** P
            to_spare = P * s.slice + s.top.ms - s.gives.ms if s.cut else 0.0
            stage_output_ms = by_parity - to_spare
        else:
            asked = P * w.pieces(w.stage_output) * (1 if s.kept else 0.5)
            stage_output_late, stage_output_ms = late(asked, 1e-3 if s.kept else w.T, p, p, again, again)
        asked = values * pieces * P / n
        partial_sums_late, partial_sums_ms = late(asked, span if s.kept else 2 * w.T, each, p, once, again)
        hop = stage_output_late * stage_output_ms + (1 - stage_output_late) * partial_sums_late * partial_sums_ms
        had_by_copy = slices.repeated_ms(P, s.slice, w.d, 2 * w.j, p) if s.cut and s.parity else 0.0
        return s.large * own + (w.G - 1) * hop + (s.large + w.G - 1) * had_by_copy

    def parities(s):
        """Those a node of each stage takes in as it computes, in a token: a run of at most so many pieces to one node
        has one after it (link.max_parity_group; a value of one piece, itself again); of slices, the second round's."""
        w, run = s.w, link.max_parity_group()
        of = lambda b: s.n if (s.cut and b > w.piece) else s.n * math.ceil(w.pieces(b) / run)  # noqa: E731
        handoff_parities = of(w.partial_sum) + math.ceil(w.pieces(w.stage_output) / run)
        return sum(sum(of(b) for b in a) + (handoff_parities if g else 0) for g, a in enumerate(w.allreduces))


def token(w, on=()):
    return Token(w, on).terms()


def total_s(d):
    return sum(t.ms for t in d.values()) / 1e3


def by_item(d):
    return [sum(t.get(i, 0.0) for t in d.values()) / 1e3 for i in ITEMS]


def account(d):
    """the token as the simulation's account divides it: computing or waiting for the core; from a stage's end to the
    next one's step asked, and its wait for the handoff's sum; at its own all-reduces, the head's among them; what was
    lost"""
    of = lambda *names: sum(d[x].ms for x in names) / 1e3  # noqa: E731
    return of("model", "core", "parity"), of("hop", "token"), of("own", "head"), of("loss")


def uplink_ms(w, tokens=1):
    """what a middle stage's node has its uplink in use for in a step of so many tokens, every optimization on: its
    slices of its own all-reduces and of two handoffs, and its output, each with its parity"""
    slices = 2 * len(w.allreduces[1]) * (w.P - 1) + w.P + w.P - 1
    return w.l(slices * link.sent_bytes(tokens * w.partial_sum / w.P) + link.sent_bytes(tokens * w.stage_output))


def main():
    G, P, S = facts.layout()
    facts.print_heading(f"{G} x {P}, no loss; seconds")
    w = target()
    numbers = lambda v: ",".join(f"{x:.2f}" for x in v)  # noqa: E731
    over = lambda a, b: f"{(a / b - 1) * 100:+.1f}%"  # noqa: E731
    facts.say("message_ms", f"{w.msg:.3f}", "a datagram that says something: the kernel's and the protocol's work")
    facts.say("piece_ms", f"{w.pc:.3f}", "a piece")
    facts.say("rows_ms", f"{w.rows:.1f}", "stage 0's rows of the tables, a token's")
    for k in (1, 2):
        facts.say(f"default_k{k}_s", f"{total_s(token(target(k), NAMES)):.2f}", "every optimization on")
    d = token(w, NAMES)
    facts.say("default_measured_s", f"{MEASURED_DEFAULT_S:.2f}", "... measured, 320 nodes")
    facts.say("default_off", over(total_s(d), MEASURED_DEFAULT_S), "the formula against it")
    facts.say("default_account_s", numbers(account(d)[:3]), "compute and core; between stages; own and the head")
    facts.say("default_items_s", numbers(by_item(d)), " ".join(ITEMS))
    facts.say("default_parity_s", f"{d['parity'].ms / 1e3:.2f}", "a bound")
    facts.say("default_no_parity_s", f"{total_s(token(w, [x for x in NAMES if x != 'parity'])):.2f}")
    for p in (0.001, 0.01):
        lost = token(target(loss=p), NAMES)["loss"].ms
        facts.say(f"default_loss_{p:g}_s", f"{lost / 1e3:.2f}", "that share of the datagrams lost: more")
    facts.say("slice_ms", f"{w.l(w.partial_sum / P + w.hp):.2f}", "a slice on the link up")
    facts.say("handed_ms", f"{w.l(w.wire(w.stage_output)):.1f}", "what a stage hands on")
    facts.say("head_in_ms", f"{w.l(w.wire(w.headin)):.1f}", "the head's input")
    up = uplink_ms(w)
    facts.say("link_up_a_token_ms", f"{up:.0f}", "a middle stage's node has its link up in use")
    facts.say("link_up_share", f"{up / MEASURED_DEFAULT_S / 10:.1f}%", "... of a token's time")
    for k in (1, 2):
        facts.say(f"core_k{k}_s", f"{total_s(token(target(k))):.2f}", "every optimization off")
    d = token(w)
    facts.say("core_measured_s", f"{MEASURED_CORE_S:.2f}", "... measured, 320 nodes")
    facts.say("core_off", over(total_s(d), MEASURED_CORE_S), "the formula against it")
    facts.say("core_account_s", numbers(account(d)[:3]), "compute and core; between stages; own and the head")
    facts.say("core_items_s", numbers(by_item(d)), " ".join(ITEMS))


if __name__ == "__main__":
    main()
