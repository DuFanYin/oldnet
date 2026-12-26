"""A decode token's time, by one formula, with any of the optimizations on (none: the core).

A token's step goes stage by stage: each stage's stretches of compute between its all-reduces, the all-reduces, the
handoff to the next stage; then the head, and the token back to stage 0. A node has one core: every datagram taken in,
every call and every tick takes it first, the compute only when it is free (device/core.h), so the compute's stretches
are drawn out to 1 / (1 - rho).

  token = model + core + own (the stage's own all-reduces) + hop (to the next stage) + token (back to stage 0) + head
          + loss + parity
  model, the stages' steps but what each still computes once it has handed on (its tail): the next stage's input is on
  its way meanwhile

  own, a whole all-reduce, no ask kept:  W + max(q, (n - 1) part (1 + twice) - W) + part + top
      W the last of P asks that come at any time of a period, q behind the others' parts on the maker's link when it is
      not full; when it is full (n part (1 + twice) over a period), the backlog of the others' parts and those given
      twice, as a period's asks leave it: with k makers asked in turn W is longer, and it no shorter; top the latest of
      n pieces' way
  own, asks kept:                         n part + top
  in slices:                              two rounds of n slices, not waiting to be asked
  loss, asks kept                         an ask lost is said again T later. A step asks for what its own all-reduces
      take as its input comes, each other of its stage in one datagram: the first of them waits for one lost. What a
      stage's step begins with is asked for steps ahead, and waits for none. A slice lost is there by its parity, which
      leaves behind the rest of its round; one lost twice is asked for again

The world is the profile's (the stages' reads and ops, their all-reduces, what a stage hands on, the head, the
protocol's work a datagram, a tick and a call) on the device's core and the network's spec (the device's lines).
"""

import math
from dataclasses import dataclass, field

from . import facts, link

NAMES = ("asks_kept", "allreduce_slices", "parity", "asked_once", "last_window_once")
MEASURED_DEFAULT_S = 6.86  # a decode token, every optimization on, measured on the target layout's simulation
MEASURED_CORE_S = 13.9  # ... every optimization off
CB_MS = 0.05  # a compute's answer reaches the protocol up to this long later, at random: the simulation's
ROWS_MS = 8.7  # stage 0's table rows a token, as this formula takes them (not derived here)
VALUE_HEAD = 8  # bytes a value handed on, or the head's input, carries beside its floats, as this formula counts them
PIECE_HEAD, ASK_HEAD = (
    225,
    193,
)  # bytes on the wire beside a piece, and of a datagram with none, as this formula counts them


@dataclass
class World:
    G: int
    P: int
    k: int = 1
    d: float = 20.0  # ms: the delay one way
    j: float = 2.0  # ms: the jitter's mean
    up: float = 20.0  # Mbit/s
    loss: float = 0.0
    tick: float = 25.0  # ms
    msg: float = 0.0  # ms of the core: a datagram taken in, a compute's answer (a call), a tick
    call: float = 0.0
    tk: float = 0.0
    cb: float = CB_MS
    ar: list = field(default_factory=list)  # by stage: its own all-reduces' bytes
    c: list = field(default_factory=list)  # by stage: a stretch of compute, ms
    tail: list = field(default_factory=list)  # by stage: what of its last stretches comes after it has handed on, ms
    hand: int = 0
    part: int = 0
    headin: int = 0
    head_ms: float = 0.0
    rows: float = ROWS_MS
    hp: int = PIECE_HEAD
    ha: int = ASK_HEAD
    an: int = 28  # an ask's bytes
    piece: int = 896
    piece_most: int = 384  # bytes a datagram adds to a piece at the most (device::wire_bytes)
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

    def l(s, b):  # noqa: E743  ms of the link up
        return b * 8 / s.up / 1e3

    def reasks(s, b):  # a window asked on at each half: how many asks more
        n, off, r = s.pieces(b), 0, 0
        while True:
            off += (n - off + 1) // 2
            if off >= n:
                return r
            r += 1


def target(k=1, loss=0.0):
    """The profile's layout, k nodes a shard."""
    p, dev, plan = facts.profile(), facts.device(), facts.plan()
    G = int(p["stages"])
    ms = [a + b for a, b in zip(p["stage_ms"], p["stage_ops_ms"], strict=True)]
    ar = [[own + added for own, added in p["allreduce"][g]] for g in range(G)]
    c = [m / (len(a) + (2 if g < G - 1 else 1)) for g, (m, a) in enumerate(zip(ms, ar, strict=True))]
    i, _, ps, _ = dev["core"]
    of = lambda x: x * ps / 1e9  # noqa: E731  instructions -> ms
    return World(
        G,
        facts.layout()[1],
        k,
        d=dev["link_delay_ms"],
        j=dev["link_jitter_ms"],
        up=dev["link_up_mbit"],
        loss=loss,
        tick=plan.settings["tick_ms"],
        msg=i / 1e6 + of(p["work_message"]),
        call=of(p["work_call"]),
        tk=of(p["work_tick"]),
        ar=ar,
        c=c,
        tail=p["stage_tail_ms"],
        hand=int(p["handed_bytes"]) + VALUE_HEAD,
        part=int(p["partial_bytes"]),
        headin=int(p["head_in_bytes"]) + VALUE_HEAD,
        head_ms=p["head_ms"],
        an=int(plan.format["ask_bytes"]),
        piece=int(plan.format["piece_bytes"]),
        piece_most=int(plan.format["min_mtu"] - plan.format["piece_bytes"]),
    )


def token(w, on=()):
    """The token's terms, ms, with the optimizations `on` (of NAMES)."""
    P, T, p = w.P, w.T, w.loss
    n = P - 1
    kept, slices, parity, once, last = (x in on for x in NAMES)
    s = w.d + w.j + 0.1 + w.msg  # one way: the delay, the jitter's mean, the receiver's link down and core
    top = w.d + 2 * w.j * n / P + 0.1 + w.msg  # ... of n at once, the last
    chi = w.call + w.msg + w.cb * P / (P + 1)  # from a stretch's end to what it made being there to give
    # what a node sends a period beside pieces (asks and answers), and its share of the link up
    polls = 2 * ((w.ahead - (w.ahead - 1) * w.tick / T) * P + 2 + n) * (T / 1000 if once and kept else 1)
    beta = min(0.5, polls * w.l(w.ha + w.an) / T)

    def on_link(b):
        return w.l(w.wire(b) + (0 if last else w.reasks(b) * (2 * w.ha + w.an))) / (1 - beta)

    part, H, sl = on_link(w.part), on_link(w.hand), w.l(w.part / P + w.hp) / (1 - beta)
    u = min(1.0, n * on_link(w.part) / T)  # how busy a link up is at an all-reduce of whole parts
    twice = 0 if last else 0.5 * u  # ... and so the share of a value given twice
    # the last of P asks that come at any time of a period. With k nodes a shard: each shard goes on with the first of
    # its k that has all, and each asks one of a part's k makers a period, in turn
    least = 1 - math.exp(math.lgamma(1 + 1 / w.k) + math.lgamma(P + 1) - math.lgamma(P + 1 + 1 / w.k))
    W = T * (w.k + 1) / 2 * least
    W1 = T * P / (P + 1)  # ... of one maker a part: the period the asks before it come in
    q = part * (1 + twice) * math.sqrt(math.pi * n / 8) * u  # behind the others' on the maker's link, not full
    # the rule (device::allreduce_in_slices): what slices save the link up, each a datagram at its most, past a trip
    cut = slices and n * w.l(w.wire(w.part)) - 2 * n * w.l(w.part / P + w.piece_most) > w.d + 2 * w.j
    # a sum's slice with no ask kept: after m periods a node has 1 + m (m + 1) / 2 of the P
    find = T * (math.ceil((math.sqrt(8 * P - 7) - 1) / 2) + 0.3)
    if cut:
        own = own_period = w.call + (2 * (n * sl + top) if kept else W + sl + s + find)
        vals, pcs, span = 2 * P * n, 1, n * sl if kept else W
    else:
        own = own_period = (n * part + top) if kept else W + q + part + s
        if not kept:  # the link full: the backlog; the core's period below still the wait without it, as checked
            own = W + max(q, (n - 1) * part * (1 + twice) - W1) + part + top
        vals, pcs, span = P * n, w.pieces(w.part), n * part if kept else W
    if kept:
        hop = (H + s + P * sl + (top - s) + w.call + n * sl + top) if cut else H + P * part + top
    else:
        hop = T + H + s + (w.call + find if cut else q)
    small = [b for a in w.ar for b in a if b <= w.piece]
    nb = sum(b > w.piece for a in w.ar for b in a)
    little = sum((n * w.l(b + w.hp) + top) if kept else W + s for b in small)
    group = max(1, math.ceil((w.G - 1) / P)) * P
    tok = s if kept else 1.6 * T + s
    head = (
        w.head_ms
        + chi
        + 3 * s
        + ((w.G - 1) * on_link(w.headin) if kept else T / 2 + 1.4 * group * on_link(w.headin) + T / 2 + W)
    )
    R = T + 2 * s + (0 if kept else w.tick * u)

    def late(pieces, L, each):  # n pieces asked for over a span L, some lost: how likely, how much later the last
        lam = pieces * each
        if lam <= 0:
            return 0.0, 0.0
        a, e, pr = 1 - math.exp(-lam), 0.0, math.exp(-lam)
        for N in range(1, 300):
            pr *= lam / N
            e += pr * max(0.0, R - L + L * N / (N + 1))
        return a, e / a + (1 - math.exp(-lam * p)) * R

    each = (p * p if pcs == 1 else (pcs + 1) * p * p / 2) if parity else p * (1 - twice)
    halves = 2 if cut else 1  # in slices: two rounds one after the other, each waits for its own lost
    p1, e1 = late(vals / halves * pcs, span, each)
    p0, e0 = late(vals / halves / P * pcs, span, each)
    free = (1 - p0) / (1 - p0 + p1) if p1 else 1.0
    la = halves * (free * p1 * e1 + (1 - free) * p0 * e0)
    ph, eh = late(P * w.pieces(w.hand) * (1 if kept else 0.5), 1e-3 if kept else T, 19 * p * p if parity else p)
    pp, ep = late(vals * pcs * P / n, span if kept else 2 * T, each)
    lh = ph * eh + (1 - ph) * pp * ep
    again = mended = 0.0
    if cut and kept:
        between = P * sl + (top - s) + w.call + n * sl + top  # from a step's input to the handoff's sum
        # ... and to its first own sum's slices, by stage
        first = [(between if g else w.rows) + w.c[g] + chi + n * sl + top for g in range(w.G)]
        again = sum((1 - math.exp(-P * n * p)) * max(0.0, T + 2 * s + sl - x) for x in first)
        if parity:  # the slice lost at any place of its round, its parity a round later, the round's last by its jitter
            L, b = n * sl, 2 * w.j / P
            mended = 2 * (nb + w.G - 1) * P * n * p * ((L + b) ** 3 - b**3) / (12 * w.j * L)
    # the core: what comes to a node, whose own values have come, while the others' are on their way
    c = sum((len(a) + (2 if g < w.G - 1 else 1)) * x for g, (a, x) in enumerate(zip(w.ar, w.c, strict=True)))
    period = own_period + w.c[1]
    m = (n * w.pieces(w.part) * twice if not cut else 0) + (0 if last or cut else 6 * n) + polls * period / T
    rho = min(0.8, m * w.msg / period + w.tk / w.tick)
    # the parities a node of each stage takes in a token (a run of at most so many pieces to one node is followed by one,
    # link.parity_run; a value of one piece, by itself again), each a datagram's work on its core, taken as on the
    # stage's way: a bound
    pr = link.parity_run()
    runs = lambda b: 2 * n if (cut and b > w.piece) else n * math.ceil(w.pieces(b) / pr)  # noqa: E731
    par = sum(
        sum(runs(b) for b in a) + (runs(w.part) + math.ceil(w.pieces(w.hand) / pr) if g else 0)
        for g, a in enumerate(w.ar)
    )
    return dict(
        model=c,
        core=c * rho / (1 - rho) + sum(len(a) + 1 for a in w.ar) * chi + w.rows,
        own=nb * own + little,
        hop=(w.G - 1) * hop - sum(min(x, H) for x in w.tail[:-1]),
        token=tok,
        head=head,
        loss=nb * la + (w.G - 1) * lh + again + mended,
        parity=par * w.msg if parity else 0.0,
    )


def main():
    G, P, S = facts.layout()
    facts.head(f"{G} x {P}, no loss; seconds")
    w = target()
    facts.say("message_ms", f"{w.msg:.3f}", "a datagram taken in: the kernel's and the protocol's work on the core")
    for k in (1, 2):
        d = token(target(k), NAMES)
        facts.say(f"default_k{k}_s", f"{sum(d.values()) / 1e3:.2f}", "every optimization on")
    d = token(w, NAMES)
    facts.say("default_compute_core_s", f"{(d['model'] + d['core']) / 1e3:.2f}")
    facts.say("default_between_stages_s", f"{(d['hop'] + d['token']) / 1e3:.2f}")
    facts.say("default_own_head_s", f"{(d['own'] + d['head']) / 1e3:.2f}")
    facts.say("default_parity_s", f"{d['parity'] / 1e3:.2f}", "an upper bound")
    facts.say("default_no_parity_s", f"{sum(token(w, [x for x in NAMES if x != 'parity']).values()) / 1e3:.2f}")
    lost = token(target(loss=0.001), NAMES)["loss"]
    facts.say("default_loss_s", f"{lost / 1e3:.2f}", "one datagram in a thousand lost: more")
    for k in (1, 2):
        facts.say(f"core_k{k}_s", f"{sum(token(target(k)).values()) / 1e3:.2f}", "every optimization off")
    d = token(w)
    facts.say("core_model_s", f"{d['model'] / 1e3:.2f}")
    facts.say("core_core_s", f"{d['core'] / 1e3:.2f}")
    facts.say("core_own_head_s", f"{(d['own'] + d['head']) / 1e3:.2f}")
    facts.say("core_between_stages_s", f"{(d['hop'] + d['token']) / 1e3:.2f}")


if __name__ == "__main__":
    main()
