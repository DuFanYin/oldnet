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

What it is reckoned from (TokenInputs) is the profile's (the stages' reads and ops, their all-reduces, a stage's output,
the head, the rows of the tables, the protocol's work a datagram, a piece, a tick and a call) on the device's core and
storage and the network's spec (the device's lines), its datagrams the plan's format.
"""

import dataclasses
import math
from collections.abc import Collection
from dataclasses import dataclass, field

from . import facts, link, slices

NAMES = ("kept_asks", "allreduce_slices", "parity")
# A decode token measured on the target layout's simulation, 320 nodes, no loss: every optimization on, every one off.
# The one place they are: every section that reckons with a token's time takes it of here
MEASURED_DEFAULT_S = 6.53
MEASURED_CORE_S = 12.38


def decode_s() -> float:
    """A decode token, every optimization on: as measured of the research's layout, by the formula of another."""
    return MEASURED_DEFAULT_S if facts.spec() is facts.RESEARCH else total_s(token(target(), NAMES))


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


class Term(dict[str, float]):
    """ms, by item"""

    def __add__(self, o: Term) -> Term:
        return Term({k: self.get(k, 0.0) + o.get(k, 0.0) for k in ITEMS if k in self or k in o})

    def __rmul__(self, n: int) -> Term:
        return Term({k: n * v for k, v in self.items()})

    @property
    def ms(self) -> float:
        return sum(self.values())


@dataclass
class TokenInputs:
    """What a token's time is reckoned from: the layout, the network, the core's costs, and by stage what a step does"""

    G: int
    P: int
    k: int = 1
    d: float = 20.0  # ms: the delay one way
    spread: float = 0.0  # ms: the pairs' delays one way are within so much of d, evenly (0: one delay for all)
    j: float = 2.0  # ms: the jitter's mean
    up_mbit: float = 20.0  # Mbit/s
    down_mbit: float = 100.0
    loss: float = 0.0
    burst: float = 1.0  # the datagrams lost on a link come in runs of so many on average (1: each on its own)
    tick: float = 25.0  # ms
    msg: float = 0.0  # ms of the core: a datagram taken in that says something, a piece taken in, a call, a tick
    pc: float = 0.0
    call: float = 0.0
    tk: float = 0.0
    cb: float = CB_MS
    allreduces: list[list[int]] = field(default_factory=list)  # by stage: its own all-reduces' bytes
    c: list[float] = field(default_factory=list)  # by stage: a stretch of compute, ms
    # by stage: what of its last stretches comes after it has given its output, ms
    tail: list[float] = field(default_factory=list)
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
    def A(self) -> float:
        return 2 * (self.d + 2 * self.j) + self.tick

    @property
    def T(self) -> float:  # asked again as it goes: the first tick after A
        return self.tick * math.ceil(self.A / self.tick)

    def pieces(self, b: int) -> int:
        return max(1, math.ceil(b / self.piece))

    def wire(self, b: int) -> int:
        return b + self.pieces(b) * self.hp

    def uplink_ms(self, b: float) -> float:
        """so many bytes on the uplink"""
        return b * 8 / self.up_mbit / 1e3


def rows_ms() -> float:
    """The rows stage 0 reads of its tables for a token: an access of the storage each."""
    p, dev = facts.profile(), facts.device()
    b = p["rows_embd"] * p["row_embd_bytes"] + p["rows_ple"] * p["row_ple_bytes"]
    return (p["rows_embd"] + p["rows_ple"]) * dev["storage_ms"] + b / dev["storage_mbs"] / 1e3


def target(k: int = 1, loss: float = 0.0, tokens: int = 1, burst: float = 1.0) -> TokenInputs:
    """The profile's layout, k nodes a shard; tokens: a step of so many, a prompt's chunk (each value so many times the
    bytes, but the head's input: a step makes one token at the most)."""
    p, dev, plan = facts.profile(), facts.device(), facts.plan()
    G = int(p["stages"])
    more = [(tokens - 1) * t for t in p["stage_token_ms"]]
    ms = [a + b + c for a, b, c in zip(p["stage_ms"], p["stage_ops_ms"], more, strict=True)]
    allreduces = [[tokens * (own + added) for own, added in p["allreduce"][g]] for g in range(G)]
    c = [m / (len(a) + (2 if g < G - 1 else 1)) for g, (m, a) in enumerate(zip(ms, allreduces, strict=True))]
    into = dev["core"][0] / 1e6
    return TokenInputs(
        G,
        facts.layout()[1],
        k,
        d=dev["link_delay_ms"],
        j=dev["link_jitter_ms"],
        up_mbit=dev["link_up_mbit"],
        down_mbit=dev["link_down_mbit"],
        loss=loss,
        burst=burst,
        tick=plan.settings["tick_ms"],
        msg=into + facts.core_ms(p["work_message"]),
        pc=into + facts.core_ms(p["work_piece_in"]),
        call=facts.core_ms(p["work_call"]),
        tk=facts.core_ms(p["work_tick"]),
        allreduces=allreduces,
        c=c,
        tail=p["stage_tail_ms"],
        stage_output=tokens * int(p["handed_bytes"]),
        partial_sum=tokens * int(p["partial_bytes"]),
        headin=int(p["head_in_bytes"]),
        head_ms=p["head_ms"],
        rows=tokens * rows_ms(),
        hp=link.piece_beside_bytes(),
        ha=link.asking_bytes(0),
        an=int(plan.format["ask_bytes"]),
        piece=int(plan.format["piece_bytes"]),
        mtu=int(plan.format["min_mtu"]),
    )


def two_lost(pieces: int, p: float, burst: float = 1.0) -> float:
    """two or more lost of a run of so many pieces and its parity: what the parity does not make up for. burst: the
    datagrams lost on a link come in runs of so many on average (Gilbert's model), so a run begins at p / burst of them:
    two runs among these, or one that goes on to the next"""
    m, begins = pieces + 1, p / burst
    two_runs = 1 - (1 - begins) ** m - m * begins * (1 - begins) ** (m - 1)
    return 1 - (1 - two_runs) * (1 - begins * (1 - 1 / burst)) ** (m - 1)


def late(pieces: float, span: float, each: float, twice: float, once: float, again: float) -> tuple[float, float]:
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
    """The terms of a token of these inputs, ms by item, with the optimizations `on` (of NAMES)."""

    def __init__(self, inputs: TokenInputs, on: Collection[str] = ()) -> None:
        self.inputs = inputs
        self.kept, sliced, self.parity = (x in on for x in NAMES)
        P, T, self.n = inputs.P, inputs.T, inputs.P - 1
        n = self.n
        dn = inputs.mtu * 8 / inputs.down_mbit / 1e3  # the receiver's downlink
        # one way: a datagram that says something; a piece; of n pieces at once, the last
        self.says = Term(way=inputs.d + inputs.j, bytes=dn, work=inputs.msg)
        self.provides = Term(way=inputs.d + inputs.j, bytes=dn, work=inputs.pc)
        # ... the last of n ways whose delays differ: of n drawn evenly within the spread, the longest
        longest = inputs.spread * (n - 1) / (n + 1)
        self.top = Term(way=inputs.d + longest + 2 * inputs.j * n / P, bytes=dn, work=inputs.pc)
        # from a stretch's end to what it produced being there to give: the answer's way to the protocol, the last of P,
        # a call
        self.produced = Term(work=inputs.call + inputs.cb * P / (P + 1))
        # what a node sends a period beside pieces (asks and answers), and its share of the uplink
        steps_asked = inputs.ahead - (inputs.ahead - 1) * inputs.tick / T
        self.polls = 2 * (steps_asked * P + 2 + n) * (T / 1000 if self.kept else 1)
        self.beta = min(0.5, self.polls * inputs.uplink_ms(inputs.ha + inputs.an) / T)
        self.partial_sum, self.H = self.on_link(inputs.partial_sum), self.on_link(inputs.stage_output)
        self.slice = inputs.uplink_ms(inputs.partial_sum / P + inputs.hp) / (1 - self.beta)
        self.full = min(1.0, n * self.partial_sum / T)  # how busy an uplink is at an all-reduce of whole partial sums
        # the last of P asks that come at any time of a period. With k nodes a shard: each shard goes on with the first
        # of its k that has all, and each asks one of a partial sum's k producers a period, in turn
        least = 1 - math.exp(math.lgamma(1 + 1 / inputs.k) + math.lgamma(P + 1) - math.lgamma(P + 1 + 1 / inputs.k))
        self.W = T * (inputs.k + 1) / 2 * least
        # the others' on the producer's link, not full
        self.behind = self.partial_sum * math.sqrt(math.pi * n / 8) * self.full
        # in slices only where asks are kept (protocol::make_group_config), and by the rule
        # (protocol::is_slicing_sooner): what they save the uplink, a datagram at its most, past a one-way delay
        max_overhead_bytes = inputs.mtu - inputs.piece
        whole = n * inputs.uplink_ms(inputs.partial_sum + inputs.pieces(inputs.partial_sum) * max_overhead_bytes)
        saved = whole - 2 * n * inputs.uplink_ms(inputs.partial_sum / P + max_overhead_bytes)
        self.cut = sliced and self.kept and saved > inputs.d + 2 * inputs.j
        self.round = Term(bytes=n * self.slice) + self.top
        self.large = sum(b > inputs.piece for a in inputs.allreduces for b in a)

    def on_link(self, b: int) -> float:
        return self.inputs.uplink_ms(self.inputs.wire(b)) / (1 - self.beta)

    def terms(self) -> dict[str, Term]:
        return dict(
            model=Term(compute=self.compute()),
            core=self.core(),
            own=self.own(),
            hop=self.hop(),
            token=self.says if self.kept else Term(know=FOUND_PERIODS * self.inputs.T) + self.says,
            head=self.head(),
            loss=Term(repair=self.loss() if self.inputs.loss else 0.0),
            parity=Term(work=self.parities() * self.inputs.pc if self.parity else 0.0),
        )

    def compute(self) -> float:
        ends = [2] * (self.inputs.G - 1) + [1]  # a stage's stretches beside its all-reduces
        return sum((len(a) + e) * x for a, e, x in zip(self.inputs.allreduces, ends, self.inputs.c, strict=True))

    def core(self) -> Term:
        """what comes to a node whose own values have come, while the others' are on their way"""
        inputs = self.inputs
        rho = min(0.8, self.polls / inputs.T * inputs.msg + inputs.tk / inputs.tick)
        drawn_out = Term(work=self.compute() * rho / (1 - rho), compute=inputs.rows)
        return drawn_out + sum(len(a) + 1 for a in inputs.allreduces) * self.produced

    def allreduce(self, b: float) -> Term:
        """one of a stage's own all-reduces, of partial sums of so many bytes"""
        inputs, n = self.inputs, self.n
        if b <= inputs.piece:
            if self.kept:
                return Term(bytes=n * inputs.uplink_ms(b + inputs.hp)) + self.top
            return Term(know=self.W) + self.provides
        if self.cut:
            return Term(work=inputs.call) + 2 * self.round
        if self.kept:
            return Term(bytes=n * self.partial_sum) + self.top
        # the link full: the backlog, of the period the asks before it come in with one producer a partial sum
        backlog = (n - 1) * self.partial_sum - inputs.T * inputs.P / (inputs.P + 1)
        return Term(know=self.W, queue=max(self.behind, backlog), bytes=self.partial_sum) + self.top

    def own(self) -> Term:
        out = Term()
        for b in (b for a in self.inputs.allreduces for b in a):
            out += self.allreduce(b)
        return out

    def handoff(self) -> Term:
        """from a stage's output to the next stage's step begun, but what the stage computes meanwhile"""
        inputs = self.inputs
        if not self.kept:
            return Term(know=inputs.T, queue=self.behind, bytes=self.H) + self.provides
        if self.cut:
            return Term(bytes=self.H + inputs.P * self.slice, work=inputs.call) + self.top + self.round
        return Term(bytes=self.H + inputs.P * self.partial_sum) + self.top

    def hop(self) -> Term:
        inputs = self.inputs
        return (inputs.G - 1) * self.handoff() + Term(compute=-sum(min(x, self.H) for x in inputs.tail[:-1]))

    def stages(self, makes_token: bool = True) -> list[tuple[float, float]]:
        """By stage, ms: its own step (the compute drawn out by the core, its all-reduces, and of the last the head if
        the step makes a token), and from its output to the next stage's step begun. With no loss; the parities' work
        is left out. Of a step that makes a token the two add up to the token's terms but its way back to stage 0."""
        inputs, G = self.inputs, self.inputs.G
        rho = min(0.8, self.polls / inputs.T * inputs.msg + inputs.tk / inputs.tick)
        out = []
        for g, a in enumerate(inputs.allreduces):
            stretches = len(a) + (1 if g == G - 1 else 2)
            own = stretches * inputs.c[g] / (1 - rho) + (len(a) + 1) * self.produced.ms
            own += sum(self.allreduce(b).ms for b in a) + (inputs.rows if g == 0 else 0.0)
            if g == G - 1:
                out.append((own + (self.head().ms if makes_token else 0.0), 0.0))
            else:
                out.append((own, self.handoff().ms - min(inputs.tail[g], self.H)))
        return out

    def head(self) -> Term:
        inputs = self.inputs
        out = Term(compute=inputs.head_ms) + self.produced + 3 * self.says
        if self.kept:
            return out + Term(bytes=(inputs.G - 1) * self.on_link(inputs.headin))
        group = max(1, math.ceil((inputs.G - 1) / inputs.P)) * inputs.P
        return out + Term(know=inputs.T + self.W, bytes=HEAD_QUEUED * group * self.on_link(inputs.headin))

    def loss(self) -> float:
        inputs, P, n, p = self.inputs, self.inputs.P, self.n, self.inputs.loss
        trips = 2 * self.says.ms
        again = inputs.T + trips + (0 if self.kept else inputs.tick * self.full)
        # ... of a run whose parity came with two of it missing: a max jitter, and the wakeup asked for then
        by_parity = 2 * inputs.j + MAX_WAKEUP_DELAY_MS / 2 + trips
        # an all-reduce: its values, the pieces of each, the time they are asked for over; in slices two rounds one
        # after the other, each of which waits for its own lost
        if self.cut:
            values, pieces, span, rounds = 2 * P * n, 1, n * self.slice, 2
        else:
            values, pieces, span, rounds = (
                P * n,
                inputs.pieces(inputs.partial_sum),
                n * self.partial_sum if self.kept else self.W,
                1,
            )
        # ... lost for good by its parity: both lost. In runs, the next datagram on the link is lost with one lost: a
        # slice's copy is a round's slices later, a piece's parity within its run of pieces
        goes_on = 1 - 1 / inputs.burst
        if not self.parity:
            each = p
        elif pieces == 1:
            each = p * (p + goes_on ** (n if self.cut else 1))
        elif inputs.burst == 1:
            each = (pieces + 1) * p * p / 2
        else:
            each = two_lost(pieces, p, inputs.burst) / pieces
        once = by_parity if self.parity and pieces > 1 else again
        any_late, any_ms = late(values / rounds * pieces, span, each, p, once, again)
        own_late, own_ms = late(values / rounds / P * pieces, span, each, p, once, again)
        free = (1 - own_late) / (1 - own_late + any_late)  # no node late as the round begins
        own = rounds * (free * any_late * any_ms + (1 - free) * own_late * own_ms)
        # the stage output, of any of the P
        if self.parity and self.kept:
            stage_output_late = 1 - (1 - two_lost(inputs.pieces(inputs.stage_output), p, inputs.burst)) ** P
            to_spare = P * self.slice + self.top.ms - self.provides.ms if self.cut else 0.0
            stage_output_ms = by_parity - to_spare
        else:
            asked = P * inputs.pieces(inputs.stage_output) * (1 if self.kept else 0.5)
            stage_output_late, stage_output_ms = late(asked, 1e-3 if self.kept else inputs.T, p, p, again, again)
        asked = values * pieces * P / n
        partial_sums_late, partial_sums_ms = late(asked, span if self.kept else 2 * inputs.T, each, p, once, again)
        hop = stage_output_late * stage_output_ms + (1 - stage_output_late) * partial_sums_late * partial_sums_ms
        had_by_copy = slices.repeated_ms(P, self.slice, inputs.d, 2 * inputs.j, p) if self.cut and self.parity else 0.0
        return self.large * own + (inputs.G - 1) * hop + (self.large + inputs.G - 1) * had_by_copy

    def parities(self) -> int:
        """Those a node of each stage takes in as it computes, in a token: a run of at most so many pieces to one node
        has one after it (link.max_parity_group; a value of one piece, itself again); of slices, the second round's."""
        inputs, run = self.inputs, link.max_parity_group()

        def of(b: int) -> int:
            return self.n if (self.cut and b > inputs.piece) else self.n * math.ceil(inputs.pieces(b) / run)

        handoff_parities = of(inputs.partial_sum) + math.ceil(inputs.pieces(inputs.stage_output) / run)
        return sum(sum(of(b) for b in a) + (handoff_parities if g else 0) for g, a in enumerate(inputs.allreduces))


def token(inputs: TokenInputs, on: Collection[str] = ()) -> dict[str, Term]:
    return Token(inputs, on).terms()


def total_s(d: dict[str, Term]) -> float:
    return sum(t.ms for t in d.values()) / 1e3


def by_item(d: dict[str, Term]) -> list[float]:
    return [sum(t.get(i, 0.0) for t in d.values()) / 1e3 for i in ITEMS]


def account(d: dict[str, Term]) -> tuple[float, ...]:
    """the token as the simulation's account divides it: computing or waiting for the core; from a stage's end to the
    next one's step asked, and its wait for the handoff's sum; at its own all-reduces, the head's among them; what was
    lost"""
    of = lambda *names: sum(d[x].ms for x in names) / 1e3
    return of("model", "core", "parity"), of("hop", "token"), of("own", "head"), of("loss")


def datagrams_s(inputs: TokenInputs, nodes: int) -> tuple[float, float, float]:
    """What a node sends a second as it decodes, every optimization on: the datagrams that say something (its asks and
    answers); the pieces, on average over the stages; those of its gossip."""
    token = Token(inputs, NAMES)
    pieces = sum(step_sent_bytes(inputs, g) for g in range(inputs.G)) / inputs.G / (inputs.piece + inputs.hp)
    gossip = link.gossip_traffic(nodes)[0] / link.gossip_interval_s()
    return token.polls / inputs.T * 1e3, pieces / total_s(token.terms()), gossip


# ... measured in simulation, 320 nodes: the datagrams a device takes in a second as the request decodes
MEASURED_DATAGRAMS_S = (124, 127)


def first_token_s(prompt: int, chunk_len: int, hands_on_first: bool) -> float:
    """From a prompt of so many tokens at stage 0 to its first token: the chunks go through the stages one behind the
    other. A stage's node begins a chunk once the stage before has handed it on and its own chunk before is done:
    hands_on_first, done once its output is with the next stage (its uplink has the output before the next chunk's
    slices: the most); else once its own step is done (the least). The request's way to the nodes is left out."""
    G = facts.layout()[0]
    chunks = [min(chunk_len, prompt - at) for at in range(0, prompt, chunk_len)]
    free, done = [0.0] * G, 0.0
    for index, tokens in enumerate(chunks):
        came = 0.0
        for g, (own, handoff) in enumerate(Token(target(tokens=tokens), NAMES).stages(index == len(chunks) - 1)):
            done = max(came, free[g]) + own
            free[g] = done + (handoff if hands_on_first else 0.0)
            came = done + handoff
    return done / 1e3


# The first token of prompts of so many tokens, measured in simulation, 320 nodes (seconds from the request's start)
MEASURED_FIRST_S = {8: 13.623, 16: 14.374, 18: 14.841, 64: 18.537, 256: 34.037}


def step_sent_bytes(inputs: TokenInputs, stage: int, tokens: int = 1, head: bool = True) -> float:
    """what a node of the stage sends in a step of so many tokens, every optimization on: its slices of its own
    all-reduces and of the two handoffs, its output, and (head: the step makes a token) the last one's head's input to a
    node of every other stage, of one token; each with its parity"""
    P, last = inputs.P, inputs.G - 1
    large = sum(b > inputs.piece for b in inputs.allreduces[stage])
    slices = 2 * large * (P - 1) + (P if stage < last else 0) + (P - 1 if stage else 0)
    whole = [tokens * b for b in inputs.allreduces[stage] if b <= inputs.piece] * (P - 1)
    if stage < last:
        whole.append(tokens * inputs.stage_output)
    elif head:
        whole += [inputs.headin] * last
    return slices * link.sent_bytes(tokens * inputs.partial_sum / P) + sum(map(link.sent_bytes, whole))


def step_uplink_ms(inputs: TokenInputs, tokens: int = 1) -> float:
    """what a middle stage's node has its uplink in use for in a step of so many tokens"""
    return inputs.uplink_ms(step_sent_bytes(inputs, 1, tokens))


def main() -> None:
    G, P, S = facts.layout()
    facts.print_heading(f"{G} x {P}, no loss; seconds")
    inputs = target()
    numbers = lambda v: ",".join(f"{x:.2f}" for x in v)
    over = lambda a, b: f"{(a / b - 1) * 100:+.1f}%"
    facts.say("message_ms", f"{inputs.msg:.3f}", "a datagram that says something: the kernel's and the protocol's work")
    facts.say("piece_ms", f"{inputs.pc:.3f}", "a piece")
    facts.say("rows_ms", f"{inputs.rows:.1f}", "stage 0's rows of the tables, a token's")
    for k in (1, 2):
        facts.say(f"default_k{k}_s", f"{total_s(token(target(k), NAMES)):.2f}", "every optimization on")
    d = token(inputs, NAMES)
    facts.say("default_measured_s", f"{MEASURED_DEFAULT_S:.2f}", "... measured, 320 nodes")
    facts.say("default_off", over(total_s(d), MEASURED_DEFAULT_S), "the formula against it")
    facts.say("default_account_s", numbers(account(d)[:3]), "compute and core; between stages; own and the head")
    facts.say("default_items_s", numbers(by_item(d)), " ".join(ITEMS))
    facts.say("default_parity_s", f"{d['parity'].ms / 1e3:.2f}", "a bound")
    facts.say("default_no_parity_s", f"{total_s(token(inputs, [x for x in NAMES if x != 'parity'])):.2f}")
    for p in (0.001, 0.01):
        lost = token(target(loss=p), NAMES)["loss"].ms
        facts.say(f"default_loss_{p:g}_s", f"{lost / 1e3:.2f}", "that share of the datagrams lost: more")
    for p, burst in ((0.001, 4), (0.01, 4)):
        lost = token(target(loss=p, burst=burst), NAMES)["loss"].ms
        facts.say(f"default_loss_{p:g}_runs_{burst}_s", f"{lost / 1e3:.2f}", "... lost in runs of so many: more")
    for spread in (10, 20):
        more = total_s(token(dataclasses.replace(inputs, spread=spread), NAMES)) - total_s(d)
        facts.say(
            f"default_spread_{spread}_s", f"{more:.2f}", f"the pairs' delays within {spread} ms of the mean: more"
        )
    says, pieces, gossip = datagrams_s(inputs, S)
    facts.say(
        "datagrams_s", f"{says:.0f},{pieces:.0f},{gossip:.0f}", "a node sends a second: what says, pieces, gossip"
    )
    facts.say("datagrams_all_s", f"{says + pieces + gossip:.0f}", "... in all")
    facts.say("datagrams_measured_s", "{},{}".format(*MEASURED_DATAGRAMS_S), "... a device takes in, measured")
    facts.say("slice_ms", f"{inputs.uplink_ms(inputs.partial_sum / P + inputs.hp):.2f}", "a slice on the link up")
    facts.say("handed_ms", f"{inputs.uplink_ms(inputs.wire(inputs.stage_output)):.1f}", "what a stage hands on")
    facts.say("head_in_ms", f"{inputs.uplink_ms(inputs.wire(inputs.headin)):.1f}", "the head's input")
    up = step_uplink_ms(inputs)
    facts.say("link_up_a_token_ms", f"{up:.0f}", "a middle stage's node has its link up in use")
    facts.say("link_up_share", f"{up / MEASURED_DEFAULT_S / 10:.1f}%", "... of a token's time")
    chunk = int(facts.plan().settings["chunk_len"])
    whole = Token(target(tokens=chunk), NAMES).stages(False)
    facts.say(
        "chunk_stage_s", f"{sum(a + b for a, b in whole) / len(whole) / 1e3:.3f}", f"a chunk of {chunk} on a stage"
    )
    facts.say("chunk_own_most_s", f"{max(a for a, _ in whole) / 1e3:.3f}", "... the stage's own step, the longest")
    facts.say("chunk_step_most_s", f"{max(a + b for a, b in whole) / 1e3:.3f}", "... and handed on, the longest")
    for prompt, measured in MEASURED_FIRST_S.items():
        least, most = (first_token_s(prompt, chunk, x) for x in (False, True))
        facts.say(f"first_token_{prompt}_s", f"{least:.2f},{most:.2f}", "least, most; the request's way in left out")
        facts.say(
            f"first_token_{prompt}_measured_s", f"{measured:.2f}", f"... measured: {measured - most:+.2f} over it"
        )
    for k in (1, 2):
        facts.say(f"core_k{k}_s", f"{total_s(token(target(k))):.2f}", "every optimization off")
    d = token(inputs)
    facts.say("core_measured_s", f"{MEASURED_CORE_S:.2f}", "... measured, 320 nodes")
    facts.say("core_off", over(total_s(d), MEASURED_CORE_S), "the formula against it")
    facts.say("core_account_s", numbers(account(d)[:3]), "compute and core; between stages; own and the head")
    facts.say("core_items_s", numbers(by_item(d)), " ".join(ITEMS))


if __name__ == "__main__":
    main()
