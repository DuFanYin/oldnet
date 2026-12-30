"""The link: how long a value is on its way, what a node's uplink carries, a shard's weights pulled, and what the nodes
tell each other as they gossip.

  A         an answer has come by then: two one-way delays and a tick (Timing::retry_interval)
  a         asked again as it goes: the first tick after A
  W         a window: what the uplink sends in two round trips, in whole 64 KiB (Timing::window_bytes)
  t(b)      a value of b bytes in a storage from the ask to all of it: two one-way delays, its read, and its bytes on
            the uplink, a piece a datagram with a background piece's head, a parity every so many
  D(m, j)   j nodes pulling of the m that store it and are there, each of five at once at the most, whose uplinks fill
            its downlink, the next range asked of whoever provides it none. A provider has the next range read while
            one leaves, so its uplink is never still. With the j taking providers apart from each other they share the
            m as far as five each go: j times the shard's bytes over min(m, 5 j) uplinks, all done at once. That is
            the least the last of them takes. While a request goes on the providers' own values of its steps leave
            first: over what is left of an uplink
  pulled    who a node takes: it begins at the storer its place in its stage gives (Placement::start_key_for), counted
            among those it has heard say that they store the shard. As it comes to a block it has heard few of them,
            and the count changes with every answer: the five it takes are as good as drawn. A provider's uplink goes
            in equal parts to those asking it, and a node keeps its five: pulled_s, when each of the j has the whole
            given who took whom; pull_first_heard_s, the same over draws, any five of the m as likely
  the core  what taking a stream of pieces at the downlink's rate takes of it, and giving one at the uplink's
  void      what was asked of a node that says no more is no longer on its way: as long as it is asked again unanswered
            (4 A), two one-way delays at the longest, and what each end hands its link ahead, there and back
            (Timing::provider_slot_expires_after)
  refilled  a storage wiped holds the shards the layout has it hold again (c of them): one after another, and the read
            of the first, its node's own, between, which takes the storage; its stage's tables after, at the same pace
  g         a parity every g pieces at most: where a piece more on the link costs what the repairs it saves take
  silent    a node that does not answer is asked no more once an ask to it is unanswered for 4 A, which the asker sees
            at its next tick (Timing::unresponsive_after)
  a request told  M nodes have it of its requester. A node that has it says so in every datagram: one that hears so,
            in a gossip or in an ask of a value of the request, asks it for the request at once and has it a hop
            later (h: the word, the ask and the request, each a one-way delay, and the request and its mark written).
            Its asks go to the P - 1 others of its stage and rank and to the P of the stage before: a ring (a stage's
            nodes of one rank) has the request 2 h after a gossip reaches a node of it or of the ring after it. The
            last of R rings is reached ln R / l after the M have it, l = M (2 / c) (2 P / N) a ring a second, c a
            gossip's round; past 2 h those reached first tell on, 2 P each: l (x + P (2 / c) x^2) = ln R - 2 l h for
            the x beyond, and every node has the request 2 h + x + 2 h after the M
  gossips   every node gossips with another each C: an ask, and a column of a byte a node from each; it asks once and is
            asked once. What one says has come to all in log3 N + ln ln N gossips one after another, each C and a
            one-way delay: told(N). With a share f of the nodes gone, a gossip with one gone is followed by the next a
            later: C / (1 - f^n) between two that are answered, n the gossips that fit in C
"""

import math
import random
from collections import Counter
from collections.abc import Callable, Collection, Sequence

from . import facts

MAX_PROVIDERS = 5  # ranges of a shard a node asks at once, one of each provider
REQUIRED_WRITERS = 33  # nodes a requester has its request written by (Settings::required_writers)
AGO_UNIT_S = 0.025  # a column's ages are rounded up to so much (protocol::age_unit)
MAX_WAKEUP_DELAY_S = 0.001  # a wakeup a node asks for comes at most this long after its time (Timing::max_wakeup_delay)


def settings() -> dict[str, float]:
    return facts.plan().settings


def fmt() -> dict[str, float]:
    return facts.plan().format


def one_way_delay_s() -> float:
    """the longest a datagram takes: the delay, and its jitter at the most, twice the mean"""
    d = facts.device()
    return (d["link_delay_ms"] + 2 * d["link_jitter_ms"]) / 1e3


def tick_s() -> float:
    return settings()["tick_ms"] / 1e3


def uplink_bps() -> float:
    return facts.device()["link_up_mbit"] * 1e6


def retry_interval_s() -> float:
    return 2 * one_way_delay_s() + tick_s()


def a_s() -> float:
    return tick_s() * math.ceil(retry_interval_s() / tick_s() - 1e-9)


def window_bytes() -> int:
    kb = 2 * uplink_bps() / 8 * 2 * one_way_delay_s() / 1e3
    return max(64, 64 * math.ceil(kb / 64)) * 1024


def piece_beside_bytes() -> int:
    """What a piece, alone in its datagram, has beside it on the wire: its head, IP and UDP."""
    return int(fmt()["piece_header_bytes"] + fmt()["ip_udp_header_bytes"])


def asking_bytes(asks: int = 1) -> int:
    """A datagram that asks: its sender's evidence, a lane's section, its asks, IP and UDP."""
    f = fmt()
    return int(f["min_header_bytes"] + f["lane_record_bytes"] + asks * f["ask_bytes"] + f["ip_udp_header_bytes"])


def wire_bytes(b: float) -> float:
    """A stream's bytes on a link, a piece a datagram, no parity."""
    f = fmt()
    return b / f["piece_bytes"] * (f["piece_bytes"] + piece_beside_bytes())


def sent_bytes(b: float) -> float:
    """A value's bytes on a link as it is sent: its pieces, a datagram each, and a parity a run of them."""
    n, beside = max(1, math.ceil(b / fmt()["piece_bytes"])), piece_beside_bytes()
    return b + n * beside + math.ceil(n / max_parity_group()) * (min(b, fmt()["piece_bytes"]) + beside)


def read_s(b: float) -> float:
    d = facts.device()
    return d["storage_ms"] / 1e3 + b / (d["storage_mbs"] * 1e6)


def value_s(b: float) -> float:
    return 2 * one_way_delay_s() + read_s(b) + wire_bytes(b) * (1 + 1 / max_parity_group()) * 8 / uplink_bps()


def datagram_s() -> float:
    return fmt()["min_mtu"] * 8 / uplink_bps()


def range_bytes() -> float:
    """A range of a shard's weights, as the protocol asks for it."""
    return settings()["range_kb"] * 1024


def on_link_s(shard_bytes: float) -> float:
    """A shard on an uplink in use all along."""
    return wire_bytes(shard_bytes) * 8 / uplink_bps()


HELD_RANGES = 3  # the ranges read for others that a node holds at a time (ReadsForPeers::values_per_priority)


def range_held_s(read_s: float, sent_s: float, retry_s: float, tick: float) -> float:
    """How long a node holds a range that it read for others, from the read's start: until the last scan that finds a
    piece of it waiting for the uplink, or the read's end if none does; then two retry intervals and a tick, until the
    first scan after that. Scans are a tick apart, and the read starts at one (ReadsForPeers::range_held_s)."""
    last_scan_while_sent = math.ceil((read_s + sent_s) / tick - 1) * tick
    in_use_until = max(read_s, last_scan_while_sent)
    return (math.floor((in_use_until + 2 * retry_s + tick) / tick + 1e-9) + 1) * tick


def range_read_s() -> float:
    dev = facts.device()
    return dev["storage_ms"] / 1e3 + range_bytes() / dev["storage_mbs"] / 1e6


def range_s(up_bps: float, read_s: float, retry_s: float, tick: float) -> float:
    """From one range of weights to the next, of one node that gives them: no sooner than the uplink carries it, than
    the storage reads it, and than the node lets go of one of the few that it holds."""
    sent_s = wire_bytes(range_bytes()) * 8 / up_bps
    return max(sent_s, read_s, range_held_s(read_s, sent_s, retry_s, tick) / HELD_RANGES)


def pull_s(m: int, askers: int = 1, shard: float | None = None) -> float:
    """D(m, j)"""
    ranges = (shard or shard_bytes()) / range_bytes()
    of_one = ranges * range_s(uplink_bps(), range_read_s(), retry_interval_s(), tick_s())
    return of_one * askers / min(m, MAX_PROVIDERS * askers)


def pulled_s(givers_of: Sequence[Collection[int]], own: float = 0.0) -> list[float]:
    """Each asker pulling a shard of the givers it took (givers_of[i]: asker i's): a giver's uplink, but for the share
    `own` that its values of a request's steps take, goes in equal parts to those that still ask it, a range with its
    parities; an asker takes of each of its givers what that one gives. When each has the whole."""
    whole = shard_bytes()
    rate = (1 - own) * uplink_bps() / 8 * range_bytes() / sent_bytes(range_bytes())
    left, done, now = [whole] * len(givers_of), [0.0] * len(givers_of), 0.0
    asking = set(range(len(givers_of)))
    while asking:
        shared = Counter(g for i in asking for g in givers_of[i])
        speed = {i: sum(rate / shared[g] for g in givers_of[i]) for i in asking}
        step = min(left[i] / speed[i] for i in asking)
        now += step
        for i in list(asking):
            left[i] -= speed[i] * step
            if left[i] <= whole * 1e-12:
                done[i] = now
                asking.remove(i)
    return done


def pull_first_heard_s(m: int, askers: int, draws: int = 2000) -> tuple[float, float, float]:
    """j nodes pulling of m, each of the MAX_PROVIDERS it heard first say that they store the shard, any of the m as
    likely: (the first done, an asker, the last done), each on average over the draws."""
    drawn = random.Random(1)
    took = min(m, MAX_PROVIDERS)
    times = [pulled_s([drawn.sample(range(m), took) for _ in range(askers)]) for _ in range(draws)]
    return (
        sum(min(t) for t in times) / draws,
        sum(sum(t) / askers for t in times) / draws,
        sum(max(t) for t in times) / draws,
    )


def refilled_s(m: int, c: int = facts.SHARDS_PER_NODE) -> float:
    """m: the nodes left that store the block's c shards"""
    return c * pull_s(m) + load_s()


def shard_bytes() -> float:
    return facts.profile()["shard_mb"] * 1e6


def load_s() -> float:
    return read_s(shard_bytes())


def max_parity_group() -> int:
    """The pieces a parity is of at most, as the protocol gives them (Timing::max_parity_group: the plan has it)."""
    piece = fmt()["min_mtu"] * 8 / uplink_bps()
    repair = retry_interval_s() + 2 * one_way_delay_s()
    p = settings()["loss"]
    return int(min(254.0, max(1.0, math.sqrt(2 * piece / (p * p * repair)))))


def gossip_interval_s() -> float:
    return settings()["gossip_interval_ms"] / 1e3


def gossip_tries() -> int:
    """The partners a node tries in a gossip interval at the most: the next one once a retry interval has passed."""
    return math.floor(gossip_interval_s() / a_s()) + 1


def gossip_round_s(gone: float = 0.0) -> float:
    """From one gossip of a node that a partner answers to the next, and a one-way delay; gone: the share of the group's
    that is not there, which a node picks as any other."""
    return gossip_interval_s() / (1 - gone ** gossip_tries()) + one_way_delay_s()


def gossip_spread_s(N: int, gone: float = 0.0) -> float:
    """What one of the N nodes there says has come to all; gone: the share of the group's that is not there."""
    return (math.log(N, 3) + math.log(math.log(N))) * gossip_round_s(gone)


def last_word_s() -> float:
    """How old the last word of a node is as it goes, with those that judge it by it, on average: as old as the stamp it
    echoes, said a one-way delay before; a gap between two such words (each other node of its stage asks it once a
    refresh interval, and two nodes gossip with it a gossip interval); and told on by another's column, a one-way delay
    and half a unit older."""
    words = (facts.layout()[1] - 1) / (settings()["refresh_interval_ms"] / 1e3) + 2 / gossip_interval_s()
    return 2 * one_way_delay_s() + 1 / words + AGO_UNIT_S / 2


def gossip_traffic(N: int) -> tuple[int, float]:
    """What a node sends of them each C: the datagrams, their bytes on the link."""
    f = fmt()
    n = 1 + 2 * math.ceil(N / f["piece_bytes"])
    return n, n * (f["min_header_bytes"] + f["lane_record_bytes"] + f["ip_udp_header_bytes"]) + 2 * N


def gossip_link_share(N: int) -> float:
    return gossip_traffic(N)[1] * 8 / gossip_interval_s() / uplink_bps()


def max_nodes_within(of: Callable[[int], float], bound: float) -> int:
    """the most nodes with which what grows with them, of(N), is within the bound"""
    lo, hi = 3, 1 << 20
    while lo < hi:
        N = (lo + hi + 1) // 2
        lo, hi = (N, hi) if of(N) <= bound else (lo, N - 1)
    return lo


def gossip_core_share(N: int) -> float:
    i, o, ps, msg = facts.protocol_core()
    return gossip_traffic(N)[0] * (i + msg * ps / 1e3 + o) / 1e9 / gossip_interval_s()


def piece_sent_ms() -> float:
    """what a piece sent takes of the core: the kernel's and the protocol's work"""
    return facts.device()["core"][1] / 1e6 + facts.core_ms(facts.profile()["work_bulk_out"])


def stream_core_share() -> tuple[float, float]:
    """the core's part that a node's downlink full of pieces takes, and its uplink full of them"""
    into, p, dev = facts.device()["core"][0], facts.profile(), facts.device()
    bits = 8 * wire_bytes(fmt()["piece_bytes"])
    taking = (into / 1e9 + facts.core_ms(p["work_bulk_in"]) / 1e3) * dev["link_down_mbit"] * 1e6 / bits
    giving = piece_sent_ms() / 1e3 * dev["link_up_mbit"] * 1e6 / bits
    return taking, giving


def silent_s() -> float:
    """From an ask that a node does not answer until its asker takes it as unresponsive: 4 A, at the asker's next
    tick."""
    return tick_s() * math.ceil(4 * retry_interval_s() / tick_s() - 1e-9)


def mean_one_way_s() -> float:
    d = facts.device()
    return (d["link_delay_ms"] + d["link_jitter_ms"]) / 1e3


def request_told_s(N: int, gone: float = 0.0) -> float:
    """From the first nodes having a request to every node there having it, of N nodes a share `gone` not there: the
    requester's first are fewer by it, and a gossip with one gone is followed by the next a later.

    A node that hears of the request, in a gossip or in an ask of one that has it, asks for the request itself at once.
    So a hop is the same either way: the word, the ask for the request and the request, each one way, and the request
    and its mark written."""
    P = facts.layout()[1]
    there = N * (1 - gone)
    M = min(REQUIRED_WRITERS, facts.layout()[2]) * (1 - gone)
    hop = 3 * mean_one_way_s() + 2 * facts.device()["storage_ms"] / 1e3
    gossips = 2 / gossip_round_s(gone)  # of a node a second: one it asks, one asked
    rings = (there - M) / P
    reached = M * gossips * 2 * P / there  # of a ring a second, by those that have it of the requester
    whole = 2 * hop  # a node of a ring told in a gossip, then its ring by what it asks
    left = math.log(rings) - reached * whole
    if left <= 0:
        return math.log(rings) / reached + whole
    grows = P * gossips  # (those a ring reached tells: 2 P nodes, each gossiping; half of it, the square's)
    beyond = (-1 + math.sqrt(1 + 4 * grows * left / reached)) / (2 * grows)
    return whole + beyond + whole


def handed_ahead_s() -> float:
    """What a node hands its link ahead: as much as leaves while two of its wakeups come late, 1 ms each
    (Timing::max_wakeup_delay)."""
    return 2 * MAX_WAKEUP_DELAY_S


def provider_slot_expires_after_s() -> float:
    return 4 * retry_interval_s() + 2 * one_way_delay_s() + 4 * handed_ahead_s()


def main() -> None:
    G, P, S = facts.layout()
    facts.print_heading(
        f"{G} x {P}, the link {settings()['up_mbit']:.0f} Mbit/s up, "
        f"a trip {one_way_delay_s() * 1e3:.0f} ms at its longest"
    )
    A = retry_interval_s()
    assert one_way_delay_s() == facts.plan().conditions["one_way_delay_s"], "a datagram's way: the plan says otherwise"
    assert round(A * 1e3) == facts.plan().numbers["A_ms"], "A: the plan says otherwise"
    facts.say("A_ms", f"{A * 1e3:.0f}", "an answer has come by")
    facts.say("a_ms", f"{a_s() * 1e3:.0f}", "asked again as it goes: the first tick after A")
    facts.say("window_kib", f"{window_bytes() // 1024}")
    facts.say("piece_beside_bytes", piece_beside_bytes(), "a piece's datagram, beside the piece")
    facts.say("asking_bytes", asking_bytes(), "a datagram with one ask")
    facts.say("handed_ahead_ms", f"{handed_ahead_s() * 1e3:.0f}", "of pieces, handed to the link before it is free")
    void_ms = provider_slot_expires_after_s() * 1e3
    facts.say("void_ms", f"{void_ms:.0f}", "asked of a node that says no more: nothing of it comes after")
    facts.say("value_8MB_s", f"{value_s(8e6):.2f}", "a value of 8 MB from the ask to all of it")
    facts.say(
        "blocked_ms",
        f"{(tick_s() + datagram_s()) * 1e3:.1f}",
        "a step's value behind a large one: a tick and a datagram",
    )
    D1 = pull_s(1)
    facts.say("pull_one_s", f"{D1:.1f}", "D(1): a shard of the profile pulled of the one storer left")
    assert f"{D1:.1f}" == f"{facts.plan().numbers['pull_more_s']:.1f}", "D(1): the plan says otherwise"
    facts.say("pull_one_30MB_s", f"{pull_s(1, shard=30e6):.1f}")
    facts.say("pull_three_askers_s", f"{3 * D1:.0f}", "three nodes asking the one storer: the last done")
    facts.say("ranges", math.ceil(shard_bytes() / range_bytes()), f"of {range_bytes() // 1024:.0f} KiB a shard")
    for m, j in ((2, 1), (3, 1), (4, 1), (5, 1), (2, 3), (3, 2), (6, 2)):
        facts.say(f"pull_m{m}_j{j}_s", f"{pull_s(m, j):.0f}", f"{m} storers left, {j} pulling")
    first, each, last = pull_first_heard_s(22, 10)
    facts.say("pull_m22_j10_s", f"{pull_s(22, 10):.1f}", "22 storers left, 10 pulling: the least the last takes")
    heard = f"{first:.1f},{each:.1f},{last:.1f}"
    facts.say("pull_m22_j10_first_heard_s", heard, "... each of the five it heard first: the first, one, the last")
    for m in (4, 9):
        facts.say(f"refilled_m{m}_s", f"{refilled_s(m):.0f}", f"a storage emptied, {m} others with its shards")
    tables = facts.profile()["tables_mb"] * 1e6
    facts.say("refilled_tables_s", f"{pull_s(9, shard=tables):.0f}", "... its stage's tables after")
    facts.say("read_shard_s", f"{load_s():.2f}", "a shard read of the storage")
    facts.say("read_range_ms", f"{read_s(range_bytes()) * 1e3:.0f}", "a range read of the storage")
    behind = 3 * read_s(range_bytes())  # the range under way, one of the load's, its own
    facts.say("read_beside_load_ms", f"{behind * 1e3:.0f}", "a range read for another while a shard loads, at the most")
    slower = uplink_bps() / 8 / (facts.device()["storage_mbs"] * 1e6)
    facts.say("load_slower", f"{slower * 100:.1f}%", "of the storage, the reads for others, which a link up bounds")
    for key, v in zip(("taking", "giving"), stream_core_share(), strict=True):
        facts.say(f"core_{key}", f"{v * 100:.0f}%", f"of the core, {key} a stream at its link's rate")
    facts.say("parity_run_stream", max_parity_group(), "a parity every so many pieces (the protocol's rule)")
    assert max_parity_group() == facts.plan().numbers["parity_run"], "the parity's run: the plan says otherwise"
    for N in (S * 5, S * 2, S):
        facts.say(f"told_{N}_s", f"{gossip_spread_s(N):.2f}", "what one node says has come to all")
        facts.say(f"meetings_link_{N}", f"{gossip_link_share(N) * 100:.2f}%", "of each node's link up")
        facts.say(f"meetings_core_{N}", f"{gossip_core_share(N) * 100:.2f}%", "... and core")
    for key, of in (("link", gossip_link_share), ("core", gossip_core_share)):
        facts.say(
            f"meetings_nodes_most_{key}", max_nodes_within(of, 0.01), f"with a hundredth of each node's {key} for them"
        )
    facts.say("meetings_link_10000", f"{gossip_link_share(10000) * 100:.1f}%", "of each node's link up")
    for N in (S, S * 2, S * 5):
        facts.say(f"request_told_{N}_s", f"{request_told_s(N):.2f}", "from a request's first nodes to all having it")
    facts.say("request_told_640_half_gone_s", f"{request_told_s(S * 2, 0.5):.2f}", "... 640 nodes, half of them gone")
    facts.say("silent_ms", f"{silent_s() * 1e3:.0f}", "an ask unanswered: its node taken as unresponsive")
    N, X = S * 5, 1131
    told_left = gossip_spread_s(N - X, X / N)
    facts.say(f"told_{N}_killed_{X}_s", f"{told_left:.2f}", "... of those left, 1131 destroyed at once")


if __name__ == "__main__":
    main()
