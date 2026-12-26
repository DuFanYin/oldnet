"""The link: how long a value is on its way, what a node's link up carries, a shard's weights pulled, the coordinator's
round of polls, and what the nodes tell each other as they meet.

  A         an answer has come by then: two trips and a tick (Timing::ask_again)
  a         asked again as it goes: the first tick after A
  W         a window: what the link up sends in two round trips, in whole 64 KiB (Timing::window)
  t(b)      a value of b bytes in a storage from the ask to all of it: two trips, its read, and its bytes on the link
            up, a piece a datagram with the bulk head, a parity every so many
  D(m, j)   j nodes pulling of the m that store it, each of five at once at the most, whose links up fill its link down,
            the next range asked of whoever gives it none. A giver has the next range read while one leaves, so its
            link up is never still: the shard's bytes over min(m, 5) links up, or, with more ranges asked for than there
            are to give them, j times its bytes over m (of more than five, several may ask the same: j over 5 at the
            most). While a request goes on the givers' own values of its steps leave first: over what is left of a
            link up
  refilled  a storage emptied holds the five shards the layout has it hold again: one after another, and the read of the
            first, its node's own, between, which takes the storage; its stage's tables after, at the same pace
  g         a parity every g pieces at most: where a piece more on the link costs what the repairs it saves take
  meetings  every node meets another each C: an ask, and a column of a byte a node from each; it meets and is met once.
            What one says has come to all in log3 N + ln ln N meetings one after another, each C and a trip: told(N).
            With a share f of the nodes gone, a meeting of one gone is followed by the next a later: C / (1 - f^n)
            between two that are answered, n the meetings that fit in C
  polls     the coordinator asks every node and hears it each half timeout: 2 (N - 1) datagrams, on its link up and on
            its core
"""

import math

from . import facts

GIVERS_MOST = 5  # ranges of a shard a node asks at once, one of each giver
AGO_UNIT_S = 0.025  # a column's ages are rounded up to so much (protocol::ago_unit)


def settings():
    return facts.plan().settings


def fmt():
    return facts.plan().format


def trip_s():
    return facts.plan().conditions["trip_s"]


def tick_s():
    return settings()["tick_ms"] / 1e3


def up_bps():
    return settings()["up_mbit"] * 1e6


def A_s():
    return 2 * trip_s() + tick_s()


def a_s():
    return tick_s() * math.ceil(A_s() / tick_s() - 1e-9)


def window_bytes():
    kb = 2 * up_bps() / 8 * 2 * trip_s() / 1e3
    return max(64, 64 * math.ceil(kb / 64)) * 1024


def wire_bytes(b):
    """A value's bytes on a link: each piece a datagram of the least MTU at most (device::wire_bytes)."""
    f = fmt()
    return b + max(1, math.ceil(b / f["piece_bytes"])) * (f["min_mtu"] - f["piece_bytes"])


def bulk_bytes(b):
    """A value's bytes on a link in bulk datagrams: a piece, the bulk head, IP and UDP."""
    f = fmt()
    return b / f["piece_bytes"] * (f["piece_bytes"] + f["bulk_head_bytes"] + f["ip_udp_header_bytes"])


def read_s(b):
    d = facts.device()
    return d["storage_ms"] / 1e3 + b / (d["storage_mbs"] * 1e6)


def value_s(b):
    return 2 * trip_s() + read_s(b) + bulk_bytes(b) * (1 + 1 / parity_run()) * 8 / up_bps()


def datagram_s():
    return fmt()["min_mtu"] * 8 / up_bps()


def range_bytes():
    """A range of a shard's weights, as the protocol asks for it."""
    return settings()["range_kb"] * 1024


def on_link_s(shard_bytes):
    """A shard on a link up in use all along."""
    return bulk_bytes(shard_bytes) * 8 / up_bps()


def pull_s(m, askers=1, shard=None):
    """D(m, j)"""
    return on_link_s(shard or shard_bytes()) * max(1 / min(m, GIVERS_MOST), askers / m)


def refilled_s(m):
    """m: the nodes left that store the block's shards"""
    return facts.STORE * pull_s(m) + load_s()


def shard_bytes():
    return facts.profile()["shard_mb"] * 1e6


def load_s():
    return read_s(shard_bytes())


def parity_run():
    """The pieces a parity is of at most, as the protocol gives them (Timing::run, which the plan prints)."""
    piece = fmt()["min_mtu"] * 8 / up_bps()
    repair = A_s() + 2 * trip_s()
    p = settings()["loss"]
    return int(min(254.0, max(1.0, math.sqrt(2 * piece / (p * p * repair)))))


def polls_link_share(N, F):
    return 2 * (N - 1) * (fmt()["header_most"] + fmt()["ip_udp_header_bytes"]) * 8 / (F * up_bps())


def polls_core_share(N, F):
    """A poll and its answer on the coordinator's core: one taken in, one sent, a message charged the protocol's work as
    the profile counts it."""
    i, o, ps, msg = facts.protocol_core()
    return 2 * (N - 1) * (i + msg * ps / 1e3 + o) / 1e9 / F


def meet_s():
    return settings()["meet_ms"] / 1e3


def told_s(N, gone=0.0):
    """What one of the N nodes there says has come to all; gone: the share of the group's that is not there."""
    met = meet_s() / (1 - gone ** (math.floor(meet_s() / a_s()) + 1))
    return (math.log(N, 3) + math.log(math.log(N))) * (met + trip_s())


def last_word_s():
    """How old the last word of a node is as it goes, with those that judge it by it, on average: as old as the stamp it
    echoes, said a trip before; a gap between two such words (each other node of its stage asks it once a poll period,
    and two nodes meet it a meeting period); and told on by another's column, a trip and half a unit older."""
    words = (facts.layout()[1] - 1) / (settings()["poll_ms"] / 1e3) + 2 / meet_s()
    return 2 * trip_s() + 1 / words + AGO_UNIT_S / 2


def meetings(N):
    """What a node sends of them each C: the datagrams, their bytes on the link."""
    f = fmt()
    n = 1 + 2 * math.ceil(N / f["piece_bytes"])
    return n, n * (f["head_bytes"] + f["ip_udp_header_bytes"]) + 2 * N


def meetings_core_share(N):
    i, o, ps, msg = facts.protocol_core()
    return meetings(N)[0] * (i + msg * ps / 1e3 + o) / 1e9 / meet_s()


def main():
    G, P, S = facts.layout()
    F = settings()["failure_timeout_ms"] / 1e3
    facts.head(
        f"{G} x {P}, the link {settings()['up_mbit']:.0f} Mbit/s up, a trip {trip_s() * 1e3:.0f} ms at its longest"
    )
    A = A_s()
    assert round(A * 1e3) == facts.plan().numbers["A_ms"], "A: the plan says otherwise"
    facts.say("A_ms", f"{A * 1e3:.0f}", "an answer has come by")
    facts.say("a_ms", f"{a_s() * 1e3:.0f}", "asked again as it goes: the first tick after A")
    facts.say("window_kib", f"{window_bytes() // 1024}")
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
    for m, j in ((2, 1), (3, 1), (4, 1), (5, 1), (2, 3), (3, 2)):
        facts.say(f"pull_m{m}_j{j}_s", f"{pull_s(m, j):.0f}", f"{m} storers left, {j} pulling")
    for m in (4, 9):
        facts.say(f"refilled_m{m}_s", f"{refilled_s(m):.0f}", f"a storage emptied, {m} others with its shards")
    tables = facts.profile()["tables_mb"] * 1e6
    facts.say("refilled_tables_s", f"{pull_s(9, shard=tables):.0f}", "... its stage's tables after")
    facts.say("read_shard_s", f"{load_s():.2f}", "a shard read of the storage")
    facts.say("parity_run_stream", parity_run(), "a parity every so many pieces (the protocol's rule)")
    assert parity_run() == facts.plan().numbers["parity_run"], "the parity's run: the plan says otherwise"
    for N in (S * 5 + 1, S * 2 + 1, S + 1):
        facts.say(f"polls_link_{N}", f"{polls_link_share(N, F) * 100:.1f}%", "the coordinator's round on its link up")
        facts.say(f"polls_core_{N}", f"{polls_core_share(N, F) * 100:.1f}%", "... on its core")
        facts.say(f"told_{N}_s", f"{told_s(N):.2f}", "what one node says has come to all")
        facts.say(
            f"meetings_link_{N}", f"{meetings(N)[1] * 8 / meet_s() / up_bps() * 100:.2f}%", "of each node's link up"
        )
        facts.say(f"meetings_core_{N}", f"{meetings_core_share(N) * 100:.2f}%", "... and core")
    N, X = S * 5 + 1, 1131
    facts.say(f"told_{N}_killed_{X}_s", f"{told_s(N - X, X / N):.2f}", "... of those left, 1131 destroyed at once")


if __name__ == "__main__":
    main()
