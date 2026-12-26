"""The link: how long a value is on its way, what a node's link up carries, a shard's weights pulled, the coordinator's
round of polls.

  A         an answer has come by then: two trips and a tick (Timing::ask_again)
  a         asked again as it goes: the first tick after A
  W         a window: what the link up sends in two round trips, in whole 64 KiB (Timing::window)
  t(b)      a value of b bytes from the ask to all of it: two trips and its bytes on the link up (device::wire_bytes)
  D(1)      a shard pulled of the one node left that stores it: two ranges held at once, one let go 4 A after it was
            last asked for, so a pair of ranges takes its two times on the link and those 4 A
  D(m, j)   j nodes pulling of the m >= 2 that store it, the r-th range of the (id + r) mod m-th: the ranges lie evenly,
            ceil(n / m) of each giver a node, one asked of each at a time (5 at the most). Alone (j = 1) a range takes
            its time on the link and g: asked, read, its first piece there; of several the others' ranges fill g, and
            the giver's link up is all in use: ceil(n / m) max(s + g, j s)
  g         a parity every g pieces at most: where a piece more on the link costs what the repairs it saves take
  polls     the coordinator asks every node and hears it each half timeout: 2 (N - 1) datagrams, on its link up and on
            its core
"""

import math

from . import facts

RHO = (1.0, 0.70, 0.64, 0.58, 0.50)  # D(m) / D(1) for m = 1 .. 5 and more storers left: measured in simulation
GIVERS_MOST = 5  # ranges of a shard a node asks at once, one of each giver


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


def value_s(b):
    return 2 * trip_s() + wire_bytes(b) * 8 / up_bps()


def datagram_s():
    return fmt()["min_mtu"] * 8 / up_bps()


def range_bytes():
    return settings()["range_kb"] * 1024


def range_on_link_s():
    """A range of a shard's weights on the link up, in bulk datagrams (a piece, the bulk head, IP and UDP)."""
    f = fmt()
    per_piece = f["piece_bytes"] + f["bulk_head_bytes"] + f["ip_udp_header_bytes"]
    return range_bytes() / f["piece_bytes"] * per_piece * 8 / up_bps()


def on_link_s(shard_bytes):
    """A shard's weights on one link up, the link the only bound."""
    return shard_bytes / range_bytes() * range_on_link_s()


def pull_one_s(shard_bytes):
    """D(1): two ranges held at once, one let go 4 A after it was last asked for."""
    return shard_bytes / range_bytes() / 2 * (2 * range_on_link_s() + 4 * A_s())


def range_gap_s():
    """From a range's last piece to the next one's first: the ask's trip, the range read of the storage, a trip."""
    return 2 * trip_s() + range_bytes() / (facts.device()["storage_mbs"] * 1e6)


def pull_s(m, askers=1, shard=None):
    """D(m, askers): `askers` nodes pulling a shard each of the same m that store it, the last done."""
    shard = shard or shard_bytes()
    if m == 1:
        return askers * pull_one_s(shard)
    s = range_on_link_s()
    each = math.ceil(math.ceil(shard / range_bytes()) / min(m, GIVERS_MOST))
    return each * max(s + range_gap_s(), askers * s)


def shard_bytes():
    return facts.profile()["shard_mb"] * 1e6


def load_s():
    d = facts.device()
    return d["storage_ms"] / 1e3 + shard_bytes() / (d["storage_mbs"] * 1e6)


def parity_run(P=1):
    """The pieces a parity is of at most: one stream's (P = 1, the protocol's Timing::run), or a stage's P waiting for
    the slowest (what the plan prints)."""
    piece = fmt()["min_mtu"] * 8 / up_bps()
    repair = A_s() + 2 * trip_s()
    p = settings()["loss"]
    return int(min(254.0, max(1.0, math.sqrt(2 * piece / (P * p * p * repair)))))


def polls_link_share(N, F):
    return 2 * (N - 1) * (fmt()["header_most"] + fmt()["ip_udp_header_bytes"]) * 8 / (F * up_bps())


def polls_core_share(N, F, core=None):
    """A poll and its answer on the coordinator's core: one taken in, one sent (core: in, out, ps, instructions)."""
    i, o, ps, msg = core or facts.device()["core"]
    return 2 * (N - 1) * (i + msg * ps / 1e3 + o) / 1e9 / F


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
    D1 = pull_one_s(shard_bytes())
    facts.say("pull_one_s", f"{D1:.1f}", "D(1): a shard of the profile pulled of the one storer left")
    facts.say("pull_one_30MB_s", f"{pull_one_s(30e6):.1f}")
    facts.say("pull_three_askers_s", f"{3 * D1:.0f}", "three nodes asking the one storer: the last done")
    facts.say("ranges", math.ceil(shard_bytes() / range_bytes()), "of 1 MiB a shard")
    alone = range_on_link_s() + range_gap_s()
    facts.say("range_s", f"{alone:.2f}", f"a range pulled alone, {range_gap_s():.2f} of it g")
    for m, j in ((2, 1), (3, 1), (4, 1), (5, 1), (2, 3), (3, 2)):
        facts.say(f"pull_m{m}_j{j}_s", f"{pull_s(m, j):.0f}", f"{m} storers left, {j} pulling")
    facts.say("read_shard_s", f"{load_s():.2f}", "a shard read of the storage")
    facts.say("parity_run_stream", parity_run(1), "a parity every so many pieces: one stream (the protocol's rule)")
    plan_run = facts.plan().numbers["parity_run"]
    facts.say("parity_run_stage", parity_run(P), "... a stage of P waiting for the slowest (the plan's)")
    assert parity_run(P) == plan_run, "the parity's run: the plan says otherwise"
    for N in (S * 5 + 1, S * 2 + 1, S + 1):
        facts.say(f"polls_link_{N}", f"{polls_link_share(N, F) * 100:.1f}%", "the coordinator's round on its link up")
        facts.say(
            f"polls_core_{N}", f"{polls_core_share(N, F) * 100:.1f}%", "... on its core: the device's cost a message"
        )
        facts.say(
            f"polls_core_{N}_protocol",
            f"{polls_core_share(N, F, facts.protocol_core()) * 100:.1f}%",
            "... the protocol's work a message as the profile counts it",
        )


if __name__ == "__main__":
    main()
