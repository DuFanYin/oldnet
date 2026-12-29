"""Absence: a node taken as failed, as absent, as silent; the timeout's range, and what a timeout F chosen gives.

Each node knows of each other how long ago it was alive, by its own word or by what others say of it as they gossip: F
long, and it is gone, and its shard filled if no other is on it. A node asked answers with the ask's stamp; its first
ask unanswered for F: absent; for 4 A: silent, no value asked of it. Asks unanswered are
asked again, each twice as long after the one before.

No other speaks for a requester, and whether it is there decides nothing: a node only stops giving to one it takes as
absent, and forgets it. It comes to that in two ways. Asked (for the request itself, or a token), as any other: absent
once its first ask is unanswered for F. Not asked, which is how it stands but for that: it says a word a refresh
interval T to the nodes it speaks with; once the last stamp of the node's it echoed is F old, the node waits F more for
one that echoes a stamp given since.

  q              an ask and its answer, one of them lost: 1 - (1 - p)^2
  asked again    at (2^i - 1) A from the first
  n(F)           the asks whose answer is back within F: floor(log2(F / A)) + 1
  alive, absent  a requester asked: q^n(F) a round, at the most: a word of its own that comes meanwhile answers too. A
                 node is taken as failed by the latest word of it, its own or another's: no ask of it decides that
  alive, forgotten
                 a requester not asked: m = F / T of its words in F. An echo is new when a word came, the node's answer
                 to it came back, and a later word came: none is in n words, f(n), or in n words after one that came,
                 g(n). Both spans fail: g(m - 1) f(m), from a word that came on (each span's words and answers its own).
                 At the most: a word not answered is said again, soon at first, and later each time; fewer are forgotten
                   f(n) = q^n + (1 - q)(q^n - p^n) / (q - p)
                   g(n) = (1 - p) p^n + p f(n)
  alive, silent   q^3
  replace        a node replaced: a one-way delay, a tick and its shard read
  the range      at the least told(N) + max(told(N) / 2, T + 4 A) (link.gossip_spread_s): the oldest
                 word of a node that is there, and a half again, or as long as a node may hear nothing before it judges
                 anew (cut off for less, it has every word so much older); at the most what a replacement takes
  of F chosen    a node cut off, or stopped, for F - told(N) is taken as failed by none: the oldest word of it, and as
                 long again as it was not heard; for F and a gossip interval, by all; no value asked of a node gone
                 after 4 A
  there, failed  a node that is there is failed to another when the latest word of it that came to the other is older
                 than F. u(r): the share of the N' nodes left that a word has not come to, r gossip rounds after it was
                 said. A node it has not come to stays so through a round unless its own gossip is with one that has it
                 (the ask and the answer come: (1 - u)(1 - p)^2), or one that has it gossips with it (the ask, the
                 answer and the reply come; they pick it as any other: exp(-(1 - u)(1 - p)^3)):
                   u(0) = 1 - 1 / N',  u(r + 1) = u(r) (1 - (1 - u(r))(1 - p)^2) exp(-(1 - u(r))(1 - p)^3)
                 While few have it they are three times as many a round, as told(N) has it; once few lack it, the
                 share that does is squared a round, and with loss falls by q / e a round at the least. The odds for a
                 pair at an instant: u(floor(F / round)), at the most (words heard of the node itself are left out)
  hears nothing  a node judges anew once it hears after a silence of T + 4 A. By loss alone, with no request computed
                 (a node that computes one hears its stage a refresh interval): none of its own gossips of the silence
                 is answered, each of its tries at one gone or lost (g^n + (1 - g^n) q a gossip interval, g the share
                 gone, n the tries), and no other's gossip comes to it (exp(-(silence / C)(1 - g^n)(1 - p)))
"""

import math
from collections.abc import Callable

from . import facts, link


def q() -> float:
    p = link.settings()["loss"]
    return 1 - (1 - p) ** 2


def asks_within(F: float) -> int:
    A = link.retry_interval_s()
    return math.floor(math.log2(F / A) + 1e-9) + 1 if F >= A else 0


def none_echoed(p: float, n: int) -> float:
    """f(n): of n words, a period apart, none echoes an answer to one before it among them"""
    q = 1 - (1 - p) ** 2
    return q**n + (1 - q) * (q**n - p**n) / (q - p)


def none_echoed_after(p: float, n: int) -> float:
    """g(n): of n words after one that came, none echoes an answer to that one or to one before it among them"""
    return (1 - p) * p**n + p * none_echoed(p, n)


def words_within(F: float) -> int:
    """the words a requester says within F to a node it speaks with, one a refresh interval"""
    return math.floor(F / (link.settings()["refresh_interval_ms"] / 1e3) + 1e-9)


def forgotten_odds(p: float, m: int) -> float:
    """a requester there, and speaking m words a timeout, forgotten: the odds from one of its words that came on"""
    return none_echoed_after(p, m - 1) * none_echoed(p, m)


def replace_s() -> float:
    return link.one_way_delay_s() + link.tick_s() + link.load_s()


def of_timeout(F: float, N: int) -> dict[str, float]:
    """What a timeout of F seconds gives a group of N nodes."""
    A = link.retry_interval_s()
    return {
        "asks": asks_within(F),
        "absent_odds": q() ** asks_within(F),
        "words": words_within(F),
        "forgotten_odds": forgotten_odds(link.settings()["loss"], words_within(F)),
        "outage_s": F - link.gossip_spread_s(N),
        "outage_seen_s": F + link.gossip_interval_s(),
        "quiet_s": 4 * A,
    }


def isolated_after_s() -> float:
    """a node that heard nothing for so long begins to judge anew once it hears again"""
    return link.settings()["refresh_interval_ms"] / 1e3 + 4 * link.retry_interval_s()


def min_failure_timeout_s(N: int) -> float:
    """the least of the timeout with which no node that is there is taken as failed"""
    told = link.gossip_spread_s(N)
    return told + max(told / 2, isolated_after_s())


def silence_bound_s(N: int, killed: int = 0) -> float:
    """What the timeout has to cover so that a node that was cut off for less than a silence takes none that is there
    as failed: the oldest word of one of those left of N, so many of them destroyed at once, and a silence."""
    return link.gossip_spread_s(N - killed, killed / N) + isolated_after_s()


def margin_bound_s(N: int, killed: int = 0) -> float:
    """One and a half times the oldest word of one of those left of N: what the timeout has to cover so that the
    datagrams lost at other times make no node that is there failed."""
    return 1.5 * link.gossip_spread_s(N - killed, killed / N)


def max_killed_within(F: float, N: int, S: int, bound: Callable[..., float] = silence_bound_s) -> int:
    """The most of N destroyed at once with which, and with every fewer, the timeout F covers the bound; a node of each
    of the S shards is left at the least."""
    killed = 0
    while killed < N - S and bound(N, killed + 1) <= F:
        killed += 1
    return killed


def timeout_covering_s(N: int, S: int) -> float:
    """The least timeout that covers both bounds however many of N are destroyed, down to a node a shard."""
    return max(max(silence_bound_s(N, killed), margin_bound_s(N, killed)) for killed in range(N - S + 1))


def unheard_share(N: int, rounds: int, p: float) -> float:
    """u(rounds): of N nodes that gossip, the share that a word has not come to so many rounds after it was said."""
    u = 1 - 1 / N
    for _ in range(rounds):
        u *= (1 - (1 - u) * (1 - p) ** 2) * math.exp(-(1 - u) * (1 - p) ** 3)
    return u


def misjudged_odds(F: float, N: int, killed: int = 0) -> float:
    """A node that is there is failed to another, at an instant, at the most: of N, so many destroyed at once."""
    rounds = math.floor(F / link.gossip_round_s(killed / N) + 1e-9)
    return unheard_share(N - killed, rounds, link.settings()["loss"])


def misjudged_an_hour(F: float, N: int, killed: int = 0) -> float:
    """The pairs of nodes there, one failed to the other, an hour: a pair counts once each gossip round it is so."""
    left = N - killed
    return left * (left - 1) * misjudged_odds(F, N, killed) * 3600 / link.gossip_round_s(killed / N)


def max_killed_misjudged_rarely(F: float, N: int, S: int, an_hour: float = 1.0) -> int:
    """The most of N destroyed at once with which, and with every fewer, fewer pairs than that an hour are so."""
    killed = 0
    while killed < N - S and misjudged_an_hour(F, N, killed + 1) < an_hour:
        killed += 1
    return killed


def hears_nothing_odds(N: int, killed: int = 0) -> float:
    """A node that computes no request hears nothing for a silence, by loss and by its tries at nodes gone alone."""
    p, gone = link.settings()["loss"], killed / N
    intervals = isolated_after_s() / link.gossip_interval_s()
    reached = 1 - gone ** link.gossip_tries()
    own = (1 - reached + reached * q()) ** math.floor(intervals + 1e-9)
    return own * math.exp(-intervals * reached * (1 - p))


def timeout_range(N: int) -> tuple[float, float]:
    """The plan's range of the timeout, ms, for N nodes."""
    n = facts.plan(k=N // facts.layout()[2]).numbers
    return n["F_least_ms"], n["F_most_ms"]


def main() -> None:
    G, P, S = facts.layout()
    F = link.settings()["failure_timeout_ms"] / 1e3
    A = link.retry_interval_s()
    facts.print_heading(f"{G} x {P}, loss {link.settings()['loss']}, F {F:.1f} s")
    facts.say("q", f"{q():.3f}", "an ask and its answer, one lost")
    facts.say("asked_again_ms", ",".join(f"{(2**i - 1) * A * 1e3:.0f}" for i in range(6)))
    o = of_timeout(F, S)
    facts.say("asks_within_F", o["asks"])
    facts.say("absent_odds", f"{o['absent_odds']:.1e}", "a requester alive, asked, taken as timed out, a round")
    facts.say("words_within_F", o["words"], "a requester's, of its own, to a node it speaks with")
    facts.say("forgotten_odds", f"{o['forgotten_odds']:.1e}", "a requester alive, not asked, forgotten, from a word on")
    facts.say("quiet_odds", f"{q() ** 3:.0e}", "alive, taken as quiet")
    facts.say("replace_s", f"{replace_s():.1f}")
    assert facts.plan().numbers["outage_s"] == round(o["outage_s"], 2), "the outage: the plan says otherwise"
    N = S * 5
    min_timeout_ms, max_timeout_ms = timeout_range(N)
    assert min_timeout_ms == round(1e3 * min_failure_timeout_s(N))
    facts.say("silence_s", f"{isolated_after_s():.2f}", "nothing heard for so long: a node judges anew once it hears")
    facts.say(
        f"timeout_least_{N}_ms", f"{min_timeout_ms:.0f}", "the least: the oldest word of one there, and a silence"
    )
    facts.say(
        "timeout_nodes_most",
        link.max_nodes_within(min_failure_timeout_s, F),
        "with which F as chosen is at least the least",
    )
    facts.say("timeout_most_ms", f"{max_timeout_ms:.0f}", "the most: what a replacement takes")
    facts.say(
        f"killed_most_within_F_{N}",
        max_killed_within(F, N, S),
        "destroyed at once: F still covers the oldest word of one left and a silence",
    )
    facts.say(
        f"killed_most_with_margin_{N}",
        max_killed_within(F, N, S, margin_bound_s),
        "... F is still one and a half times the oldest word",
    )
    covering = timeout_covering_s(N, S)
    facts.say(f"timeout_covering_{N}_ms", f"{1e3 * covering:.0f}", "the least that covers both down to a node a shard")
    outage = of_timeout(covering, N)["outage_s"]
    facts.say(f"outage_{N}_covering_s", f"{outage:.2f}", "... cut off this long, failed to none")
    for killed in (N * 3 // 4, N - S):
        bound = silence_bound_s(N, killed)
        facts.say(f"silence_bound_{N}_killed_{killed}_s", f"{bound:.2f}", "... what F has to cover")
    facts.say(f"misjudged_odds_{N}", f"{misjudged_odds(F, N):.0e}", "a node there failed to another, at an instant")
    for killed in (0, N * 3 // 4, N - S):
        of = f"_killed_{killed}" if killed else ""
        an_hour = misjudged_an_hour(F, N, killed)
        facts.say(
            f"misjudged_an_hour_{N}{of}", f"{an_hour:.0e}" if an_hour < 10 else f"{an_hour:.0f}", "... pairs an hour"
        )
        silent = hears_nothing_odds(N, killed)
        facts.say(f"hears_nothing_odds_{N}{of}", f"{silent:.0e}", "a node with no request hears nothing for a silence")
        if killed:
            every_s = isolated_after_s() / (silent * (N - killed))
            facts.say(f"hears_nothing_every_{N}{of}_s", f"{every_s:.0f}", "... one of those left, once in so long")
    facts.say(
        f"killed_most_misjudged_rarely_{N}",
        max_killed_misjudged_rarely(F, N, S),
        "destroyed at once: fewer than a pair an hour, one there failed to the other",
    )
    facts.say("outage_s", f"{o['outage_s']:.2f}", f"cut off or stopped this long, taken as failed by none of {S}")
    facts.say(f"outage_{N}_s", f"{of_timeout(F, N)['outage_s']:.2f}", f"... of {N}")
    facts.say("outage_seen_s", f"{o['outage_seen_s']:.2f}", "... by all")
    facts.say("quiet_s", f"{o['quiet_s']:.2f}", "no value asked of a node gone after")


if __name__ == "__main__":
    main()
