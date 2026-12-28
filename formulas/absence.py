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
"""

import math

from . import facts, link


def q():
    p = link.settings()["loss"]
    return 1 - (1 - p) ** 2


def asks_within(F):
    A = link.retry_interval_s()
    return math.floor(math.log2(F / A) + 1e-9) + 1 if F >= A else 0


def none_echoed(p, n):
    """f(n): of n words, a period apart, none echoes an answer to one before it among them"""
    q = 1 - (1 - p) ** 2
    return q**n + (1 - q) * (q**n - p**n) / (q - p)


def none_echoed_after(p, n):
    """g(n): of n words after one that came, none echoes an answer to that one or to one before it among them"""
    return (1 - p) * p**n + p * none_echoed(p, n)


def words_within(F):
    """the words a requester says within F to a node it speaks with, one a refresh interval"""
    return math.floor(F / (link.settings()["refresh_interval_ms"] / 1e3) + 1e-9)


def forgotten_odds(p, m):
    """a requester there, and speaking m words a timeout, forgotten: the odds from one of its words that came on"""
    return none_echoed_after(p, m - 1) * none_echoed(p, m)


def replace_s():
    return link.one_way_delay_s() + link.tick_s() + link.load_s()


def of_timeout(F, N):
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


def isolated_after_s():
    """a node that heard nothing for so long begins to judge anew once it hears again"""
    return link.settings()["refresh_interval_ms"] / 1e3 + 4 * link.retry_interval_s()


def min_failure_timeout_s(N):
    """the least of the timeout with which no node that is there is taken as failed"""
    told = link.gossip_spread_s(N)
    return told + max(told / 2, isolated_after_s())


def timeout_range(N):
    """The plan's range of the timeout, ms, for N nodes."""
    n = facts.plan(k=N // facts.layout()[2]).numbers
    return n["F_least_ms"], n["F_most_ms"]


def main():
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
    facts.say(
        "silence_s", f"{isolated_after_s():.2f}", "nothing heard for so long: a node judges anew once it hears"
    )
    facts.say(
        f"timeout_least_{N}_ms", f"{min_timeout_ms:.0f}", "the least: the oldest word of one there, and a silence"
    )
    facts.say(
        "timeout_nodes_most",
        link.max_nodes_within(min_failure_timeout_s, F),
        "with which F as chosen is at least the least",
    )
    facts.say("timeout_most_ms", f"{max_timeout_ms:.0f}", "the most: what a replacement takes")
    facts.say("outage_s", f"{o['outage_s']:.2f}", f"cut off or stopped this long, taken as failed by none of {S}")
    facts.say(f"outage_{N}_s", f"{of_timeout(F, N)['outage_s']:.2f}", f"... of {N}")
    facts.say("outage_seen_s", f"{o['outage_seen_s']:.2f}", "... by all")
    facts.say("quiet_s", f"{o['quiet_s']:.2f}", "no value asked of a node gone after")


if __name__ == "__main__":
    main()
