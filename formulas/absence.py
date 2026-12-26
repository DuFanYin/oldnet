"""Absence: a node taken as gone, as absent, as quiet; the timeout's range, and what a timeout F chosen gives.

Each node knows of each other how long ago it was alive, by its own word or by what others say of it as they meet: F
long, and it is gone, and its shard filled if no other is on it. A node asked answers with the ask's stamp; its first
ask unanswered for F: absent (the coordinator goes by it); for 4 A: quiet, no value asked of it. Asks unanswered are
asked again, each twice as long after the one before.

  q              an ask and its answer, one of them lost: 1 - (1 - p)^2
  asked again    at (2^i - 1) A from the first
  n(F)           the asks whose answer is back within F: floor(log2(F / A)) + 1
  alive, absent  q^n(F) a round; alive, quiet: q^3
  replace        a node replaced: a trip, a tick and its shard read
  least asks     3 + ceil(ln(replace / 4 A) / ln(1 / q)): a node wrongly absent costs no more than one wrongly quiet
  the range      at the least 2^(least asks - 1) A; the coordinator's device carries its round: n(F) 2 (N - 1) polls of
                 what one costs within F; and told(N) + max(told(N) / 2, T + 4 A) (link.told_s): the oldest word of a
                 node that is there, and a half again, or as long as a node may hear nothing before it judges anew (cut
                 off for less, it has every word so much older); at the most what a replacement takes
  of F chosen    a node cut off, or stopped, for F - told(N) is taken as gone by none: the oldest word of it, and as
                 long again as it was not heard; for F and a meeting period, by all; the coordinator's role taken in
                 F + [0, 2T]; no value asked of a node gone after 4 A
"""

import math

from . import facts, link


def q():
    p = link.settings()["loss"]
    return 1 - (1 - p) ** 2


def asks_within(F):
    A = link.A_s()
    return math.floor(math.log2(F / A) + 1e-9) + 1 if F >= A else 0


def replace_s():
    return link.trip_s() + link.tick_s() + link.load_s()


def asks_least():
    A = link.A_s()
    return 3 + math.ceil(math.log(replace_s() / (4 * A)) / math.log(1 / q()) - 1e-9)


def of_timeout(F, N):
    """What a timeout of F seconds gives a group of N nodes."""
    T = link.settings()["poll_ms"] / 1e3
    A = link.A_s()
    return {
        "asks": asks_within(F),
        "absent_odds": q() ** asks_within(F),
        "outage_s": F - link.told_s(N),
        "outage_seen_s": F + link.meet_s(),
        "takeover_s": (F, F + 2 * T),
        "quiet_s": 4 * A,
    }


def silence_s():
    """a node that heard nothing for so long begins to judge anew once it hears again"""
    return link.settings()["poll_ms"] / 1e3 + 4 * link.A_s()


def least_told_s(N):
    """the least of the timeout with which no node that is there is taken as gone"""
    told = link.told_s(N)
    return told + max(told / 2, silence_s())


def timeout_range(N):
    """The plan's range of the timeout, ms, for N nodes."""
    n = facts.plan(k=(N - 1) // facts.layout()[2]).numbers
    return n["F_least_ms"], n["F_most_ms"]


def main():
    G, P, S = facts.layout()
    F = link.settings()["failure_timeout_ms"] / 1e3
    A = link.A_s()
    facts.head(f"{G} x {P}, loss {link.settings()['loss']}, F {F:.1f} s")
    facts.say("q", f"{q():.3f}", "an ask and its answer, one lost")
    facts.say("asked_again_ms", ",".join(f"{(2**i - 1) * A * 1e3:.0f}" for i in range(6)))
    o = of_timeout(F, S + 1)
    facts.say("asks_within_F", o["asks"])
    facts.say("absent_odds", f"{o['absent_odds']:.1e}", "alive, taken as absent, a round")
    facts.say("quiet_odds", f"{q() ** 3:.0e}", "alive, taken as quiet")
    facts.say("replace_s", f"{replace_s():.1f}")
    facts.say("asks_least", asks_least())
    facts.say("timeout_least_asks_ms", f"{2 ** (asks_least() - 1) * A * 1e3:.0f}", "the least the asks allow")
    plan = facts.plan()
    assert (
        plan.numbers["asks_least"] == asks_least() and f"{plan.numbers['absent_odds']:.1e}" == f"{o['absent_odds']:.1e}"
    )
    assert plan.numbers["outage_s"] == round(o["outage_s"], 2)
    N = S * 5 + 1
    least, most = timeout_range(N)
    assert least == round(1e3 * least_told_s(N))
    facts.say("silence_s", f"{silence_s():.2f}", "nothing heard for so long: a node judges anew once it hears")
    facts.say(f"timeout_least_{N}_ms", f"{least:.0f}", "the least: the oldest word of one there, and a silence")
    facts.say("timeout_most_ms", f"{most:.0f}", "the most: what a replacement takes")
    facts.say("outage_s", f"{o['outage_s']:.2f}", f"cut off or stopped this long, taken as gone by none of {S + 1}")
    facts.say(f"outage_{N}_s", f"{of_timeout(F, N)['outage_s']:.2f}", f"... of {N}")
    facts.say("outage_seen_s", f"{o['outage_seen_s']:.2f}", "... by all")
    facts.say("takeover_s", "{:.0f}-{:.0f}".format(*o["takeover_s"]), "the coordinator's role taken")
    facts.say("quiet_s", f"{o['quiet_s']:.2f}", "no value asked of a node gone after")


if __name__ == "__main__":
    main()
