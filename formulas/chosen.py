"""The numbers a person chooses (protocol/base/settings.h), the ranges the conditions leave each, as the plan
reckons them (planning/numbers.h), and what must hold between the times whatever is chosen. Of the target layout's 320
nodes, and of 1600: the oldest word of a node that is there bounds F from below, older with more nodes.

  F   the failure timeout: from the oldest word of a node that is there and a half again, or a silence more, to what a
      node's replacement takes
  T   the refresh interval: from an answer's time to F less told(N) and four answers' time
  M   how many nodes must say they wrote a request: as many as are not all among seven tenths of the nodes, destroyed
      before the others have heard; at the most what a requester says in a one-way delay or two

What must hold:
  F at least one and a half times told(N)       or a node there is taken as failed when a few datagrams are lost
  F at least told(N) and a silence              or one cut off for less takes others as failed once it is back
  an ask again no sooner than a round trip      each end handing its link a little ahead: or every ask is said twice
  two answers compared a datagram apart         or a node that provides as fast as it can is left
  a step's values leave within the step         or what no step waits for never does
  what was asked is void no sooner than its provider lets go of it, two one-way delays and what both links were handed
  later a value produced for others kept as long as an asker takes to ask again, a retry interval and a round trip:
  kept F, so many times that
"""

from . import facts, link, token_time

REQUIRED_WRITERS = 33  # M (settings.h, Settings::required_writers: the plan does not print it)
TOKEN = 4  # bytes


def main() -> None:
    G, P, S = facts.layout()
    p = facts.plan()
    n = p.numbers
    facts.print_heading(f"{G} x {P}, {S} nodes unless said; each storing {facts.SHARDS_PER_NODE} shards")
    facts.say("F_chosen_ms", f"{n['F_ms']:.0f}")
    facts.say("F_range_ms", f"{n['F_least_ms']:.0f}-{n['F_most_ms']:.0f}")
    m = facts.plan(k=5).numbers
    facts.say(f"F_range_{S * 5}_ms", f"{m['F_least_ms']:.0f}-{m['F_most_ms']:.0f}")
    facts.say("T_range_ms", f"{n['T_least_ms']:.0f}-{n['T_most_ms']:.0f}")
    facts.say(
        "M_all_destroyed", f"{0.7**REQUIRED_WRITERS:.0e}", f"all {REQUIRED_WRITERS} that wrote it among seven tenths"
    )
    request = p.settings["n_ctx"] * TOKEN
    facts.say(
        "M_requests_kib", f"{REQUIRED_WRITERS * request / 1024:.0f}", "the longest request, said to so many nodes"
    )

    F, A = n["F_ms"] / 1e3, link.retry_interval_s()
    for N in (S, S * 5):
        told = link.gossip_spread_s(N)
        facts.say(f"told_and_half_{N}_s", f"{1.5 * told:.2f}", "at most F")
        assert 1.5 * told <= F and round(m["F_least_ms"]) <= F * 1e3, f"F does not hold of {N} nodes"
    there_and_back = 2 * link.one_way_delay_s() + 2 * link.handed_ahead_s()
    facts.say("round_trip_ms", f"{there_and_back * 1e3:.0f}", f"at most an ask again, {A * 1e3:.0f}")
    assert there_and_back <= A
    facts.say("datagram_ms", f"{link.datagram_s() * 1e3:.2f}", "a datagram on the link up: two answers compared apart")
    inputs = token_time.target()
    chunk = int(p.settings["chunk_len"])
    for key, tokens in (("token", 1), ("chunk", chunk)):
        facts.say(
            f"step_{key}_link_up_s", f"{token_time.step_uplink_ms(inputs, tokens) / 1e3:.2f}", "a step's values, a node"
        )
    facts.say("kept_asks_again", f"{F / (A + there_and_back):.0f}", "times an asker asks again while a value is kept")


if __name__ == "__main__":
    main()
