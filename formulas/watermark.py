"""The low watermark: how far behind the one a node goes by is.

The coordinator hears every node once a round (F / 2), decides once a poll period (T) and tells it on the datagrams.

  lambda at the most     F / 2 + T + a trip
  lambda on average      F / (4 k) + T / 2 + the telling (about 0.3 s, estimated): the last stage, whose shards are
                         numbered together, is heard of at about the same time
"""

from . import facts

SPREAD_S = 0.3  # the low watermark told on the datagrams: estimated, not derived


def main():
    G, P, S = facts.layout()
    s, c = facts.plan().settings, facts.plan().conditions
    F, T = s["failure_timeout_ms"] / 1e3, s["poll_ms"] / 1e3
    facts.head(f"{G} x {P}, F {F:.0f} s, T {T:.0f} s")
    most = F / 2 + T + c["trip_s"]
    assert f"{most:.2f}" == f"{facts.plan().numbers['low_watermark_s']:.2f}", "the plan says otherwise"
    facts.say("lambda_most_s", f"{most:.2f}")
    for k in (1, 2):
        facts.say(f"lambda_mean_k{k}_s", f"{F / (4 * k) + T / 2 + SPREAD_S:.1f}")


if __name__ == "__main__":
    main()
