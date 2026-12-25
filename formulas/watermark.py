"""The low watermark: how far behind the one a node goes by is; the steps in flight (J) and kept (K) it asks for.

The coordinator hears every node once a round (F / 2), decides once a poll period (T) and tells it on the datagrams.

  lambda at the most     F / 2 + T + a trip
  lambda on average      F / (4 k) + T / 2 + the telling (about 0.3 s, estimated): the last stage, whose shards are
                         numbered together, is heard of at about the same time
  J a pipeline fills     G + lambda / t_s, t_s a step on a stage (a prompt's chunk: 0.715 s, measured)
"""

from . import facts

SPREAD_S = 0.3  # the low watermark told on the datagrams: estimated, not derived
CHUNK_STAGE_S = 0.715  # a prompt's chunk on a stage, the pipeline full: measured (an earlier simulator)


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
    facts.say("J_prompt_fill", f"{G + most / CHUNK_STAGE_S:.1f}", "a prompt's pipeline full")
    facts.say(
        "J_fill_plan", f"{facts.plan().numbers['J_fill']:.0f}", "the plan's: steps computed again, a pipeline full"
    )


if __name__ == "__main__":
    main()
