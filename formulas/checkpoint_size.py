"""A checkpoint's size, by stage, and what the checkpoints cost a request.

A stage's checkpoint is a part whatever its positions (the recurrent layers' state, the PLE history on stage 0) and a
part each position adds (the attention layer's keys and values, a token): the profile's checkpoint_bytes and
checkpoint_position_bytes, by stage (model-info --sim-profile: KvCache::saved_bytes).

  c_ck(B)       a checkpoint's cost to a request: a + b B, of two runs measured, every stage's checkpoint then of one
                size; of the stages' own sizes, by their mean (a token is held up only on the stages whose copies are
                not given yet), at most by the heaviest
  the interval  a token's share: c_ck / E + r (E / 2) t_re, r the chance a token is of a recomputation; the most an E
                costs over the best E of each world, worlds from no fault to one every 20 tokens, contexts 7 to 2048
"""

from . import facts, token_time

MEASURED = ((9.9e3, 0.39), (1.445e6, 1.37))  # bytes a stage's checkpoint, seconds a checkpoint costs: two runs measured
STEP_AGAIN_S = 0.57  # a step computed again from a checkpoint: measured, before the values were kept in storage


def sizes(n):
    p = facts.profile()
    return [a + b * n for a, b in zip(p["checkpoint_bytes"], p["checkpoint_position_bytes"], strict=True)]


def cost(b):
    (b0, c0), (b1, c1) = MEASURED
    return c0 + (c1 - c0) / (b1 - b0) * (b - b0)


def now(n):
    s = sizes(n)
    return cost(sum(s) / len(s))


def most(n):
    return cost(max(sizes(n)))


def share(c, r, E):
    return c / E + r * E / 2 * STEP_AGAIN_S


def worst_over_best(E, f, R=20):
    worst = 0.0
    for n in (7, 128, 512, 1024, 2048):
        c = f(n)
        for r in [0] + [1 / (R * 2**i) for i in range(8)]:
            best = min(share(c, r, e) for e in range(1, 2049)) if r else 0
            worst = max(worst, share(c, r, E) - best)
    return worst


def main():
    p = facts.profile()
    G = int(p["stages"])
    facts.head(f"{G} stages; bytes")
    fixed, per = p["checkpoint_bytes"], p["checkpoint_position_bytes"]
    for name, g in (("stage0", 0), ("even", 2), ("odd", 1)):
        facts.say(f"{name}_fixed_per_position", f"{fixed[g]:.0f}+{per[g]:.0f}n")
    facts.say("all_stages_fixed_mb", f"{sum(fixed) / 1e6:.2f}")
    facts.say("all_stages_per_position_kb", f"{sum(per) / 1e3:.1f}")
    for n in (7, 1024, 2048):
        facts.say(f"c_ck_{n}_s", f"{now(n):.2f}", f"a checkpoint's cost, {n} positions (at most {most(n):.2f})")
    total = sum(now(n) for n in range(16, 2048, 16))
    facts.say("c_ck_2048_tokens_s", f"{total:.0f}", "a request of 2048 tokens, a checkpoint every 16")
    facts.say("c_ck_2048_tokens_share", f"{100 * total / (2048 * token_time.MEASURED_DEFAULT_S):.1f}%")
    for E in (8, 12, 16, 24, 32):
        facts.say(f"interval_{E}_worst_s", f"{worst_over_best(E, now):.2f}", "the most over the best interval, a token")


if __name__ == "__main__":
    main()
