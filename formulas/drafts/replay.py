"""Draft. Replay: a node back with its KV cache gone and its log whole computes its stage again from its log, waiting
for no one and making no all-reduce.

  a cell replayed   decode: the stage's step on the node alone (stage_ms); a prompt's chunk: and each token more
  caught up to      t_rep = t_load + n_p t_chunk + n_d t_step (the request still)
  the request on    T = t_rep / (1 - t_r / t_v), t_v the request's pace on the stage (k >= 2: it does not stop)
  k = 1             the request stops t_rep: no other node of the shard makes its partial sums
"""

from .. import facts, link, token_time


def step_s(stage):
    return facts.profile()["stage_ms"][stage] / 1e3


def chunk_s(stage, tokens=8):
    p = facts.profile()
    return (p["stage_ms"][stage] + (tokens - 1) * p["stage_token_ms"][stage]) / 1e3


def catch_up_s(cells, stage, t_v=None):
    t_v = t_v or token_time.MEASURED_DEFAULT_S
    return (link.load_s() + cells * step_s(stage)) / (1 - step_s(stage) / t_v)


def main():
    G = int(facts.profile()["stages"])
    mid, last = 1, G - 1
    facts.head(
        f"{G} stages; a token {token_time.MEASURED_DEFAULT_S} s (measured); the weights read {link.load_s():.2f} s"
    )
    facts.say("replay_step_ms", f"{step_s(mid) * 1e3:.0f}-{step_s(last) * 1e3:.0f}", "a middle stage, the last")
    facts.say("replay_chunk_ms", f"{chunk_s(2) * 1e3:.0f}")
    for n in (10, 100, 500):
        facts.say(f"catch_up_{n}_s", f"{catch_up_s(n, mid):.1f}", "k >= 2, the request going on")
    longest = 2048 - 7
    facts.say(
        "catch_up_longest_s",
        f"{catch_up_s(longest, mid):.0f}-{catch_up_s(longest, last):.0f}",
        "a prompt of 7, the rest decoded: a middle stage, the last",
    )
    facts.say("catch_up_all_prompt_s", f"{link.load_s() + 256 * chunk_s(2):.0f}", "2048 tokens all a prompt")
    stop = [link.load_s() + longest * step_s(g) for g in (mid, last)]
    facts.say("k1_stop_longest_s", f"{stop[0]:.0f}-{stop[1]:.0f}", "k = 1: the request stops")


if __name__ == "__main__":
    main()
