"""From the last shard's weights in to the next token, a share of the nodes destroyed at once.

A token's step goes through the stages one after another; when the nodes go it is at some stage, at any time of a token
as likely. A shard vacated is wanted twice by it:

  its stage not done yet       the step waits there until who took the shard computes with the others: its weights in
                               (recovery), and every step so far replayed (replay.steps_s). Shards replay at once, each
                               by itself. Under way on that stage as the nodes went, the stage's step is made anew
  at the head, whatever stage  its rows of the head, which want its weights alone: HEAD_S after they are in
                               (shard_lost)

So the step goes on from where it was, waits at each stage for the latest of its shards, and its token comes no sooner
than HEAD_S after the last weights (next_token_s). With one shard it is shard_lost.later_s. A step past every vacated
stage waits for the head alone; the next one then finds them replayed but for what a long request takes.

Not in it: a stage's step waits longer where a mate of its shard's is among the destroyed, though the shard has others
(shard_lost: 5 A at the most); the first tokens after, slower for who fills logs yet.
"""

import statistics as st
from collections.abc import Mapping

from . import facts, recovery, replay, shard_lost, token_time

PROMPT = 18  # tokens
AT = 8  # moments of a token, evenly apart, a kill set


@facts.cached
def replayed_s(prompt: int, decoded: int) -> list[float]:
    """by stage, every step so far replayed"""
    return [replay.steps_s(g, prompt, decoded) for g in range(facts.layout()[0])]


def next_token_s(at: float, ready: Mapping[int, float], prompt: int, decoded: int, t: float | None = None) -> float:
    """Seconds from the loss to the next token. at: s into a step when the nodes went; ready: by vacated shard, s from
    the loss, its weights in; decoded: the steps made after the prompt's; t: a token's time"""
    (G, P, _), t = facts.layout(), t or token_time.decode_s()
    computes: dict[int, float] = {}
    replayed = replayed_s(prompt, decoded)
    for q, s in ready.items():
        computes[q // P] = max(computes.get(q // P, 0.0), s + replayed[q // P])
    now, there = 0.0, at
    for g in range(G):
        comes = g * t / G
        if g in computes and comes + t / G > there:
            now, there = max(now + max(0.0, comes - there), computes[g]), comes
    return max(now + t - there, max(ready.values(), default=-shard_lost.HEAD_S) + shard_lost.HEAD_S)


def drawn(k: int, f: float, decoded: int, n: int = recovery.DRAWS) -> list[tuple[float, float, float]]:
    """Of kill sets drawn and moments of a token: (from the last weights in to the next token, from the loss to it, from
    the token before to it), s each"""
    t, out = token_time.decode_s(), []
    for r in recovery.cell(recovery.Cluster(k), f, n):
        last = max(r["ready"].values(), default=0.0)
        for i in range(AT):
            at = (i + 0.5) / AT * t
            s = next_token_s(at, r["ready"], PROMPT, decoded)
            out.append((s - last, s, at + s))
    return out


def main() -> None:
    G, P, S = facts.layout()
    facts.print_heading(f"{G} x {P}; a prompt of {PROMPT} tokens; median, nine in ten")
    of = lambda v: f"{st.median(v):.1f},{recovery.quantile(v, 0.9):.1f}"
    for k, f in ((2, 0.5), (5, 0.5), (5, 0.75), (5, 0.8)):
        for decoded in (20, 100, 1000, 2000):
            after, lost, pause = zip(*drawn(k, f, decoded), strict=True)
            key = f"k{k}_f{round(f * 100)}_n{decoded}"
            facts.say(f"{key}_after_ready_s", of(after), f"{decoded} tokens decoded: from the last weights in")
            facts.say(f"{key}_from_loss_s", of(lost), "... from the loss to the next token")
            facts.say(f"{key}_pause_s", of(pause), "... from the token before to it")
            head = sum(x < shard_lost.HEAD_S + 1e-6 for x in after) / len(after)
            facts.say(f"{key}_head_alone", f"{head * 100:.0f}%", "... of them, the next token waits for the head alone")


if __name__ == "__main__":
    main()
