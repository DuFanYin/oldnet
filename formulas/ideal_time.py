"""The ceiling: the least time the device and the network leave a decode token, and a request's ideal time.

A token walked node by node, on the profile's compute and the network's one-way delays, jitter and rate, each datagram
with IP's and UDP's header alone and the kernel's work, nothing of the protocol's: no work of its own, no parity, no
value waited for once it is produced, and a stage's output produced as early as its last stretches allow. Two ways to
go:

  as_now     the all-reduces as they are done, two rounds of slices: what this way could reach were the protocol free
  ceiling    the best way found: beside the first round's slices, on an uplink that waits for the others', a share of
             each node's partial sum given whole to all; while it waits, a node reads its next stretch's first weights
             into its cache; the head's input sent on in slices, a round more, and each shard's best token given to
             stage 0 at once. None of the three is done by the protocol

The yardstick is the ceiling: a token within SHARE of it passes. No bound below it is proved: a better way would lower
it. A request's ideal time (ideal_s) goes by it:

  t_ideal = t_in + (m + G - 1) t_chunk + (n - 1) t_token

m the prompt's chunks (a pipeline, full), t_chunk a chunk on a stage, n the tokens generated, t_in a poll
period at most and the request's way to the nodes. t_chunk is measured, not reckoned.
"""

import math
import random
import statistics as st

from . import facts, link, slices, token_time

SHARE = 0.85  # the part of the ceiling's pace a token must reach
WHOLE = 0.4  # of a partial sum, given whole at once: as the yardstick was set (0.45 would lower it by 0.02 s)
READ_AHEAD_MS = 3.5  # of a stretch: what of its weights a core's 2 MiB of cache takes meanwhile, at the memory's rate
TOKEN = 8  # bytes: a shard's best token and its score
CHUNK_STAGE_S = 0.715  # a prompt's chunk on a stage, the pipeline full: measured (an earlier simulator)


class Walk:
    """tokens walked, `trials` of them on one stream of draws"""

    def __init__(s, whole=0.0, read_ahead=0.0, trials=60, seed=1):
        s.w, s.f, s.ahead, s.trials = token_time.target(), whole, read_ahead, trials
        s.rng = random.Random(seed)
        f, (into, *_) = link.fmt(), facts.device()["core"]
        s.beside, s.piece, s.work = f["ip_udp_header_bytes"], f["piece_bytes"], into / 1e6

    def out(s, b):
        """ms a value takes the uplink, each piece with IP's and UDP's header"""
        return s.w.l(b + math.ceil(b / s.piece) * s.beside)

    def way(s, b):
        """ms to a node and its downlink, a datagram of b bytes, but the jitter"""
        return s.w.d + (b + s.beside) * 8 / s.w.down_mbit / 1e3

    def round(s, send, b, to_next=False):
        return slices.round_of(send, s.out(b), s.way(b), 2 * s.w.j, s.rng, to_next, s.work)

    def allreduce(s, produced_at, to_next=False):
        """when each node goes on: of its own stage, or of the next"""
        b, P = s.w.partial_sum * (1 - s.f), s.w.P
        first = s.round(produced_at, b / P, to_next)
        end = s.round(first, b / P)
        if not s.f:
            return end
        # the share given whole, behind the first round's slices
        whole, n = s.w.partial_sum * s.f, P if to_next else P - 1
        datagrams = math.ceil(whole / s.piece)
        behind = [t + n * s.out(b / P) for t in produced_at]
        got = slices.round_of(
            behind, s.out(whole), s.way(whole / datagrams), 2 * s.w.j, s.rng, to_next, s.work * datagrams
        )
        return [max(x) for x in zip(end, got, strict=True)]

    def last_of(s, n):
        return max(s.rng.random() for _ in range(n)) * 2 * s.w.j

    def stages(s):
        """from the token at stage 0 to the last stage's last stretch, the last node's"""
        w = s.w
        t = [0.0] * w.P
        for g in range(w.G):
            stretch = w.c[g] - s.ahead
            for b in w.allreduces[g]:
                produced_at = [x + stretch for x in t]
                # (a small one whole, one round)
                t = s.allreduce(produced_at) if b > w.piece else s.round(produced_at, b)
            if g == w.G - 1:
                return max(t) + stretch
            # the last two stretches: its output is produced as they begin, but its partial sum
            stage_outputs = [x + s.out(w.stage_output) for x in t]
            produced_at = [max(x + stretch + w.c[g], h) for x, h in zip(t, stage_outputs, strict=True)]
            t = s.allreduce(produced_at, True)
            t = [max(x, h + s.way(s.piece) + s.last_of(1) + s.work) for x, h in zip(t, stage_outputs, strict=True)]
        raise AssertionError

    def head_as_now(s):
        """the head's input whole to a node of every other stage, their bests back, all-reduced, and the token on"""
        w = s.w
        ends = []
        for _ in range(w.P):
            there = [(i + 1) * s.out(w.headin) + w.d + 2 * w.j * s.rng.random() for i in range(w.G - 1)]
            back = max(x + w.head_ms + w.d + 2 * w.j * s.rng.random() for x in there)
            ends.append(back + s.out(TOKEN))
        return max(s.round(ends, TOKEN * w.G)) + w.d + s.last_of(w.P) + s.out(TOKEN)

    def head_at_best(s):
        """... in slices, a round among each stage's nodes more, and every shard's best to stage 0 at once"""
        w = s.w
        b = w.headin / w.P
        far = max((i + 1) * s.out(b) + 2 * w.j * s.rng.random() for i in range(w.G - 1)) + w.d
        got = far + max((i + 1) * s.out(b) + 2 * w.j * s.rng.random() for i in range(w.P - 1)) + w.d
        return got + w.head_ms + w.d + s.last_of(w.G * w.P)

    def token_s(s, head):
        return st.mean(s.stages() + head() + s.w.rows for _ in range(s.trials)) / 1e3


def as_now_s():
    w = Walk()
    return w.token_s(w.head_as_now)


def ceiling_s():
    w = Walk(WHOLE, READ_AHEAD_MS)
    return w.token_s(w.head_at_best)


def ideal_s(chunks, tokens, token_s):
    return (chunks + facts.layout()[0] - 1) * CHUNK_STAGE_S + (tokens - 1) * token_s


def main():
    G, P, S = facts.layout()
    t = token_time.MEASURED_DEFAULT_S
    facts.print_heading(f"{G} x {P}, one node a shard, no loss; seconds")
    now, least = as_now_s(), ceiling_s()
    facts.say("as_now_s", f"{now:.2f}", "a token as it is done, the protocol free")
    facts.say("ceiling_s", f"{least:.2f}", "... the best way found")
    facts.say("passes_s", f"{least / SHARE:.2f}", f"a token at {SHARE * 100:.0f}% of the ceiling's pace")
    facts.say("reached", f"{least / t * 100:.0f}%", f"of the ceiling's pace by the token measured, {t} s")
    facts.say("reached_as_now", f"{now / t * 100:.0f}%", "... of what this way could reach")
    facts.print_heading(f"a prompt; a chunk on a stage {CHUNK_STAGE_S} s (measured)")
    facts.say("prompt_30_chunks_s", f"{ideal_s(30, 1, least):.1f}", "30 chunks through every stage")


if __name__ == "__main__":
    main()
