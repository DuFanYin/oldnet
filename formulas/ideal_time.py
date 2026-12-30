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

import bisect
import functools
import math
import random
import statistics as st
from collections.abc import Callable

from . import facts, link, slices, token_time

SHARE = 0.85  # the part of the ceiling's pace a token must reach
READ_AHEAD_MS = 3.5  # of a stretch: what of its weights a core's 2 MiB of cache takes meanwhile, at the memory's rate
TOKEN = 8  # bytes: a shard's best token and its score
CHUNK_STAGE_S = 0.715  # a prompt's chunk on a stage, the pipeline full: measured in simulation


class Walk:
    """tokens walked, `trials` of them on one stream of draws"""

    def __init__(self, whole: float = 0.0, read_ahead: float = 0.0, trials: int = 60, seed: int = 1) -> None:
        self.inputs, self.f, self.ahead, self.trials = token_time.target(), whole, read_ahead, trials
        self.rng = random.Random(seed)
        f, (into, *_) = link.fmt(), facts.device()["core"]
        self.beside, self.piece, self.work = f["ip_udp_header_bytes"], f["piece_bytes"], into / 1e6

    def out(self, b: float) -> float:
        """ms a value takes the uplink, each piece with IP's and UDP's header"""
        return self.inputs.uplink_ms(b + math.ceil(b / self.piece) * self.beside)

    def way(self, b: float) -> float:
        """ms to a node and its downlink, a datagram of b bytes, but the jitter"""
        return self.inputs.d + (b + self.beside) * 8 / self.inputs.down_mbit / 1e3

    def round(self, send: list[float], b: float, to_next: bool = False) -> list[float]:
        return slices.round_of(send, self.out(b), self.way(b), 2 * self.inputs.j, self.rng, to_next, self.work)

    def allreduce(self, produced_at: list[float], to_next: bool = False) -> list[float]:
        """when each node goes on: of its own stage, or of the next"""
        b, P = self.inputs.partial_sum * (1 - self.f), self.inputs.P
        first = self.round(produced_at, b / P, to_next)
        end = self.round(first, b / P)
        if not self.f:
            return end
        # the share given whole, behind the first round's slices
        whole, n = self.inputs.partial_sum * self.f, P if to_next else P - 1
        datagrams = math.ceil(whole / self.piece)
        behind = [t + n * self.out(b / P) for t in produced_at]
        got = slices.round_of(
            behind,
            self.out(whole),
            self.way(whole / datagrams),
            2 * self.inputs.j,
            self.rng,
            to_next,
            self.work * datagrams,
        )
        return [max(x) for x in zip(end, got, strict=True)]

    def last_of(self, n: int) -> float:
        return max(self.rng.random() for _ in range(n)) * 2 * self.inputs.j

    def stages(self) -> float:
        """from the token at stage 0 to the last stage's last stretch, the last node's"""
        inputs = self.inputs
        t = [0.0] * inputs.P
        for g in range(inputs.G):
            stretch = inputs.c[g] - self.ahead
            for b in inputs.allreduces[g]:
                produced_at = [x + stretch for x in t]
                # (a small one whole, one round)
                t = self.allreduce(produced_at) if b > inputs.piece else self.round(produced_at, b)
            if g == inputs.G - 1:
                return max(t) + stretch
            # the last two stretches: its output is produced as they begin, but its partial sum
            stage_outputs = [x + self.out(inputs.stage_output) for x in t]
            produced_at = [max(x + stretch + inputs.c[g], h) for x, h in zip(t, stage_outputs, strict=True)]
            t = self.allreduce(produced_at, True)
            t = [
                max(x, h + self.way(self.piece) + self.last_of(1) + self.work)
                for x, h in zip(t, stage_outputs, strict=True)
            ]
        raise AssertionError

    def head_as_now(self) -> float:
        """the head's input whole to a node of every other stage, their bests back, all-reduced, and the token on"""
        inputs = self.inputs
        ends = []
        for _ in range(inputs.P):
            there = [
                (i + 1) * self.out(inputs.headin) + inputs.d + 2 * inputs.j * self.rng.random()
                for i in range(inputs.G - 1)
            ]
            back = max(x + inputs.head_ms + inputs.d + 2 * inputs.j * self.rng.random() for x in there)
            ends.append(back + self.out(TOKEN))
        return max(self.round(ends, TOKEN * inputs.G)) + inputs.d + self.last_of(inputs.P) + self.out(TOKEN)

    def head_at_best(self) -> float:
        """... in slices, a round among each stage's nodes more, and every shard's best to stage 0 at once"""
        inputs = self.inputs
        b = inputs.headin / inputs.P
        far = max((i + 1) * self.out(b) + 2 * inputs.j * self.rng.random() for i in range(inputs.G - 1)) + inputs.d
        got = (
            far + max((i + 1) * self.out(b) + 2 * inputs.j * self.rng.random() for i in range(inputs.P - 1)) + inputs.d
        )
        return got + inputs.head_ms + inputs.d + self.last_of(inputs.G * inputs.P)

    def token_s(self, head: Callable[[], float]) -> float:
        return st.mean(self.stages() + head() + self.inputs.rows for _ in range(self.trials)) / 1e3


def as_now_s() -> float:
    walk = Walk()
    return walk.token_s(walk.head_as_now)


@facts.cached
def ceiling() -> tuple[float, int]:
    """(a token the best way found, s; the share of a partial sum given whole at once with which it is the least, %).
    An all-reduce ends with the later of two: the slices, sooner the more is given whole, and what is given whole,
    later. So a token takes less with each hundredth more up to that share, and more with each beyond it."""

    @functools.cache
    def token_s(percent: int) -> float:
        walk = Walk(percent / 100, READ_AHEAD_MS)
        return walk.token_s(walk.head_at_best)

    best = bisect.bisect_left(range(100), True, key=lambda percent: token_s(percent + 1) >= token_s(percent))
    return token_s(best), best


def ceiling_s() -> float:
    return ceiling()[0]


def ideal_s(chunks: int, tokens: int, token_s: float) -> float:
    return (chunks + facts.layout()[0] - 1) * CHUNK_STAGE_S + (tokens - 1) * token_s


def main() -> None:
    G, P, S = facts.layout()
    t = token_time.MEASURED_DEFAULT_S
    facts.print_heading(f"{G} x {P}, one node a shard, no loss; seconds")
    now, (least, whole) = as_now_s(), ceiling()
    facts.say("as_now_s", f"{now:.2f}", "a token as it is done, the protocol free")
    facts.say("ceiling_s", f"{least:.2f}", "... the best way found")
    facts.say("ceiling_whole", f"{whole}%", "... of each partial sum given whole at once")
    facts.say("passes_s", f"{least / SHARE:.2f}", f"a token at {SHARE * 100:.0f}% of the ceiling's pace")
    facts.say("reached", f"{least / t * 100:.0f}%", f"of the ceiling's pace by the token measured, {t} s")
    facts.say("reached_as_now", f"{now / t * 100:.0f}%", "... of what this way could reach")
    facts.print_heading(f"a prompt; a chunk on a stage {CHUNK_STAGE_S} s (measured)")
    facts.say("prompt_30_chunks_s", f"{ideal_s(30, 1, least):.1f}", "30 chunks through every stage")


if __name__ == "__main__":
    main()
