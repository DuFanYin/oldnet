"""A shard with none of its nodes left: how long the request waits for the one sent there.

ready     found (F after their last word, link.last_word_s old as they went, every node takes those of the shard as
          gone; the one to go goes at its next gossip interval, C / 2 on average) + the weights: read (R), or pulled of
          the m left that store them (link.pull_s) and read
the step under way when they went, past the shard's stage already: its token waits for the shard's rows of the head
          alone, HEAD_S after ready; the next step then comes to the stage g g / G of a token later, the replay
          begun at ready: replay - g t / G more
not there yet, or under way on that stage: ready + replay, and on from the start of that stage's step

a stage's nodes all lost, their logs with them: the stage makes its steps anew, each t / G, the other stages none

one of a shard's nodes lost, another there: the step under way waits where it next takes a value of the lost one. Who
          left an ask with it says the ask again a refresh interval after it last did, on a clock of its own that the
          loss does not move; the lost one does not answer, 4 A later it is unresponsive (link.silent_s) and another of
          its shard is asked, a round trip. At the most T + 4 A + a round trip after the value was due; the value due
          as the node is lost, T / 2 of it on average with one asker, T n / (n + 1) with the last of n whose clocks
          are apart. A value of an all-reduce under way, whose other values have come, is asked for a retry interval
          after them and again each a: 4 A after the first, another of the shard is asked, which has the partial sum
          if its own all-reduce is not done and the sum alone after (asked a retry interval later): mate_lost_now_s.
          A value due later than T + 4 A + a round trip after the loss waits for nothing: over the moment of a loss,
          a token of t, E[(r + s)^2] / (2 t) with r even on (0, T) and s = 4 A + a round trip
"""

import math

from . import facts, link, replay, token_time

HEAD_S = 0.08  # a shard's rows of the head, asked for and given, once its weights are in: measured


def found_s() -> float:
    return link.settings()["failure_timeout_ms"] / 1e3 - link.last_word_s() + link.gossip_interval_s() / 2


def ready_s(m: int | None = None, askers: int = 1) -> float:
    """from the loss; m: the nodes left that store the shard when the one sent there does not"""
    return found_s() + (link.pull_s(m, askers) if m else 0) + link.load_s()


def later_s(stage: int, at: float, ready: float, prompt: int, decoded: int) -> tuple[float, float]:
    """by how much the request is later for it, `at` seconds into a step when the shard was lost, the shard's node
    ready `ready` seconds after: of this token, of the next"""
    G, t = facts.layout()[0], token_time.decode_s()
    there, r = stage * t / G, replay.steps_s(stage, prompt, decoded)
    if at >= there + t / G:
        return max(0.0, ready + HEAD_S - (t - at)), max(0.0, r - there)
    return max(0.0, ready + r - (there - at)), 0.0


def kept_ask_moved_s() -> float:
    """From a kept ask said again to a node that is gone until another of its shard has answered it."""
    return link.silent_s() + 2 * link.mean_one_way_s()


def mate_lost_s(askers: float = math.inf) -> float:
    """One of a shard's nodes lost, another there, a value of it due as it is lost: how long the step waits for it.
    askers: those that take the value, the step going on with the last of them, their clocks apart (inf: the most)."""
    T = link.settings()["refresh_interval_ms"] / 1e3
    return (T if askers == math.inf else T * askers / (askers + 1)) + kept_ask_moved_s()


def mate_lost_now_s() -> float:
    """... a value of an all-reduce under way, the others' come: asked a retry interval later, another of the shard
    asked once the node is unresponsive, and that one's sum a retry interval after its partial sum is not had."""
    return 2 * link.a_s() + kept_ask_moved_s()


def mate_lost_token_s() -> float:
    """... what a node lost at any moment takes of the request, on average."""
    T, s = link.settings()["refresh_interval_ms"] / 1e3, kept_ask_moved_s()
    return (T * T / 3 + T * s + s * s) / (2 * token_time.decode_s())


def anew_s(steps: int) -> float:
    """a stage's steps made anew, no log of them left"""
    return steps * token_time.decode_s() / facts.layout()[0]


def main() -> None:
    G = facts.layout()[0]
    t = token_time.MEASURED_DEFAULT_S
    facts.print_heading(
        f"{G} stages; a token {t} s (measured); a prompt of 18 tokens; averaged over the stage and the moment"
    )
    facts.say("found_s", f"{found_s():.1f}")
    facts.say("mate_lost_s", f"{mate_lost_s():.2f}", "another there on its shard: the step waits so long at the most")
    facts.say("mate_lost_one_s", f"{mate_lost_s(1):.2f}", "... on average, one node taking the value")
    P = facts.layout()[1]
    facts.say("mate_lost_stage_s", f"{mate_lost_s(P):.2f}", f"... {P} taking it, the step going on with the last")
    facts.say("mate_lost_now_s", f"{mate_lost_now_s():.2f}", "... a value of an all-reduce under way")
    facts.say("mate_lost_token_s", f"{mate_lost_token_s():.3f}", "... of the request, a node lost at any moment")
    facts.say("stage_anew_2048_min", f"{anew_s(2048) / 60:.0f}", "a stage with no log left: its steps made anew")
    for name, kw in (("stored", {}), ("pulled_4", dict(m=4)), ("pulled_2", dict(m=2)), ("pulled_1", dict(m=1))):
        ready = ready_s(**kw)
        facts.say(f"{name}_ready_s", f"{ready:.0f}")
        for n in (20, 100, 1000, 2000):
            later = [sum(later_s(g, (i + 0.5) / 20 * t, ready, 18, n)) for g in range(G) for i in range(20)]
            facts.say(f"{name}_n{n}_s", f"{sum(later) / len(later):.0f}", f"later, {n} tokens decoded")


if __name__ == "__main__":
    main()
