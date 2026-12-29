"""A shard with none of its nodes left: how long the request waits for the one sent there.

ready     found (F after their last word, link.last_word_s old as they went, every node takes those of the shard as
          gone; the one to go goes at its next gossip interval, C / 2 on average) + the weights: read (R), or pulled of
          the m left that store them (link.pull_s) and read
the step under way when they went, past the shard's stage already: its token waits for the shard's rows of the head
          alone, HEAD_S after ready; the next step then comes to the stage g g / G of a token later, the replay
          begun at ready: replay - g t / G more
not there yet: ready + replay, and on from that stage

a stage's nodes all lost, their logs with them: the stage makes its steps anew, each t / G, the other stages none

one of a shard's nodes lost, another there: a value asked of it is asked of another once it is silent (4 A), and has
          come an answer's time (A) later, at the most
"""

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
    if at > there:
        return max(0.0, ready + HEAD_S - (t - at)), max(0.0, r - there)
    return max(0.0, ready + r - (there - at)), 0.0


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
    mate_lost = 5 * link.retry_interval_s()
    facts.say("mate_lost_s", f"{mate_lost:.2f}", "another there on its shard: the step waits so long at the most")
    facts.say("stage_anew_2048_min", f"{anew_s(2048) / 60:.0f}", "a stage with no log left: its steps made anew")
    for name, kw in (("stored", {}), ("pulled_4", dict(m=4)), ("pulled_2", dict(m=2)), ("pulled_1", dict(m=1))):
        ready = ready_s(**kw)
        facts.say(f"{name}_ready_s", f"{ready:.0f}")
        for n in (20, 100, 1000, 2000):
            later = [sum(later_s(g, (i + 0.5) / 20 * t, ready, 18, n)) for g in range(G) for i in range(20)]
            facts.say(f"{name}_n{n}_s", f"{sum(later) / len(later):.0f}", f"later, {n} tokens decoded")


if __name__ == "__main__":
    main()
