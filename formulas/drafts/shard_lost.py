"""Draft. A shard lost with every node of it, the values kept: the pause, segment by segment.

pause = half a token (to the fault, on average) + found (F + F / 4 + T / 2) + assigned (a trip and a bit)
        + the weights (read, or pulled and read) + n_0 cells replayed (the roster told meanwhile, and the log filled)
"""

from .. import facts, link, token_time
from . import replay

ASSIGNED_S = 0.05  # assigned and told


def main():
    s = link.settings()
    F, T = s["failure_timeout_ms"] / 1e3, s["poll_ms"] / 1e3
    t = token_time.MEASURED_DEFAULT_S
    G = int(facts.profile()["stages"])
    base = t + F + F / 4 + T / 2 + ASSIGNED_S + link.load_s()
    facts.head(f"{G} stages; a token {t} s (measured); F {F:.0f} s")
    for n0 in (20, 100):
        facts.say(f"stored_n{n0}_s", f"{base + n0 * replay.step_s(1):.0f}", "the replacement's storage holds the shard")
    facts.say("stored_longest_s", f"{base + 2048 * replay.step_s(1):.0f}-{base + 2048 * replay.step_s(G - 1):.0f}")
    facts.say(
        "pulled_s", f"{base + link.pull_one_s(link.shard_bytes()):.0f}", "pulled of the one storer left, + n_0 t_r"
    )


if __name__ == "__main__":
    main()
