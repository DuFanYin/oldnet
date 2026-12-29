"""Other ways to go on after a shard is lost, as nodes come and go: churn.pace_of with what a stop makes again, and how
long a node back takes, put in. The nodes, who finds and fills a shard, its weights are the protocol's in all of them.

  log            as it is: who took the shard replays its log, a step at a time; the others wait
  log_chunks     the same, 8 steps at a time as a prompt's (replay.step_s of 8). Not built: it wants ops that give the
                 same bits for a chunk as step by step
  tokens         no log: the tokens alone are kept, so that every stage makes every step again, the pipeline full. A
                 KV cache cannot go back a step (a recurrent layer), so nobody's is of use. In chunks of 8, which wants
                 the same ops: (p / 8 + G - 1) chunks (ideal_time.CHUNK_STAGE_S)
  tokens_steps   ... a step at a time: (p + G - 1) t / G
  A node back whose shard has another takes its KV cache of that one, (churn_drawn.snapshot_s), where there is no log
  (..._copied: with the log too). That is the best for it: what the request does meanwhile is not counted.

A stop ends when nothing was vacated for as long as one takes. That is the same odds, e^(-L D), whether the stops go on
side by side, each shard's replay by itself (the log), or each begins the whole again (the tokens alone).
"""

from . import churn, facts, ideal_time, link, replay, shard_lost, token_time
from .churn_drawn import HOUR, TOKENS, snapshot_s

CHUNK = replay.CHUNK
CELLS = [
    (2, 0, 2, 1 / 12),
    (2, 0, 24, 1),
    (5, 0, 2, 1 / 12),
    (5, 800, 5, 1 / 2),
    (5, 800, 24, 1),
    (5, 1200, 5, 1 / 2),
    (5, 1200, 10, 1 / 2),
    (5, 1200, 24, 1),
    (5, 1200, 72, 1),
    (5, 1200, 168, 1),
]


def chunked_step_s() -> float:
    """a step of the log replayed 8 at a time"""
    G = facts.layout()[0]
    return sum(replay.step_s(g, CHUNK) for g in range(G)) / G / CHUNK


def ways() -> dict[str, churn.Way]:
    """{name: (redone_s(p), back_s(p, t))}, as churn.pace_of takes them"""
    G, R, step, chunked = facts.layout()[0], link.load_s(), replay.mean_step_s(), chunked_step_s()
    replayed = lambda each: (lambda p: p * each, lambda p, t: (R + p * each) / (1 - each / t))
    copied = lambda p, t: R + snapshot_s()
    return {
        "log": replayed(step),
        "log_chunks": replayed(chunked),
        "log_copied": (replayed(step)[0], copied),
        "tokens": (lambda p: (p / CHUNK + G - 1) * ideal_time.CHUNK_STAGE_S, copied),
        "tokens_steps": (lambda p: (p + G - 1) * token_time.decode_s() / G, copied),
    }


def main() -> None:
    S = facts.layout()[2]
    t = token_time.decode_s()
    facts.print_heading(f"a token {t} s; the closed form alone; paces against nobody gone")
    facts.say("chunked_step_ms", f"{chunked_step_s() * 1e3:.1f}", "a step of the log replayed 8 at a time")
    for p in (100, 1000, TOKENS):
        for name in ("log", "log_chunks", "tokens", "tokens_steps"):
            facts.say(f"redone_{name}_{p}_s", f"{ways()[name][0](p):.0f}", f"made again, {p} steps on")
    stop = shard_lost.ready_s() + (TOKENS + 1) / 2 * chunked_step_s()
    facts.say(
        "stop_log_chunks_mean_s", f"{stop:.0f}", f"a shard lost at any step of {TOKENS}: until replayed, 8 at a time"
    )
    for k, X, up, off in CELLS:
        cell = (k, X, up * HOUR, off * HOUR, t)
        paces = {name: churn.pace_of(*cell, TOKENS, *way)[-1] for name, way in ways().items()}
        assert paces["log"] == churn.closed(*cell)[-1]
        paces["log_snapshot"] = churn.closed(*cell, snapshot=128)[-1]
        key = f"pace_{S * k - X}{'_left' if X else ''}_up{up}h_off{off * 60:.0f}m"
        facts.say(key, ",".join(f"{v:.2f}" for v in paces.values()), " ".join(paces))


if __name__ == "__main__":
    main()
