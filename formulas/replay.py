"""Replay, and the log filled: how long until a node whose KV cache is gone computes with the others again.

a step replayed    t_r: the stage's step on the node alone (stage_ms + stage_ops_ms, a prompt's chunk stage_token_ms
                   more each token more), nothing asked of another node; the protocol called as each stretch of
                   compute ends and as each value of the step is read of the log; the last stage, its rows of the
                   head too. The compute has what the core's other work leaves: the ticks and, where no other node of
                   the shard is there, the asks of the others of its stage, each T again, for what it has yet to make
                   (planning::replay_step_s, which a simulation's oracle times a catch-up by; run_rates_test.cpp holds
                   the two the same)
the request still  t = R + n t_r: no other node of the shard has its KV cache there
going on           t = (R + n t_r) / (1 - t_r / t_token): another node of the shard computes on
the log filled     the values a step takes (log.inputs) of m others of the stage, in the background; for a snapshot
                   to be installed the stage's output too. A step takes the longer of two: 8 b_w / min(D, m U), b_w
                   their bytes as they are sent (link.sent_bytes); and a fifth of a round, for no more than so many
                   steps (link.MAX_PROVIDERS) are asked for and not written yet. A round: the ask waits half a tick,
                   the largest value comes (link.value_s), the step is written; while the shard's weights are loaded,
                   a part of the load is read before it, for the two take turns
a request put off  one written before it comes to be known: its steps made so far are replayed once it is its turn
                   again: t_r / t_token of what they took
"""

from . import facts, link, log, token_time

CHUNK = 8  # tokens a step of a prompt


def core_share(asked: bool) -> float:
    """the core's part that the ticks take, and (asked) the asks of the others of the stage"""
    p, s = facts.profile(), link.settings()
    i, o, _, _ = facts.device()["core"]
    ask = (i + o) / 1e6 + facts.core_ms(p["work_message"])
    others = (facts.layout()[1] - 1) * ask / (link.a_s() * 1e3) if asked else 0
    return facts.core_ms(p["work_tick"]) / s["tick_ms"] + others


def step_s(stage: int, tokens: int = 1, asked: bool = True) -> float:
    p, G = facts.profile(), facts.layout()[0]
    # a compute's answer reaches the protocol, and it goes on
    stretch = facts.core_ms(p["work_call"]) + token_time.CB_MS / 2
    own, last = len(log.allreduces(stage)), stage == G - 1
    calls = (1 + own + 1) * stretch + len(log.inputs(stage)) * facts.core_ms(p["work_call"])
    head = p["head_ms"] + 2 * stretch if last else 0
    alone = p["stage_ms"][stage] + p["stage_ops_ms"][stage] + (tokens - 1) * p["stage_token_ms"][stage]
    return (alone + calls + head) / 1e3 / (1 - core_share(asked))


def mean_step_s(asked: bool = True) -> float:
    G = facts.layout()[0]
    return sum(step_s(g, asked=asked) for g in range(G)) / G


def steps_s(stage: int, prompt: int, decoded: int) -> float:
    """a prompt's tokens and the steps decoded after it, replayed"""
    chunks = [min(CHUNK, prompt - at) for at in range(0, prompt, CHUNK)]
    return sum(step_s(stage, n) for n in chunks) + decoded * step_s(stage)


def going_on_s(n: int) -> float:
    t = mean_step_s(asked=False)
    return (link.load_s() + n * t) / (1 - t / token_time.decode_s())


def filled_values(stage: int, installs: bool = False) -> list[float]:
    """the bytes of what is filled of a step, one each. installs: a snapshot is to be installed past it, so that no
    replay makes the stage's output"""
    return log.inputs(stage) + ([facts.profile()["handed_bytes"]] if installs and stage < facts.layout()[0] - 1 else [])


def filled_on_link_s(stage: int, providers: int, installs: bool = False) -> float:
    """a step filled, were as many asked for at once as the links carry: their uplinks, or the taker's down"""
    dev = facts.device()
    bits = 8 * sum(link.sent_bytes(b) for b in filled_values(stage, installs))
    return bits / (min(dev["link_down_mbit"], providers * dev["link_up_mbit"]) * 1e6)


def backfill_s(stage: int, steps: int, providers: int, installs: bool = False, loading: bool = False) -> float:
    """that many steps filled of so many others of the stage. loading: beside a load of the shard's weights"""
    values = filled_values(stage, installs)
    round_s = link.tick_s() / 2 + link.value_s(max(values)) + log.on_storage_s(values)
    round_s += link.range_read_s() if loading else 0
    return steps * max(filled_on_link_s(stage, providers, installs), round_s / link.MAX_PROVIDERS)


def main() -> None:
    G, P, _ = facts.layout()
    t = token_time.MEASURED_DEFAULT_S
    facts.print_heading(f"{G} stages; a token {t} s (measured); a shard's weights read in {link.load_s():.2f} s")
    for name, g in (("stage1", 1), ("stage2", 2), ("last", G - 1)):
        facts.say(f"replay_{name}_ms", f"{step_s(g) * 1e3:.0f}")
    facts.say("replay_mean_ms", f"{mean_step_s() * 1e3:.0f}")
    facts.say("put_off_share", f"{mean_step_s() / t * 100:.1f}%", "a request put off: of the time its steps took")
    facts.say("replay_prompt_18_last_s", f"{steps_s(G - 1, 18, 0):.2f}")
    for n in (10, 100, 1000, 2048):
        facts.say(f"still_{n}_s", f"{link.load_s() + n * mean_step_s():.0f}", "the request still, a middling stage")
        facts.say(f"going_{n}_s", f"{going_on_s(n):.0f}", "... going on")
    facts.say("replay_2048_mean_min", f"{2048 * mean_step_s() / 60:.1f}")
    facts.say("replay_2048_last_min", f"{2048 * step_s(G - 1) / 60:.1f}")
    for m in (1, P - 1):
        facts.say(f"fill_cell_m{m}_ms", f"{backfill_s(1, 1, m) * 1e3:.0f}", f"of {m} of the stage")
    facts.say("fill_2048_s", f"{backfill_s(1, 2048, P - 1):.0f}")
    for what, installs in (("", False), ("_to_install", True)):
        on_link_s = filled_on_link_s(1, P - 1, installs)
        both = f"{backfill_s(1, 1, P - 1, installs) * 1e3:.1f},{on_link_s * 1e3:.1f}"
        facts.say(f"fill_step{what}_ms", both, "a step filled; were the downlink kept full")


if __name__ == "__main__":
    main()
