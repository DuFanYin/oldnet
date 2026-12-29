"""Traffic: what the nodes send, while a request goes on and stretch by stretch after a share of them is destroyed.

A value goes to each node that wants it, one copy each. So what is sent for a step is what the nodes there take of it:

  a step       of every node there, its stage's (token_time.step_sent_bytes, every node given its values by one of the
               shard's that makes them: the mean of a stage is its own whatever the shards' numbers of nodes)
  said         by every node all along, a step going on or not: the kept asks said again each T and their answers
               (token_time.Token.polls, a datagram each), and gossip (link.gossip_traffic)

After a loss, a stretch after another:
  found        nothing but what is said
  pulled       each shard that no node to spare stores: its weights once, of five givers at the most, whose links up are
               full all along; the others' are as they were
  filled       who came from another stage takes that stage's log so far: the values a step takes (log.inputs), a step
               after another, behind what a step waits for
  replayed     nothing: of a node's own log
  after        a step again, of the nodes left: less in all, as fewer are given it
"""

import statistics as st
from collections.abc import Collection, Mapping

from . import facts, link, log, recovery, token_time


def step_bytes(tokens: int = 1, head: bool = True) -> float:
    """what a node sends for a step, on average over the stages"""
    inputs = token_time.target()
    return st.mean(token_time.step_sent_bytes(inputs, g, tokens, head) for g in range(inputs.G))


def said_bytes_s(N: int) -> float:
    """what a node of N says a second besides values"""
    inputs = token_time.target()
    polls = token_time.Token(inputs, token_time.NAMES).polls / (inputs.T / 1e3)
    return polls * link.asking_bytes() + link.gossip_traffic(N)[1] / link.gossip_interval_s()


def request_bytes(prompt: int, tokens: int, chunk: int = 8) -> float:
    """what a node sends for the steps of a request: the prompt's chunks, then a step a token but the last"""
    chunks = [min(chunk, prompt - at) for at in range(0, prompt, chunk)]
    whole, last = chunks[:-1], chunks[-1]  # only the last makes a token
    return sum(step_bytes(n, head=False) for n in whole) + step_bytes(last) + (tokens - 1) * step_bytes()


def shard_sent_bytes(stage: int) -> float:
    """a shard's weights as they are sent, a parity a run of pieces"""
    return link.sent_bytes(facts.plan().stages[stage]["weights"])


def filled_bytes(stage: int, tokens: int) -> float:
    """the log of so many tokens of a stage, taken by one node"""
    return tokens * sum(link.sent_bytes(b) for b in log.inputs(stage))


def moved_bytes(goes: Mapping[int, int], pulls: Collection[int], tokens: int) -> tuple[float, float]:
    """(pulled, filled): sent for those that go (by vacated shard, the node), `pulls` of them with no weights"""
    _, P, S = facts.layout()
    pulled = sum(shard_sent_bytes(q // P) for q in pulls)
    return pulled, sum(filled_bytes(q // P, tokens) for q, n in goes.items() if n % S // P != q // P)


def main() -> None:
    G, P, S = facts.layout()
    U, t = link.uplink_bps() / 8, token_time.decode_s()
    share = lambda b, s: f"{b / s / U * 100:.1f}%"
    facts.print_heading(f"{G} x {P}; a link up {U / 1e6:.1f} MB/s; a token {t:.2f} s")
    facts.say("step_kb", f"{step_bytes() / 1e3:.0f}", "a node sends a token, the stages' mean")
    for N in (S, S * 5):
        facts.say(f"said_{N}_kb_s", f"{said_bytes_s(N) / 1e3:.1f}", "... says a second besides")
        facts.say(f"going_{N}_share", share(step_bytes() + said_bytes_s(N) * t, t), "of its link up, a request on")
        facts.say(f"said_{N}_share", share(said_bytes_s(N), 1), "... standing still")
        sent = N * (request_bytes(18, 2048) + said_bytes_s(N) * 2048 * t)
        facts.say(f"request_2048_{N}_tb", f"{sent / 1e12:.2f}", "all of them, a request of 2048 tokens")
    facts.say("pulled_shard_mb", f"{shard_sent_bytes(1) / 1e6:.0f}", "a shard's weights on the link")
    for n in (100, 1000, 2000):
        facts.say(f"filled_{n}_mb", f"{filled_bytes(1, n) / 1e6:.0f}", f"a stage's log of {n} tokens, to a node")
    for k, f in ((2, 0.5), (5, 0.5), (5, 0.75), (5, 0.8)):
        cluster = recovery.Cluster(k)
        rs, left = recovery.cell(cluster, f), round(cluster.N * (1 - f))
        key = f"k{k}_f{round(f * 100)}"
        pulled = [moved_bytes(r["goes"], r["pulls"], 0)[0] for r in rs]
        facts.say(f"{key}_pulled_gb", f"{st.median(pulled) / 1e9:.2f}", "the weights pulled, all")
        for n in (100, 2000):
            filled = [moved_bytes(r["goes"], r["pulls"], n)[1] for r in rs]
            facts.say(f"{key}_filled_{n}_gb", f"{st.median(filled) / 1e9:.2f}", f"the logs filled, {n} tokens on")
        while_pulled = [b / (left * r["pull"] * U) for b, r in zip(pulled, rs, strict=True) if r["pull"]]
        if while_pulled:
            facts.say(f"{key}_pull_share", f"{st.median(while_pulled) * 100:.0f}%", "of all links up left, meanwhile")
            busy = st.median(r["pull"] for r in rs if r["pull"])
            facts.say(f"{key}_busiest_s", f"{busy:.0f}", "the busiest givers' links up are full")
        after = left * step_bytes() / (cluster.N * step_bytes())
        facts.say(f"{key}_after", f"{after * 100:.0f}%", "sent a token after, of what was before")


if __name__ == "__main__":
    main()
