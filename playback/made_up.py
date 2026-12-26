"""A made-up timeline (timeline.md): no run's. It is for drawing what no run says yet (a stage's progress), and for
laying the page out before the runs are there; its source is "made-up", which the page's top line
says when it is pointed at.

  uv run -m playback.made_up [--replication 3] [--store 5] [--destroyed 65] [--blows 1] [--tokens 20]
                                [--prompt 18] [--seed 1]

The scene is one request while nodes are destroyed: `destroyed` percent of them, at 100 s, or in `blows` equal blows
40 s apart from 60 s on; sooner when the answer is short, for the first to fall half way through it.
The numbers are round ones near the model's (a token every 7.8 s through 20 stages, the
first later by 0.7 s for each piece of the prompt after its first); the recovery has the runs' shape and none of their
rules: each shard left with no node gets one from a shard that has two, it pulls the weights for two minutes or so,
it computes again the steps the shard was through, from the values the others kept, and the request goes on from the
stage where it stopped when no shard is empty. No node has a role of its own: there is no coordinator, and a node goes
to an empty shard of itself. None when there are too few nodes with a second one on their shard to
fill the empty shards (the request could not go on). A blow leaves each shard a node that stores it."""
import argparse
import random
import sys

import playback

ONE_BLOW = 100.0                # when a scene of one blow has it
FIRST_BLOW, BETWEEN_BLOWS = 60.0, 40.0          # and one of several
START = 2.091 + 5.5             # the computation's
STAGE_TIME = 0.39               # a stage's part of a token
MAX = "max"
PIECE, PIECE_TIME = 64, 0.7     # a prompt goes in pieces of so many tokens, one so long after another
NOTICED_AFTER = 4.0             # from a blow to the first node's going to an empty shard
PULL = (110.0, 150.0)           # a node's time from assigned to ready
REPLAY_STEP = 0.09              # a node's time for a step it computes again: it waits for no other node
GOES_ON_AFTER = 1.0             # from the last such node through with them to the computation going on


def timeline(stages=20, per_stage=16, replication=3, store=5, destroyed=65, blows=1, tokens=20, prompt=18, said=None,
             seed=1):
    """(run, events) of the scene, or None when the request could not go on, or was answered before the last blow. With
    a request's text (as said.py writes it) the prompt is as long as that one, and the tokens are its answer's."""
    if said:
        prompt, tokens = said["tokens"], len(said["answer"])
    rnd = random.Random(seed)
    shards = stages * per_stage
    nodes = replication * shards
    # the most a request can go on after: a node left for each shard
    most = destroyed == MAX
    lost = nodes - shards if most else round(nodes * destroyed / 100)
    pieces = -(-prompt // PIECE)        # of the prompt; the last gives the first token: it goes as a token does
    half = START + PIECE_TIME * (pieces - 1) + STAGE_TIME * stages * (tokens // 2 + 0.25)
    first_blow = round(min(half, ONE_BLOW if blows == 1 else FIRST_BLOW), 1)
    requester = nodes
    request = f"{requester}/1"
    events = [{"t": round(rnd.uniform(0.002, 0.07), 3), "e": "ready", "node": n, "shard": n % shards}
              for n in range(nodes)]
    events += [{"t": 1.0, "e": "request", "requester": requester, "request": 1},
               {"t": 2.091, "e": "admitted", "request": request, "lane": 0}]

    on = [True] * nodes
    ready = [True] * nodes
    shard = [n % shards for n in range(nodes)]
    longest = 0.0               # a node's time to compute the steps again
    coming = {}                 # a node on its way: the time it is ready

    def steps(at):
        """How many steps the computation is through by `at`: the prompt's pieces and the tokens."""
        at -= START + sum(b - a for a, b in stops if b <= at)
        prompt_time = PIECE_TIME * (pieces - 1)
        return max(0, int(min(at, prompt_time) / PIECE_TIME) + int(max(0, at - prompt_time) / (STAGE_TIME * stages)))

    empty_since, stops = None, []          # stops: (from, to) while some shard had no node
    for blow in range(blows):
        t = first_blow + blow * BETWEEN_BLOWS
        for n, at in list(coming.items()):          # those that arrived before this blow
            if at <= t:
                ready[n] = True
                del coming[n]
        alive = [n for n in range(nodes) if on[n]]
        for _ in range(1000):       # one that leaves each block of `store` shards a node that stores it
            taken = set(rnd.sample(alive, min(len(alive), lost * (blow + 1) // blows - lost * blow // blows)))
            if len({n % shards // store for n in range(nodes) if on[n] and n not in taken}) == -(-shards // store):
                break
        else:
            return None
        for n in sorted(taken):
            on[n] = ready[n] = False
            coming.pop(n, None)
            events.append({"t": t, "e": "off", "node": n})
        members = [[n for n in range(nodes) if on[n] and shard[n] == q] for q in range(shards)]
        lacking = [q for q in range(shards) if not members[q]]
        spare = sorted((q for q in range(shards) if sum(ready[n] for n in members[q]) > 1),
                       key=lambda q: -len(members[q]))
        at = t + NOTICED_AFTER
        for q in lacking:
            if not spare:
                return None
            source = spare[0]
            n = next(n for n in members[source] if ready[n])
            members[source].remove(n)
            if sum(ready[m] for m in members[source]) < 2:
                spare.pop(0)
            events.append({"t": round(at, 3), "e": "assigned", "node": n, "shard": q, "was": shard[n]})
            shard[n], ready[n] = q, False
            coming[n] = round(at + rnd.uniform(*PULL), 3)
            events.append({"t": coming[n], "e": "ready", "node": n, "shard": q})
            through = steps(t if empty_since is None else empty_since)
            if through:
                again = round(coming[n] + REPLAY_STEP * through, 3)
                events += [{"t": coming[n], "e": "replay", "node": n, "steps": through},
                           {"t": again, "e": "replayed", "node": n}]
                longest = max(longest, again - coming[n])
            at += 0.05
        if lacking and empty_since is None:
            empty_since = t
        last_blow = blow == blows - 1
        next_t = None if last_blow else t + BETWEEN_BLOWS
        filled = max(coming.values(), default=t)
        if empty_since is not None and (last_blow or filled < next_t):
            stops.append((empty_since, filled + longest + GOES_ON_AFTER))
            empty_since = None
    # a blow that came before the shards were filled dropped the ready events of the nodes it took
    off_at = {e["node"]: e["t"] for e in events if e["e"] == "off"}
    events = [e for e in events
              if not (e["e"] in ("ready", "replay", "replayed") and e["t"] > off_at.get(e["node"], 1e18))]

    t = START

    def stopped(until):
        """The computation halts before `until`, by a blow: it goes on (from t) once the shards are filled."""
        nonlocal t
        stop = next((s for s in stops if s[0] < until and t < s[1]), None)
        if stop:
            t = stop[1]
        return stop

    piece = 1
    while piece < pieces:
        if stopped(t + PIECE_TIME):
            continue
        events += [{"t": round(t + STAGE_TIME * (s + 1), 3), "e": "stage", "stage": s, "token": 0}
                   for s in range(stages) if not any(a < t + STAGE_TIME * (s + 1) < b for a, b in stops)]
        t += PIECE_TIME
        piece += 1
    for token in range(1, tokens + 1):
        stage = 0
        while stage < stages:
            if stopped(t + STAGE_TIME):
                continue
            t += STAGE_TIME
            events.append({"t": round(t, 3), "e": "stage", "stage": stage, "token": token})
            stage += 1
        events.append({"t": round(t, 3), "e": "token", "n": token})
    if t < first_blow + (blows - 1) * BETWEEN_BLOWS:
        return None
    events.append({"t": round(t, 3), "e": "done"})
    events.append({"t": round(t + 1.0, 3), "e": "end"})
    events.sort(key=lambda e: e["t"])
    run = {"source": "made-up", "stages": stages, "shards_per_stage": per_stage, "nodes": nodes, "tokens": tokens,
           "scene": {"name": "destroyed", "destroyed": round(100 * lost / nodes), "blows": blows,
                     **({"max": True} if most else {})},
           "prompt": said or {"tokens": prompt},
           "command": f"playback.made_up --replication {replication} --store {store} --destroyed {destroyed} "
                      f"--blows {blows} --tokens {tokens} --prompt {prompt} --seed {seed}"}
    return run, events


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--replication", type=int, default=3, help="nodes a shard")
    p.add_argument("--store", type=int, default=5, help="shards a node stores")
    p.add_argument("--destroyed", type=lambda x: x if x == MAX else int(x), default=65,
                   help="percent of the nodes, or max: as many as the request can go on after")
    p.add_argument("--blows", type=int, default=1)
    p.add_argument("--tokens", type=int, default=20)
    p.add_argument("--prompt", type=int, default=18, help="tokens of the prompt")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    made = timeline(replication=a.replication, store=a.store, destroyed=a.destroyed, blows=a.blows, tokens=a.tokens,
                    prompt=a.prompt, seed=a.seed)
    if made is None:
        raise SystemExit("the request could not go on: too few nodes left to fill the empty shards")
    playback.write(*made, sys.stdout)


if __name__ == "__main__":
    main()
