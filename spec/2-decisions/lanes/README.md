# spec/2-decisions/lanes/

`Lanes.tla` checks what requests at once share. The nodes have `C` lanes, one request in each at a time; `../integrated/Integrated.tla` is one lane's request. Here a request is only its KV caches' steps, each shard's apart from the others' (no values, no attempts: `Integrated` has them). What the lanes share is all there is: the shards the nodes are on, the coordinator's role, and what every node is told of each lane.

## The model

There is no time and no messages:

- `told[n][k]` is lane `k` as node `n` is told it: an epoch, a request (`0`: none) and whether the request is done. Of two, the greater (epoch, request) is taken whole; of the same one, done if either says so (`Join`). A node hears another one lane at a time (`Hear`).
- `cache[n][k]` is the step of lane `k`'s KV cache that node `n` holds (`-1`: the empty one; `NONE`: none). A node drops it when the lane's request changes or is done, and all of them when it leaves its shard.
- `wish[n]` is the shard the coordinator would have `n` on (`shard[n]`: none).
- A stop is known at once (`Integrated` has the stale evidence).

The coordinator admits a request into a lane that is free as it is told it, under an epoch above every one it holds, and only once it is settled: no node that is up holds a lane later than it does (`Settled`). So it never writes an epoch below one a node holds, and a lane's request changes only by a new admission.

What one request's guards become with several:

- `LeaveOK(n)` is the conjunction over the lanes: of every lane `n` holds a KV cache of, a node of its shard in the lane's request ranks before it (a farther KV cache, then a lower id).
- `Spare(n)` likewise: in every lane `n` holds a KV cache of, a node of its shard with a lower id keeps up with it, a step behind at most; and its shard keeps a node with a lower id.
- A node the coordinator would have elsewhere starts no step (`Step` needs `~Leaving(n)`). The nodes of its shard keep stepping and catch up with it, so every lane's guard comes to hold at once.

| action | what it does |
|---|---|
| `Hear(n, m, k)` | `m` joins lane `k` as `n` is told it; its KV cache of the lane goes with a request changed or done |
| `Admit(c, k, r)` | the coordinator, settled, admits request `r` into lane `k`, free as it is told it, under an epoch above all it holds |
| `TakeStart(n, k)` | a node of a live lane with no KV cache of it takes the empty one |
| `Step(n, k)` | a node makes the next step of a lane; not while the coordinator would have it elsewhere |
| `CatchUp(n, m, k)` | a node takes the KV cache of a node of its shard farther on in the lane's request |
| `Collect(r)` | `r`'s requester has every token: every shard's last step made in a lane of `r` |
| `SayDone(n, k)` | the requester tells a node that holds its request in a lane that it is done |
| `Assign(c, n, p)` | the coordinator would have `n`, which can be spared, on `p`, which no node serves |
| `WishGone(n)` | ... and no longer, once another node serves `p`, or `n` cannot be spared or holds the role |
| `Move(n)` | `n` goes where the coordinator would have it, as every lane lets it (`LeaveOK`) |
| `TakeOver(n)`, `EarlyTakeOver(n)` | no coordinator is up (or, at most `MJ` times, one is): a node that can be spared takes the role over, keeping its KV caches |
| `LeaveKept(c)` | a coordinator drops the KV caches it kept, as every lane lets it |
| `StepDown(c)` | a coordinator steps down for one with a greater id |
| `Stop(n)` | at most `F` times |

`FairSpec` makes every action but `Stop` and `EarlyTakeOver` weakly fair.

## Properties

| property | kind | what it says |
|---|---|---|
| `NoMove` | invariant | leaving a shard (`Move`, `LeaveKept`) never moves a lane's farthest KV cache of it |
| `CachedLive` | invariant | a node holds a KV cache of a lane only while it is told the lane is live: it computes a request only as it is told of it |
| `Live` | liveness | if enough nodes stay up from some time on (one a shard, and one for the coordinator), every request is done |
| `NothingLeft` | liveness | ... and then no node that is up holds a KV cache |

## Worlds

All with 2 lanes, 4 nodes, 2 shards, requests of one step (a KV cache goes from the empty one to step 0), and two requests; the nodes start on any shards, every lane free, no coordinator.

| world | what it adds | checks |
|---|---|---|
| `c2n4s2` | no fault | `NoMove`, `CachedLive` |
| `c2n4s2-live` | no fault | `Live`, `NothingLeft` |
| `c2n4s2-mj` | one take-over while a coordinator is up: two coordinators may admit at once | `NoMove`, `CachedLive` |
| `c2n4s2-mj-live` | the same | `Live`, `NothingLeft` |
| `c2n4s2-stop` | one stop: a shard may be left without a node, and the coordinator may go | `NoMove`, `CachedLive` |
| `c2n4s2-stop-live` | the same | `Live`, `NothingLeft` |
| `c2n4s2-three-live` | three requests for the two lanes: one waits for a lane | `Live`, `NothingLeft` |

## Broken variants

In `broken/LanesBroken.tla` (which extends `Lanes`), swapped in by a configuration in `broken/` named for it:

| configuration | on | swapped in | result |
|---|---|---|---|
| `leave-ok-first-lane` | `c2n4s2` | `LeaveOK <- LeaveOKFirstLane`: a node leaves its shard as the first lane lets it | `NoMove` violated: a node with the farthest KV cache of lane 1 and none of lane 0 leaves |
| `join-overwrites` | `c2n4s2-live` | `Join <- JoinOverwrites`: what a node hears of a lane replaces what it was told | `Live` and `NothingLeft` violated: a node not told yet overwrites the coordinator's admissions with the free lane, and the coordinator, settled again, admits again, for ever |

## Results

TLC, breadth first; `c2n4s2` on 2 workers, the others on 4. No violation in a world checked whole; each broken variant is caught.

| configuration | distinct states | depth | TLC time |
|---|---:|---:|---:|
| `c2n4s2` | 3137520 | 32 | 4 min 39 s |
| `c2n4s2-mj` | 18498116 | 35 | 14 min 33 s |
| `c2n4s2-stop` | 13887116 | 34 | 8 min 3 s |
| `leave-ok-first-lane` (broken) | 8656 | | 1 s |
| `join-overwrites` (broken) | 8097 | | 4 s |

The liveness worlds (`-live`) have not been checked whole yet.

## Running

```
docker exec -w $PWD oldnet spec/run.sh 2-decisions/lanes/worlds/c2n4s2
docker exec -w $PWD oldnet spec/run.sh 2-decisions/lanes/broken/leave-ok-first-lane
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`.
