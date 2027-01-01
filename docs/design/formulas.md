# The mathematical model

The mathematical model (`formulas/`) works out what the system should do from what it is given: the device, the network, the language model on its layout, and the protocol's rules and settings. It runs no protocol. It has two uses. A measured time alone says nothing about whether it is good; beside a derived one it does, because if the two agree the parts of that time are understood, and if they differ either the derivation leaves something out or the program does something it should not. And the failure timeout, the snapshot interval and the number of shards a node stores are compromises, for which the model says what each choice costs on either side.

This page gives the formulas, in the vocabulary of [`rules.md`](rules.md). It gives none of the values they come to, which change with the program and its settings; each module prints its own. Every formula ends with what it has been checked against: the simulator, real processes, or nothing yet. "Awaits re-measurement" means that the comparison was made on an earlier program and has not been repeated.

## 1. Layout and inputs

A module answers one question and prints one number a line: a key, the value, and what it is.

```bash
uv run -m formulas.survival      # in the container, from the repository's root, once the C++ is built
```

| the question | module |
|---|---|
| What are the device, the network and the layout that the numbers are for? | `example` |
| Can a request still be completed after a random loss? | `survival`, and the program `survival-odds` |
| How long does a token take, and the first token of a prompt? | `token_time` |
| How fast could a token be if the protocol cost nothing? | `ideal_time` |
| What does a node hold in its memory, and how many nodes may there be? | `memory` |
| What does a step write in the log, and how large is a snapshot? | `log`, `snapshot` |
| How long is a value on its way, how long does a pull of weights take, how fast does gossip spread? | `link` |
| How much do the nodes send? | `traffic` |
| When is a node taken as failed, and how often wrongly? | `absence` |
| How long is a recovery, part by part? | `recovery`, `replay`, `shard_lost`, `resumed` |
| How does a request fare while nodes keep leaving and coming back? | `churn`, `churn_drawn` |
| What do snapshots cost, and what do they save? | `snapshot_cost` |
| What follows from the number of shards that a node stores? | `stored_shards` |
| What are the ranges of the numbers that a person chooses? | `chosen` |
| What would other ways give, or another model on other devices? | `rotation`, `token_only`, `other_spec` |

| what the model takes as given | where it is kept |
|---|---|
| the device: one core counted as 0.25 GHz of the host's, memory read at 0.5 GB/s, 200 MiB of memory for a node, a storage of 32 GB at 20 MB/s with 0.5 ms for each access | `device/spec.h` |
| the network: 20 Mbit/s up and 100 down, 20 ms one way with 2 ms of jitter on average, one datagram in a thousand lost | `device/network.h` |
| the model on the layout of 20 stages of 16 shards: how long each stage computes a step, the bytes of its values, the size of a shard's weights, and the protocol's instructions for each kind of input | `simulator/profiles/` |
| the protocol's settings | `protocol/base/settings.h`, as the program `plan` prints them |

The modules hold no copy of these facts. They read them from the programs that the planning and the simulator are built from, so all three start from the same rates and sizes, and the numbers quoted from the model are pinned by a test (`formulas/cited.tsv`). The model assumes what the system assumes: one kind of device, a fixed set of nodes, and nodes destroyed at random.

| symbol | meaning |
|---|---|
| `G`, `P`, `S = G P` | stages, shards in a stage, shards |
| `k`, `N = S k` | nodes whose home is one shard, nodes |
| `c` | shards whose weights a node stores |
| `F`, `T`, `C` | the failure timeout, the refresh interval, the gossip interval |
| `E` | the snapshot interval in steps |
| `trip` | the longest one-way delay of a datagram |
| `a` | the retry interval: the latest an answer can arrive, two trips and one call of the protocol |
| `p`, `q` | the share of datagrams lost; `q = 1 − (1 − p)²`, an ask or its answer lost |
| `ℓ(b)` | the time `b` bytes take on one uplink, with the headers of their pieces |
| `told(N)` | the time a new statement needs to reach all of `N` nodes by gossip |
| `D(m, j)` | the least time in which `j` nodes pull a shard's weights from `m` nodes that store it |
| `R` | the time to read a shard's weights from storage |
| `t`, `t_replay` | the time of a token, and of one replayed step |

## 2. Survival

`X` of the `N` nodes, drawn at random, are destroyed at once, and `f = X / N`. The homes are cut into blocks of at most `c` neighbouring shards, and a node stores the weights of its whole block, so the `k c` nodes of a block all store the same.

The request can still be completed exactly when at least `S` nodes are left and every block keeps a node. Any remaining node can serve any shard, values are in logs or can be computed again, and no node is special, so nothing else is needed.

For groups of sizes `n_i`, the probability that every group keeps at least `j` nodes is

```
Q_j(X) = [z^X] Π_i ( Σ_{a=0}^{n_i − j} C(n_i, a) z^a )  /  C(N, X)
```

where `[z^X]` takes the coefficient of `z^X` and `C` is the binomial coefficient. There are `C(n_i, a)` ways to destroy `a` nodes of group `i`, the ways multiply over the groups, and every kill set is equally likely. The count is exact.

```
odds of completion      = Q_1(X) over the blocks,  and 0 when N − X < S
mean vacant shards      = S C(N − k, X − k) / C(N, X) ≈ S f^k
most that may be lost   = min( N − S ,  max { X : Q_1(X) ≥ the odds wanted } )
```

With enough shards stored on each node the first limit is the one that binds: every spare may be lost, `(k − 1) / k` of all nodes, and storing still more does not raise it. Other designs on the same nodes are counted with the same formula: a majority within each shard is `Q_j` over the shards with `j` a majority of `k`, and forbidding nodes to change shard is `Q_1` over the shards.

The formula holds for one random loss. Losses by choice or in batches are outside it, and no placement survives the loss of exactly one whole block, so node numbers must be unrelated to what fails together. `survival` counts in exact integers; `survival-odds` computes the same odds in floating point, draws kill sets for runs, and checks itself against every kill set of small layouts.

Checked against: exhaustive enumeration; the simulator; real processes, once, with exactly `S` nodes left. The comparison with other designs is not yet checked.

## 3. The link

The module `link` gives the quantities that the later sections build on.

### Gossip

Every gossip interval a node picks one other node and the two exchange what they know.

```
told(N) = (log_3 N + ln ln N) (C + trip)
```

The nodes that know a statement about triple each round, since a node that knows it tells the node it picks and the node that picks it; the last few take about `ln ln N` more rounds. After a share `f` of the nodes has failed, a pick that meets a failed node is repeated after a retry interval, `n = ⌊C / a⌋ + 1` picks fit into an interval, and the interval between exchanges becomes `C / (1 − f^n)`.

Checked against: the simulator, also after a large loss.

### Pulling weights

```
D(m, j) = (one shard on one uplink) × j / min(m, 5 j)
```

A node asks at most as many providers at once as its downlink carries uplinks, five here, and a provider's uplink is divided among those asking it, so `j` nodes together use at most `min(m, 5 j)` uplinks. This is a lower bound. It assumes that the nodes fall on different providers, and in fact each asks those it has already heard of, so some providers serve several and the last node finishes later. `link.pulled_s` gives each node's time once it is known who chose whom.

Checked against: the simulator. One node pulling agrees, the formula a few percent short. For several nodes the bound holds and the last to finish is clearly later.

### The rest

A request reaches every node through the `M` nodes that first wrote it and then by gossip between rings of nodes, which the module solves as a quadratic in time (simulator). A group of `g` pieces carries one parity piece, with `g = sqrt(2 t_piece / (p² t_repair))`, which balances the uplink the parity takes against the chance `(g p)² / 2` that two pieces of a group are lost and must be asked for again (not yet checked). `traffic` counts the bytes each node sends: with nothing failing it agrees with the simulator, and for a recovery it gives clearly less than was sent.

## 4. The time of a token

The module `token_time` walks one step through the stages. How values are obtained, and what each optimization replaces, is in [`../protocol/values.md`](../protocol/values.md) and [`../protocol/optimizations.md`](../protocol/optimizations.md).

### A step with nothing failing

Let `n = P − 1` be the other shards of a stage. In each stage a step takes

```
all-reduce, default    = one call + 2 × ( ℓ(n slices) + latest of n one-way delays )
all-reduce, all off    = W + queueing + ℓ(whole value) + latest one-way delay,   W = a P / (P + 1)
handoff, default       = ℓ(stage output) + the two rounds of the handoff's all-reduce
handoff, all off       = a + queueing + ℓ(stage output) + one-way delay
head                   = three hops + ℓ(the head's inputs to the other G − 1 stages)
computing              = each stretch of computing ÷ (1 − ρ)
```

and a token is the sum over the stages. With slicing an all-reduce is two rounds, and in each a node sends a slice to each of the `n` others over its one uplink and then waits for the last of `n` to arrive. With every optimization off a finished value waits until it is asked for. Each node asks once every `a`, at moments unrelated to when the value was made, so each waits a time uniform between 0 and `a`, and the stage waits for the latest of `P`, whose mean is `a P / (P + 1)`. `ρ` is the share of the core that the protocol's work on its inputs takes, which pushes computing back.

Read by what the time is spent on, a token with the defaults is mostly time in flight, and a token with everything off is mostly waiting to find out that a value exists. The formula assumes that a stage waits for its slowest shard, that shards compute equally fast, and that giving to `n` nodes is `n` copies. The length of the request so far does not change the time of a token.

Checked against: the simulator, for the defaults; the formula is slightly short. With kept asks off or everything off it did not match: the formula is about a tenth short, all of it in the stages' own all-reduces. Real processes add a few percent that no formula accounts for.

### With datagrams lost

A lost ask costs nothing, because a value is asked for a step ahead and the repeat is in time. A slice is sent twice, and one lost once waits for its second copy, a round later; lost twice, it waits for a repeated ask. A stage output is a run of pieces and one parity piece and cannot be rebuilt when two or more are lost, a binomial count. In a prompt step, a node whose first ask to the previous stage is lost turns to another node there and is late by a whole output on an uplink, which happens in a share `1 − (1 − p)^(2 P)` of the stages.

If losses come in runs of mean length `B` at the same total loss, a slice's second copy, queued `n` slices later, is lost with it with chance `(1 − 1/B)^n`. If the delays of pairs differ, uniform within `Δ` of the mean, the latest of `n` arrivals is later by `Δ (n − 1) / (n + 1)`.

Checked against: the simulator, for a decoded token at the network's loss. For the first token under loss the formula did not match and is short. Runs of losses and unequal delays are not yet checked.

### After a loss has settled

Once shards no longer have equal numbers of nodes, a shard with one node left gives the same value to several nodes of another. The time of a token is nevertheless the same as before. A node gives first to those matched to it by position, and the nodes of first rank ask only nodes of first rank, of which every shard has exactly one. The token travels along that ring, on which every node gives as much and as early as if nothing had failed. Two small bounded terms remain: a piece for another node just handed to the link when the counterpart's value arrives, and the core taken by the extra askers.

Checked against: the simulator; the measured excess lies within the two bounds.

### A prompt step and the first token

A prompt is cut into chunks, a chunk is one step, and the stages work as a pipeline. A step of `n` tokens has the formula of a step of one with `n` times the bytes of every value except the head's input.

```
start(stage, chunk) = max( previous stage handed it over ,  own previous chunk done )
slowest stage's own step  ≤  time added by a further chunk  ≤  slowest stage's own step with its handoff
request coming in = five one-way delays + one write
first token       = request coming in + the last chunk leaving the last stage
```

The two bounds exist because the formula does not derive whether a stage takes the next chunk as soon as its own step is done or only once its output has reached the next stage; the output and the next chunk's slices share one uplink. A request comes in by the requester fetching the latest number, claiming the next, and being asked for the request. After a loss the requester, which has no roster, tries nodes in order and waits for each failed one to become unresponsive; with a share `f` failed it meets `f / (1 − f)` of them on average before a running one.

Checked against: the simulator. The coming in agrees, and a further chunk lies between the bounds. The first token with several nodes in every shard, and that of a request arriving after a loss, did not match: both are longer than the formula. First tokens of several prompt lengths await re-measurement.

### How fast a token could be

`ideal_time` walks a token node by node and keeps only what no protocol could save: the model's computing, delay and jitter, bytes on the links, the headers of IP and UDP, and the kernel's work on a datagram. It gives two numbers, one for the present way of moving values and a lower one, the ceiling, that adds three things the protocol does not do. The ceiling is the best way found and no proved lower bound; a better way would lower it. A request with a prompt of `m` chunks and `n` tokens takes

```
coming in + (m + G − 1) t_chunk + (n − 1) t
```

since the first chunk needs `G` chunk times to pass the stages and each later one follows one behind.

Checked against: the simulator, once, for the present way with the protocol's costs set to zero. The ceiling is not yet checked.

## 5. Taking a node as failed

The modules are `absence` and `chosen`. How a node is taken as failed is in [`../protocol/membership.md`](../protocol/membership.md).

```
silence = T + 4 a                       after this a node holds that it cannot hear anyone
F ≥ told(N) + max( told(N) / 2 , silence )
F ≤ trip + one call + R                 the time to put another node in a failed one's place
outage a running node survives = F − told(N)
```

The oldest news one running node has of another is `told(N)` old, and the lower bound is relations 1 and 6 of the rules taken together. Below it a few lost datagrams make running nodes look failed, and a node refuses to start. The upper bound is soft: a timeout longer than a replacement only lengthens every pause. The same bounds give the ranges of the other settings: the refresh interval lies between one answer and `F − told(N) − 4 a`, and the gossip interval between what takes a hundredth of an uplink and what still keeps the lower bound of `F` below `F`. `chosen` prints each range beside the choice, and the margin of each of the eight relations of the rules.

For one pair of nodes, let `u(r)` be the chance that one has no news of the other after `r` gossip rounds among `N′` running nodes:

```
u(0) = 1 − 1/N′
u(r+1) = u(r) · (1 − (1 − u(r)) (1 − p)²) · e^(−(1 − u(r)) (1 − p)³)
odds of taking a running node as failed = u(⌊F / round⌋)
```

The middle factor is the node's own pick failing to bring news and the last is nobody who has news picking it. It is an upper bound, because kept asks carry news as well. A node found unresponsive while running has lost an ask and its answer three times in a row, `q³`.

Checked against: the simulator, for the range, on an earlier program; awaits re-measurement. The odds are not yet checked.

## 6. Memory and storage

The bound on a node's memory (`memory`) is the sum of the most each component can hold: the weights of one shard, the KV cache, the compute graphs, the request's values, what is held for serving others and on its way to storage, the socket buffers, and the tables that grow with the number of nodes. Every item is an upper bound, and nothing in the protocol is sized by the memory that remains, so a node whose bound does not fit does not start. The largest number of nodes is the largest for which the heaviest node fits. Checked against: real processes, for a node's total, which stayed within the bound.

A step writes into the log (`log`) the values a shard took and the ones it made: the previous stage's output, the sums of its all-reduces, its own output and its partial sum of the handoff. A snapshot (`snapshot`) is a shard's KV cache: a part every position has, and a part for each position that only attention layers add to. Checked against: stored files of real processes, byte for byte.

### Shards stored on a node

With `c` shards stored, a block that keeps `m` nodes must fill `c` shards (`stored_shards`).

| quantity | formula |
|---|---|
| shards to pull in a block | `max(0, c − m)`: its own nodes fill `min(m, c)` |
| chance that nothing is pulled anywhere | `Q_c / Q_1`, exact |
| time to pull | the slowest block's `D(m, c − m)` |
| fewest nodes to destroy by choice | `k c`, the smallest block |
| a wiped storage filled again | `c × D(m, 1) + R` |
| to hand out before the start | every node's weights, linear in `c`, and the tables where the layout assigns them |

More shards stored buy fewer pulls after a large loss and a larger set to destroy by choice. They cost storage, a larger hand-out, and a longer refill of a wiped storage. The odds against a random loss stop improving at a small `c`, where the count of remaining nodes becomes the binding limit.

Checked against: the plan, byte for byte, for memory and storage; the simulator, for which shards are pulled and by whom. The time to pull is the lower bound of section 3.

## 7. Recovery

The modules are `shard_lost`, `replay`, `recovery` and `resumed`. What the nodes do in a recovery is in [`../protocol/recovery.md`](../protocol/recovery.md).

### A node lost whose shard keeps others

Only the step waiting for the lost node's value waits longer. Let `s` be the time for a node to become unresponsive plus a round trip to another node of its shard.

```
extra wait ≤ T + s ;   mean T / 2 + s for one waiter,  T n / (n + 1) + s for a stage of n waiters
```

The ask was kept at the lost node and the asker repeats it only once a refresh interval, on its own clock; the repeat gets no answer, and the asker turns elsewhere once the node is unresponsive. Stages the step has not reached have turned to another node long before it arrives.

Checked against: the simulator, for the bound. The means are not yet checked.

### Replay

A node that takes a shard over replays the steps made so far from its log.

```
t_replay = the stage's computing for one step alone, with one call for each value read, ÷ (1 − ρ)
catching up, request halted:  R + n t_replay
catching up, request going:   τ = (R + n t_replay) / (1 − t_replay / t)
```

A replay asks nobody and waits for nobody. While the request goes on it makes `τ / t` more steps, which must be replayed too, and solving `τ = R + (n + τ / t) t_replay` gives the last line. A node with an empty log fills it from the others of its stage, at most five steps at once; this is much faster than replay, so it catches up nearly as soon as a node with a full log. The formula assumes that some node of the stage holds the whole log. If none does, the stage is made anew, one step in `t / G`.

Checked against: the simulator, for a whole catching up; a single step awaits re-measurement at the present costs.

### A shard that loses every node

```
ready = F − age of the last news + C / 2 + [ D(m, j) if the spare does not store the shard ] + R
```

Everyone takes the nodes as failed one `F` after their last news, which was already of some age. The match of spares to vacant shards is computed once a gossip interval, and the matched spare moves by itself. What follows depends on where the step was, with `g` the shard's stage and `n` the steps made:

| at the loss | this token is late by | the next by |
|---|---|---|
| the step had passed stage `g` | ready + the head's delay − what it still had to go | `max(0, n t_replay − g t / G)` |
| the step had not reached stage `g` | ready + `n t_replay` − the time it needed to reach `g` | 0 |

A step that has passed the stage needs from the shard only its rows of the head, which take weights and no KV cache. The head's delay is a small measured constant.

Checked against: the simulator, on an earlier program; rows for long requests await re-measurement.

### Many nodes lost at once

```
pause = last token to the loss + found and filled + latest over the vacant shards of ( pull + load )
        + the halted token coming out
```

The vacant shards recover at the same time, so their parts are not added. For each part the model gives what it should take, and the planning gives what it takes at most:

| part | expected | at most |
|---|---|---|
| found and filled | `F − age + C / 2` for one shard, `F − age + C` for the last of many | `F + 2 told(N)` |
| weights pulled | the slowest block's `D(m, c − m)` | copies × the pull of one from one |
| weights loaded | `R` plus the writes of log values filled meanwhile | |

The bound on finding is the longest chain one loss can cause: all take the node as failed within `F`, the spare's move needs `told(N)` to reach everyone, and if that move left its own shard vacant the next spare's move spreads once more. What decides the pause is whether the worst block keeps as many nodes as it has shards. If it does, every spare stores the shard it fills, nothing is pulled, and the pause is the finding and the load.

After the last shard is ready the module walks the stages from the one the step was at:

```
arrival at stage g = max( arrival at g − 1 + t / G ,  latest "ready + replay" among the vacant shards of g )
next token         = max( arrival at the last stage ,  last ready + the head's delay )
```

`recovery` and `resumed` draw kill sets from a fixed seed and give the median and the time that nine draws in ten stay within. In a simulation the oracle holds every pause to the bound and the parts of a batch of runs to what was due ([`../verification/simulator.md`](../verification/simulator.md)).

For a second batch of `X₂` nodes lost `τ` after a first of `X₁`, with `D(X)` the pause after one loss of `X`, `max(D(X₁), τ + found + ready) ≤ pause ≤ τ + D(X₁ + X₂)`. The upper bound rests on an unproved statement, that shards already filled only shorten the later recovery.

Checked against: the simulator. The finding, the count of vacant shards and the time until all are ready agree where nothing is pulled. Where weights are pulled it did not match: the formula is a lower bound and the last shard is ready clearly later. After ready, the case with replay is somewhat short. Real processes: totals only. Batches are not yet checked.

## 8. Nodes that keep leaving and returning

The modules are `churn` for the closed form, `churn_drawn` for a request drawn loss by loss, and `snapshot_cost`. Each node is up for a mean time `U` and away for a mean time `B`, with its storage intact when it returns; `u = B / (U + B)` is the share away at a moment, and `M` nodes remain after any destruction. Two conditions must hold: enough nodes are present, and shards are refilled faster than they fall vacant.

```
enough nodes         = P( present ≥ S ),  binomial (M, 1 − u)
vacancies a second   Λ = (S / U) ( P(home keeps 0) + Σ_{j ≥ 1} P(home keeps j) · j (1 − u) u^(j − 1) )
pause at step n      D(n) = found and filled + R + n t_replay
pace at step n       = P(enough nodes) · e^(−Λ D(n))
```

A shard whose home keeps `j` nodes falls vacant when one is present, the others are away, and that one leaves, at rate `1 / U`. Vacancies arrive at rate `Λ` and each recovers independently in `D(n)`, so the number of recoveries under way is Poisson with mean `Λ D(n)`, and the request moves exactly when there is none. The module corrects `Λ` for the spare that leaves its own shard one node short and for worlds with few idle nodes, and the pace for the small time each departure costs a token between pauses, which is fitted to runs. A pause grows with the steps made, because a newcomer replays the whole log, so the same churn barely touches a short request and slows a long one greatly.

The independence of the nodes is the least reliable assumption, since machines in homes and offices are switched off together at night, which is one large loss a day and belongs to sections 2 and 7. The survival curve of section 2 and this world must not be quoted together.

Checked against: the simulator, on earlier programs and an earlier form of the formula; awaits re-measurement.

### What snapshots cost and save

With a snapshot every `E` steps, copied to every node that stores the shard, a spare that stores the shard installs its own copy and replays only the steps after it, half an interval on average. The pause then no longer grows with the request. Installing needs the stage's log complete up to the snapshot, so a node also keeps the logs of the other stages whose shards it stores; a spare without that log fills it from step 0 beside the load, and for it the pause still grows.

The cost is paid at each boundary, while the snapshots, the partial sums and the logs are copied:

```
cost of a boundary = copying time × Δ / (t + Δ)
```

`Δ` is how much longer a token takes while the copying goes on, which comes from the core's work on each value copied and from the stage waiting for its busiest node. Between boundaries a small share of every uplink still carries each step's partial sums. The interval is chosen by the pace over a range of worlds: a shorter one costs more at every boundary, a longer one lengthens every pause. Snapshots do not pay where nodes are plentiful and shards rarely fall vacant, or for short requests.

Checked against: the simulator. The cost of a boundary is a few percent short without kept logs and about a tenth short with them. What a snapshot saves in a pause awaits re-measurement on long requests; the pace under churn with snapshots is not yet checked.

## 9. Other ways, and another system

Three modules compute what was not built, and none is checked. `rotation` lets a node serve `m` shards in turn, reading the next one's weights in `R` after each step: with its shards far apart a token takes `max(t, Σ (t / G + R))`, since the node reads while the token is elsewhere, and far longer with its shards in one stage. `token_only` puts the log beside keeping only the tokens and redoing from the prompt after a loss, with the closed form of section 8 and a different pause. `other_spec` computes every section for a model of several hundred gigabytes on larger devices over the same link. A token is not much slower there, since most of its time is in flight and set by the number of all-reduces. A pause with pulls is an order of magnitude longer, since a shard is that much larger on the same link.

The model says nothing about correctness. It gives the time and the size of what the protocol does when it follows the rules; whether it does is the work of the specifications, the simulator and the emulator ([`../verification/overview.md`](../verification/overview.md)).
