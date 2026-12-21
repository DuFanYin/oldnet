# Models

Every number this project predicts comes from one of the models on this page. Each section says what the model
predicts, its formula with each variable's meaning and unit, where the variables come from (a device's facts, the
layout, a fit to measurements), the one place in the code that computes it, and how it was checked (or that it was
not yet). A number in a report traces to a formula here; two formulas for one quantity meet here.

Symbols used throughout:

| symbol | meaning | the study's value |
|---|---|---|
| G, P | stages, shards a stage (a tensor-parallel group) | 20, 16 |
| S = G P | shards | 320 |
| k | copies of the model | 1 – 5 |
| N = S k + 1 | nodes (the one more takes a coordinator's role) | 321 – 1601 |
| C | shards a node's storage holds | 5 |
| T | the poll period (`poll_ms`) | 1 s |
| F | the time to judge a node failed (`failure_timeout_ms`) | 4 s |
| d, j | one-way delay, jitter (mean) | 20 ms, 2 ms |
| U, D | a node's link up and down | 20 Mbit/s, 100 Mbit/s |
| R | a node's storage, read or write | 20 MB/s, 0.5 ms an operation |

## 1. Survival: the odds that a request completes when nodes are killed

**Predicts** the probability that every request still completes, bit for bit, when K of N nodes, drawn at random, are
killed at once; and, for given odds, the most nodes that may be killed.

**The condition.** The requests can be completed if and only if at least S + 1 nodes are left and every shard is stored
by a node left: any node left can take any shard, loading it from its storage or pulling it from a node that stores
it, and one node more holds the coordinator. The protocol reaches this bound: it completes whenever the condition
holds (the claim the simulator's oracle checks run by run: `simulator/oracle/`).

**The layout of storage** (`block_layout`): node n's home shard is n mod S; the S homes are cut into blocks of at most C
consecutive homes, as even as can be, and each node stores the shards of its home's block. A block b is then stored by
the n_b nodes whose homes are in it.

**The formula.** Every shard is stored by a node left if and only if every block keeps a node. By inclusion and
exclusion over the sets J of blocks all of whose nodes are killed (n_J of them),

  P(every block keeps a node) = Σ_J (−1)^|J| · C(N − n_J, K − n_J) / C(N, K),

and the requests complete with that probability when N − K ≥ S + 1, with none when fewer are left.

**In the code**: `experiments/predict/survival_odds.cpp` (`survival-odds --odds`, `--most`).

**Checked**: `survival-odds --check` compares the exact odds with every kill set of small layouts and with draws on
large ones; `--broken` (odds that take each block as C homes) must fail it. Results, as the owner's framing gives them:
1601 nodes with three quarters killed complete 95.6% of the time; for 99%, at most 70.6% of 1601 nodes or 42.0% of 641
may be killed.

## 2. A token's time, and the layout

**Predicts** how long a decode step takes, and which division of the layers into stages is fastest for a prompt.

**The rule.** A decode step goes through the stages one after another; a prompt's chunks go through them as a
pipeline, at the pace of the slowest stage. A stage's time for a chunk is what its memory takes to read what the chunk
reads a token, at the device's bandwidth, and what its all-reduces take by the network's cost rule:

  t_stage = bytes read / memory bandwidth + Σ over its all-reduces of t_allreduce,
  t_token ≈ Σ over the stages of t_stage + the hand-ons between stages + the head,

where an all-reduce's time is its sender's link up for the copies of its partial sum (the network has no multicast:
P − 1 copies, or P slices and their sums), then a trip, then the adding. The derivation and the choices it rests on
(slicing, the hand-on, the head through partners) are in [compute.md](compute.md#stages).

**In the code**: `divide_layers` (`model/costs/layer_costs.h`), `CostItem::allreduce_ms` and the network's cost rule
(`device/network.h`), `allreduce_ms` and `read_ms` (`model/costs/splits.cpp`).

**Checked**: the layout is chosen by it (20 × 16 at 200 MiB: two layers a stage); its estimate at 20 × 16 is about
6.1 s a token. Not yet measured against the devices' time: the unified measurement does.

## 3. Memory: what a node holds at the most

**Predicts** a node's memory, item by item, at its most: its shard's weights, a request's values kept and in flight,
the KV cache, the graphs, the network's buffers, the checkpoints in memory.

**The formulas.** A request's values on a node of a stage, per layer and besides, kept (retention) and in flight
(`RequestValues`):

  values = layers × (kept_layer + flight_layer) + (the PLE layer's) + kept + flight,

each from the layout, the link (how many chunks are in flight: `chunks_in_flight_for`) and the bytes a token of each
kind of value is (`ValueBytes`). The checkpoints in memory: what waits to be written and the copies coming, within the
storage's cap, one being written and one KV cache made or taken whole, and those it gives (`checkpoints_held_most`).

**In the code**: `request_values_most`, `checkpoints_held_most` (`protocol/memory.cpp`), summed by the node's budget
(`runtime/node/budget.h`) and the model's costs (`model/costs/layer_costs.h`: `node_peak`).

**Checked**: the simulator checks every node against the budget every second (`held_mb`, a problem past it); the
budgets of four layouts against measured peaks: [compute.md](compute.md#how-the-budget-was-checked).

## 4. The link

**Predicts** how long bytes take on a node's link, how much a node lets be in flight, and how long a pull of something
large takes.

**The formulas.** A datagram's bytes on the wire, w(b) (its data, the header, and the IP and UDP headers):

  t_up(b) = 8 w(b) / U,   t_down(b) = 8 w(b) / D.

- Pieces: a value larger than a datagram goes in pieces of `piece_max` bytes, its parity after them.
- A burst: what the link up sends in a millisecond, in pieces: max(1, U / (8 × piece_max)) (`burst_pieces`).
- The kernel's send buffer: the link up's bytes in two segments, in datagrams, and two more (`send_buffer_datagrams`).
- Holders pulled at once: ⌈D / U⌉, 5 on the study's links (`bulk_holders`).
- The window down: what the link down takes in the shortest trip seen of a giver, and a millisecond more, at least a
  burst (`Downlink::window`).
- A shard's range: what one holder's link up sends in a round trip at its longest, 2 (d + 2j), in whole pieces and at
  least 64 KiB (`shard_range_bytes`); two ranges of a holder at once.
- A pull of B bytes from h holders, on idle links:

  t_pull(B, h) = 2 d + 8 × pieces(B) × w(piece_max) / min(D, h U)   (`pulled_ns`).

**In the code**: `protocol/link.h`, `protocol/link.cpp` (`Link`, `Uplink`, `Downlink`).

**Checked**: a shard pulled of one holder in the 961-node run: 160 – 168 s for 0.10 GiB, against t_pull's 43 s for one
holder alone (the holder gave several shards at once: B j / (h U) with j about 4, section 5). Not met: a shard pulled of
two holders in the simulation took 59% of the holders' links up (30 MB in 10.2 s against 6.2 s), why not yet known.

## 5. Recovery: the pause after a fault, phase by phase

**Predicts** how long a request pauses when its nodes are killed: from the fault to the first token after it.

The pause is the sum of five phases; φ is the time from the fault to the coordinator's next poll, in (0, T].

1. **Finding the shard has no node.** The coordinator polls each shard's representative every period; a shard whose
   representative of the last period owes an answer is polled whole, and a node asked and silent for F has failed:

     t_find = φ + T + F, decided at the coordinator's next period: up to 3 T + F (7 s).

   A node finds a partner failed only by asking it: F after its first question unanswered (a node newly assigned asks
   the nodes it needs as it begins).
2. **Assigning a node.** The coordinator's decision, and the assignment's trip: ≤ T + 2 d. When the spares are gone, who
   can go is on a shard whose representative alone is polled; suspect, it is asked first: a period more.
3. **The weights.** From the node's storage: B / R (95 MB: 4.8 s); pulled of h holders, each giving j nodes at once:

     t_weights = B j / (h U) on the holders' links, t_pull(B, h) at best (section 4).

4. **Catching up.** A KV cache from a node of the shard farther on: a trip and its bytes on the giver's link up.
5. **Computing again.** From the common checkpoint: the steps since it, at the pace of the slowest stage (pushed: a
   compute and a hop a step; pulled: a wait and a trip more a value).

**In the code**: the protocol's rules (`Coordinator::representatives`, `poll`; `Contacts`; `Assignment`;
`ShardPulling`); the suite's predictions (`simulator/scenarios/suite.cpp`: `lost_lo`, `lost_hi`) compose them.

**Checked**: the suite's scenarios against these sums, each run (a scenario not as predicted is a failure): a shard
lost, the assignment 6.05 s after the fault (scenario c: t_find and the decision). A request computed again from step −1 at 961 nodes took 5 –
10 s a step where 1 s was expected (a stage left with one node of a rank, its inputs pulled): open.

## 6. Not yet derived

- **The time to judge a node failed** (F): from the network's delay, jitter and loss and the device's pauses, so that a
  node alive is judged failed with a probability set beforehand.
- **The checkpoint interval**: from the cost of a checkpoint (its bytes on the links, the storage's writes) and the
  steps a recovery computes again.
- **A request's ideal time**: the time it would take on idle links and cores with the protocol's work at its least,
  composed of sections 2, 4 and 5, against which a run's time is judged.
