# The scenarios

```bash
docker exec oldnet ./build/simulate --suite
```

Forty-one scenarios (`simulator/scenarios/suite.cpp`), on 3 stages of 3 shards with two nodes each and 4 nodes more (22 nodes, each storing its block of three shards), one on the target layout's 320 shards. A request is 20 tokens of prompt and 40 generated; the faults fall at 10 s, some ten tokens in; the settings are the defaults (a checkpoint at the prompt's last step and every 16 steps after; a step's values kept for 16 steps past the low watermark). Each states its prediction before it runs: the recomputations of each request, the moves (nodes wished onto another shard that went), the coordinator's roles taken (each request's first included), and whether a stage's rows of the tables came from another node; and that it finishes with no problem. The pauses are measured, not predicted. `suite.cpp` says, at its head, what follows from the layout and the settings: which node takes each request's role, which can be spared, how a lost shard is found and filled.

Thirty-nine test the protocol:

- **No fault**, and **a node killed** whose shard has another: nothing recomputed, nothing moved (shard 0 no different).
- **A node restarted** catches up from its shard's other node (a snapshot of its KV cache) before that one is killed: nothing recomputed.
- **A shard lost**, both its nodes killed: a node that can leave its shard (one whose shard has another node as far on), preferably one that stores the lost shard, is wished onto it, takes the attempt's start and computes from the values kept: one move, no recomputation. With two steps' values kept instead, the shard is stalled and recomputed once, from the start (its checkpoints went with its nodes). A node stopped in a step while its shard's other is killed: recomputed once, from the checkpoint the stopped node stored. The same lost at the start of a long prompt, a node of shard 0 killed before it, the three nodes of shard 0, ten nodes left with a shard lost (the weights pulled of the nodes that store it), and shard 0 lost with every node of stage 0 that could leave its shard, so that the node moved holds no tables and each step's rows come from the nodes that do.
- **Cuts**: the network in halves for 3 s (nothing changes) and for 13 s (the half without a coordinator takes one of its own, which steps down as the cut heals); the coordinator's side lacking a shard for 26 s (one move; the other side's coordinator steps down); a shard's nodes severed from the stage before; the coordinator unable to reach a shard's two nodes (one move, no take-over).
- **The coordinator's role**: its node killed (the first node of the order that can be spared takes the role over), after a shard is lost too; its node stopped for 10 s, so that two coordinators live until the one later in the order steps down, and the same with a shard lost.
- **Several requests, one after another**: two with no fault, two with a shard lost in the first, three with two shards lost at once; a node cut off from the first until the third is under way; a requester cut off, whose lane goes to the next request and which has its own admitted again.
- **Requests at once**, in two lanes: two with no fault, and three, the third waiting for a lane; two with a node killed, a shard lost (one move, for both), a shard lost with two steps' values kept (one recomputation of each), the coordinator's node killed; and a request that comes while there are two coordinators.
- **A long prompt** (320 tokens, 40 chunks): no fault, a node killed in it, a shard lost in it (every value of the prompt is kept: no recomputation).
- **One way**: a shard's only node's datagrams lost, though it hears everything: it is taken as absent and another node moves onto its shard.
- **The target layout**, 320 shards at 5% loss, a hundred shards down to one node and a shard lost: one move, no recomputation.

Two break something on purpose, and each must be reported: a node's KV caches changed (a line `WRONG`), and a timeout no node reaches, so that a lost shard is never found ("no progress"). A coordinator that recomputes too soon is the protocol's own code broken, which has no switch: `tests/check.sh` builds the simulator with `tests/mutations/broken_coordinators.patch` (a shard taken as stalled as soon as one node of it cannot progress), runs the suite's cluster with one step's values kept and a node restarted, and the oracle must report a recomputation that is not the first since the last fault.

`ctest` runs the scenarios as `simulation-suite`, beside `protocol-tests`, `model-tests`, `runtime-tests`, `simulator-tests` ([checks.md](checks.md#when-a-run-ends)) and the odds a layout survives (`survival-odds-check`, `survival-odds-broken`, below).

## Runs with faults drawn from the seed

```bash
docker exec oldnet ./build/simulate --random 100 --first 1 --hard --oneway --each
docker exec oldnet ./build/simulate --random 50 --first 1000 --long --oneway --set checkpoint_every=8 --each
docker exec oldnet ./build/simulate --random 50 --first 3000 --deleg --oneway --each
docker exec oldnet ./build/simulate --random 50 --first 4000 --csever --oneway --each
docker exec oldnet ./build/simulate --random 50 --first 2000 --prefill --requests 3 --oneway --each
docker exec oldnet ./build/simulate --random 50 --first 1 --hard --oneway --allreduces 6 --each
docker exec oldnet ./build/simulate --random 50 --first 5000 --chunks --oneway --allreduces 6 --each
```

`--random N` runs N seeds from `--first` (`simulator/scenarios/random.cpp`), on the suite's 3 stages of 3 shards unless told otherwise. Each seed draws one to three faults (from 3 s, up to 8 s apart): nodes killed, as many as leave every shard a node and a node that stores it, and a node more for the coordinator's role; the network cut in two; a few nodes severed from a few others. In two runs of five, nodes stopped as well, and in one of five nodes killed at random (`killrand`), the kills drawn with them coming back. Each seed also draws the run's conditions: duplicated datagrams and late ones (three runs in ten each), stale answers from the compute side to steps dropped (half), answers up to 5 ms late, a node's memory of 200 MiB (half), packets lost in runs (three in ten, of the runs that lose any), a slow storage of 0.2 to 5 MB/s (three in ten), and partial sums with a part that is the node's own (half). An option given holds for every seed.

The prediction, written before any run: every request is done with the reference's tokens; after the last fault no request is recomputed more than once; no node leaves its shard ahead of what it leaves behind; nothing of a request is kept once it is done (the oracle's checks: [checks.md](checks.md)). The last lines give the seeds with a problem, the recomputations and take-overs, the longest pauses and first tokens, the datagrams a run, and how many runs had each fault and condition.

| option | the runs |
|---|---|
| `--hard` | 5% loss, a jitter of 10 ms, two slow nodes, and half the killed nodes come back |
| `--long` | 160 tokens and 3–9 faults a run, up to 15 s apart |
| `--csever` | cuts between a requester and nodes too |
| `--deleg` | the first node of request 1's order cut off, for a while or for good: another takes the coordinator's role over |
| `--prefill` | a 256-token prompt, faults from 0.5 s |
| `--chunks` | a 256-token prompt in chunks of 64, faults from 0.5 s; half the seeds lose 0.5–3% of packets |
| `--oneway` | half the cuts between two sets go one way only |
| `--wipes` | the nodes that come back have their storage wiped |
| `--each` | a line for every seed with a recomputation or a pause of 10 s or more |

## The odds a layout survives

How likely a layout is to survive losing some of its nodes for good at once, with no protocol run, is the program `survival-odds` (`experiments/predict/survival_odds.cpp`); `ctest` checks it against counts by hand (`--check`) and that it finds a layout broken on purpose (`--broken`). That says what it takes to survive, not whether the protocol does; for that, run the protocol with `kill` or `killrand` faults.
