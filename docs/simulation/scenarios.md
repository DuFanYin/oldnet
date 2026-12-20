# The scenarios

```bash
docker exec oldnet ./build/simulate --suite
```

Forty-four scenarios, on 3 stages of 3 shards with two nodes each and 4 spare nodes (one on 3 stages of one shard). Each states its prediction before it runs: whether it finishes, how many recomputations, the longest pause between two tokens, and in some how many coordinators the request had. Unless a scenario says otherwise, it runs without checkpoints and keeps one chunk of the prompt, so a lost shard is computed again from the start.

Forty test the protocol:

- a node killed; a node restarted that takes the KV cache of its shard's other node, which is then killed (without KV caches, recomputed); both nodes of a shard killed, without checkpoints and with them: recomputed from the completed checkpoint, from one in the prompt, or from the start when the completed checkpoint went with its only locations; going on from the empty KV cache while every value after it is kept; a node stuck in a step, its shard's other node killed;
- a node that took over a KV cache whose giver is then killed, while a node of the next stage still needs what the giver handed on;
- the network cut in halves; a coordinator cut off from a shard (with questions passed on through other nodes; without, hearing of the shard's nodes from their neighbours; and with that switched off, taking them to be gone);
- the coordinator's node killed, alone or after a shard is lost, and the next node in the order taking the role over; the coordinator's node stopped, so that two coordinators are alive until one steps down, alone and with a shard lost; several requests, whose coordinators may share a device; a fault in a long prompt; messages lost one way, a node's or a coordinator's.

Some come with a twin that switches a feature off and must recompute, or pays otherwise.

Four break something on purpose, and each must be reported: coordinators that never recompute (`--no-recompute`), a compute side that never yields, a node's KV caches changed, and a network where no pull arrives (`--no-pulls`). Coordinators that recompute too soon are the protocol's own code broken, which has no switch for it: `tests/check.sh` builds the simulator with `tests/mutations/broken_coordinators.patch`, runs this cluster with node 4 restarted, and the oracle must report the recomputation that should not have been.

`ctest` runs the scenarios as `simulation-suite`. Three more ctest targets:

- `simulator-tests`, the simulator's unit tests (`tests/simulator/`): the simulated links on messages sent by hand, with no protocol running: ordering on links, ordering on connections, loss in runs, each piece at its own time, the share of pieces that get through at 5% loss, TCP's repair of lost segments, and cuts one way and both ways with who reaches whom following them (`tests/simulator/cluster/network_test.cpp`); and the oracle's times ([checks.md](checks.md#the-oracles-times)).
- `simulation-any-location` is one run in which a node holds the only checkpoint of a shard it does not normally store, the completed checkpoint. Once the shard's nodes have failed, the new node finds the empty KV cache at a lost value, the coordinator recomputes from the completed checkpoint and tells the new node about that location, and the new node pulls the checkpoint from it.
- `simulation-all-off` is one run with every feature that only saves time switched off ([protocol.md](../protocol.md#settings)): nothing pushed, every value pulled, no slices, no parity, no partial sums kept before their all-reduce, no KV cache from another node of the shard, no question through a third node. Three stages of two shards, two nodes a shard, 1% loss, one node down for a while and another killed: the request must still end with the reference's tokens and every shard's KV cache bit for bit, only later. It is what shows that the rules are right without what makes them fast.

## Runs with faults drawn from the seed

```bash
docker exec oldnet ./build/simulate --random 100 --first 1 --hard --oneway
docker exec oldnet ./build/simulate --random 50 --first 1000 --long --oneway --set checkpoint_every=8
docker exec oldnet ./build/simulate --random 50 --first 3000 --deleg --oneway
docker exec oldnet ./build/simulate --random 50 --first 4000 --csever --oneway
docker exec oldnet ./build/simulate --random 50 --first 2000 --prefill --requests 3 --oneway
docker exec oldnet ./build/simulate --random 50 --first 1 --hard --oneway --allreduces 6
docker exec oldnet ./build/simulate --random 50 --first 5000 --chunks --oneway --allreduces 6
```

`--random N` runs N seeds from `--first`, on 3 stages of 3 shards with two nodes each and 4 spare nodes, each storing 3 shards, unless told otherwise. Each seed draws its faults (nodes killed, restarted, stopped or cut off; nodes killed at random, as many as leave every shard a node and a stored copy) and the run's conditions (duplicated and late datagrams, late answers from the compute side, a memory limit, packets lost in runs in a third of the runs, a slow storage in about a third of the runs, and slices for every all-reduce that can have them in half of the runs).

The prediction, written before any run: every request finishes; no recomputation that was not needed; no node left behind; no assignment that took away a shard's last KV cache that can progress. The last lines give the seeds with a problem, the recomputations and why, the longest pauses, and how many runs had each fault and condition.

| option | the runs |
|---|---|
| `--hard` | 5% loss, a jitter of 10 ms, two slow nodes, and half the killed nodes come back |
| `--long` | 160 tokens and 3–9 faults per run |
| `--csever` | cuts between a coordinator and nodes too |
| `--deleg` | the node of request 1's first coordinator cut off, for a while or for good: another takes the coordinator's role over |
| `--prefill` | a 256-token prompt, faults from 0.5 s |
| `--chunks` | a 256-token prompt in chunks of 64, faults from 0.5 s; half the seeds lose 0.5–3% of packets |
| `--oneway` | half the cuts between two sets go one way only |
| `--wipes` | restarts wipe the node's storage |
| `--each` | a line for every seed with a recomputation or a long pause |

## The odds a layout survives

How likely a layout is to survive losing some of its nodes for good at once, with no protocol run, is the program `survival-odds` (`experiments/predict/survival_odds.cpp`). That says what it takes to survive, not whether the protocol does; for that, run the protocol with `kill` or `killrand` faults.
