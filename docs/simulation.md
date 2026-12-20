# The simulation

`simulate` (`simulator/`) runs the protocol of a whole network in one process: every node's `Node`, the coordinators its device holds (`CoordinatorRoles`, `Coordinator`) and every request's `Requester` from `protocol/`, on a simulated network, with a stand-in for the model, in virtual time. It is single-threaded, with one queue of events ordered by time, and every random draw comes from the seed, so the same seed gives the same run, event for event. Hundreds of nodes run for minutes of virtual time in seconds of real time. So the rules can be tried on hundreds of seeds and on faults no test bench can make. This is known as deterministic simulation testing.

**What is real:** the rules. Every line of `protocol/` is the same code the real nodes run.

**What is simulated:**

- **The network.** A wide-area network: each node reaches every other directly, through its own access link (`simulator/cluster/fake_network.h`). A message leaves its sender's link up at its rate (20 Mbit/s by default), queued behind what the sender sent before it; crosses the network in the one-way delay (20 ms) and a jitter (2 ms on average, from 0 to twice it, at random); and comes in through its receiver's link down at its rate (100 Mbit/s), queued behind what came to the receiver before it. Without queues, a node could send a whole checkpoint and a value at once, each at full rate, and the results about checkpoints would not hold.
  - **TCP connections** behave as in the real system: in order while they hold, losing what they hold when they break. With `--loss`, each segment is lost at that chance and resent as TCP does (after three later segments arrive, or after the retransmission timeout, 200 ms, doubled for each repeated loss), and the messages behind it wait.
  - **Datagrams** can be lost (each packet on its own, or in runs of `--burst` packets on average: Gilbert's model), duplicated or delayed, and otherwise arrive in the order they were sent along one path. A value's pieces are lost one by one, but travel through the simulation in bundles of up to 60000 bytes, to save events.
  - **Requesters' addresses.** A node can reach a requester only after it has learnt the requester's address, from a datagram of the requester's or from a message passed on by another node, as in the real system. A device's coordinator endpoint is known from the plan.
  - **Shards** fetched from other nodes travel over the giver's link up and the taker's link down.
- **The compute side.** A node has one CPU. A step is its all-reduces plus stretches of compute between them (`--step-ms` for a decode step). A step waiting at an all-reduce gives the CPU to another request's step, in the same order as the real system (fewer tokens first, then the lower request number). A node of a stage before the last computes its rows of the output head as a stretch of its own (12 ms). Answers reach the protocol a little later (`--cb-ms`).
- **A node's one core.** The device's protocol and its kernel's network work share the core with the compute, as in the real system ([compute.md](compute.md#the-cores-network-work)): a message the protocol takes in costs 59.0 µs of the core, a datagram it sends 25.9 µs, a second of its life 6.6 ms (`--core-ns in,out,per_s`; `0,0,0` charges nothing). That work runs first come, first served and before the compute, which is pushed back by it (`Machine::core`, `device/core.h`); each event of a node's protocol (a message, a tick, a wake, an answer) begins once the work before it is done; what a node sends goes to the network once its core has sent its first datagram, and the link paces the rest. The coordinators a device holds share its core and its link with its node, as in the real system; requesters are not charged.
- **A node's storage.** One for the device, everything that reads or writes it in turn, as in the real system ([compute.md](compute.md#storage)): its checkpoints written and read back; a shard loaded (`--load-ms`, all of it a read of the storage); the table rows a node of stage 0 reads from its own storage, or that the node it asks reads from its own (a read a row); both ends of a fetch, read at the source and written here a piece at a time as fast as the link alone would carry them, the fetch done once the network and the last write both are (`Machine::storage`, `device/storage.h`).
- **The model.** Everything a step produces is a hash of what went in. So any node computing a shard's step gives the same bits, a KV cache that missed anything gives different bits, and the tokens never depend on timing.

## One run

```bash
docker exec oldnet ./build/simulate --stages 3 --P 3 --replication 2 --spares 4 --n-gen 40 --fault kill:4@10 --fault kill:13@10
```

`--stages` G and `--P` P make S = G × P shards, each with `--replication` nodes (node n's home shard is n mod S), plus `--spares` nodes beyond them. Each node's storage holds `--store` shards. The defaults are the rack network's layout: 224 shards, 14 stages of 16, two nodes each (the wide-area network's is 20 × 16). All options are in `simulator/main.cpp`; the protocol's settings are set by name (`--set name=value`, [protocol.md](protocol.md#settings)).

| | options |
|---|---|
| layout | `--stages`, `--P`, `--replication`, `--spares`, `--store` |
| requests | `--requests`, `--stagger` (seconds between them), `--prompt` (tokens), `--n-gen` |
| network | `--loss` (the share of IP packets lost), `--burst` (in runs this long on average), `--delay-ms` (one way, default 20), `--jitter-ms` (default 2), `--dup P` (duplicated datagrams), `--late P` and `--late-s` (late datagrams), `--up-mbit` and `--down-mbit` (a node's link up and down, default 20 and 100) |
| compute side | `--step-ms`, `--allreduces` (per step), `--own-bytes` (the part of a partial sum that is the node's own share), `--cb-ms`, `--late-cb P`, `--mem-mb` (a node over this much memory goes off), `--mem-gbs` (the device's memory bandwidth, default 0.5), `--load-ms`, `--fetch-ms`, `--storage-mbs` (default 20) and `--storage-ms` (default 0.5), `--core-ns in,out,per_s` (a node's core, above), `--slow N` (node N computes slower), `--cold` (every node starts with empty memory), `--tiny-kv-caches` |
| the run | `--seed`, `--seconds` (the longest the run goes on; by default derived from the run's faults and the oracle's times), `--settle`, `--verbose` (every node's log, in virtual time), `--trace FILE` (every transition of the nodes' and coordinators' state, one line each, appended to FILE: see below), `--no-checks` (the nodes' invariants not checked), `--twice` (the same seed again: every event must be the same), `--other-seed S` (another seed: the tokens must be the same), `--no-oracle`, `--done-at-once` |

Faults (`--fault`, any number of them):

| fault | what |
|---|---|
| `kill:NODES@T` | the nodes' power goes off at T seconds; what they had in memory is gone |
| `restart:NODES@T1-T2` | off at T1; their processes start again at T2, with their storage |
| `stop:NODES@T1-T2` | the nodes stop, then run again |
| `cut:SET@T1-T2` | SET is cut off from everything else (no T2: for good) |
| `cut:SET\|SET@T1-T2` | the two sets are cut off from each other; both still reach the rest |
| `oneway:SET\|SET@T1-T2` | what the first set sends the second is lost |
| `killrand:F@T` | a fraction F of the nodes, drawn from those still on |
| `corrupt:NODES@T` | the nodes' KV caches are changed: the checks must catch it |
| `wipe:NODES@T1-T2` | like `restart`, with their storage wiped: their incarnations and checkpoints are gone |

A SET is a list of nodes and ranges, `c` for the node of each request's first coordinator (the first node the layout spares in the request's order: `layout_first_coordinator`), `cI` for request I + 1's, `r` for every requester, `rI` for requester I: `0-15,40,c`. A node's number stands for its device, the coordinators it holds included. NODES is a SET of nodes only (`c` among them), all hit at once: `kill:0-3,7@60`. A fault whose nodes or set do not parse is refused, and the run with it.

### When a run passes

A run passes when all of these hold:

- every request gets its tokens, and they are those of the request computed in one place;
- nothing logged `WRONG` (the compute side checks that the protocol keeps to its contract);
- no node broke an invariant: after each event a node's process takes in, the simulation checks the node (`protocol/node/node_checks.h`: where it is, a request's life and KV cache on it) and that its device holds the coordinators the node holds the role of;
- every shard ends with a ready node, and every ready node holds every request's final KV cache, bit for bit;
- there was no recomputation that was not needed, no second recomputation of a request since the last fault (a node stopped or declared failed, a cut, a restart, a coordinator taking the role over), and no assignment that took away a shard's last KV cache that can progress;
- no node has a record of another newer than that node's own, and no node learnt its incarnation from others unless its storage was wiped;
- once a coordinator has every token, every node it can reach lets the request go within three and a half poll periods, keeping only the tokens;
- the simulation's own oracle agrees (below).

A run prints what its nodes did (`counts:`), its messages by kind (`messages:`), each problem (`PROBLEM:`), and one line of results, `simulation-result:`, with these fields among others:

| field | what |
|---|---|
| `ok`, `pause`, `recomputations`, `assigns`, `coordinators` | whether it passed, the longest pause between two tokens, the recomputations, the assignments, and the coordinators the requests had in all |
| `fetches_cut`, `checkpoints_lost`, `checkpoints_refused`, `read_back_s`, `storage_waited_s` | fetches stopped, checkpoints lost before they were written or refused by the storage, time spent reading checkpoints back, time the storages' pieces waited for others' |
| `taken`, `not_taken`, `asked_say`, `promised`, `by_order`, `catch_ups` | how values were pulled and asked for |
| `checkpoints_mb`, `kv_caches_mb`, `repaired_mb`, `bulk_asks` | megabytes of checkpoints and KV caches sent, and of pieces sent again |
| `wiped`, `learnt`, `told_older` | wiped storages, and the incarnations relearnt |

A run that did not finish says where each request is waiting.

The trace (`--trace FILE`) is for following a run step by step, and for checking it against the specification (`spec/integrated/`). It begins with a header: `# layout`, `# settings` and a `# request` line for each request. Each line after it is a time in seconds and an endpoint, then `key=value` fields: a fault the simulation made (`fault=Off`, `fault=Restart` with `wiped`), or one transition of the protocol's state. A transition's `action` is the specification's (`MakePart`, `MakeSum`, `Finish`, `Follow`, `TakeStart`, `CatchUp`, `Save`, `Take`, `Snapshot`, `Drop`, `CanProgress`, `DeclareFailed`, `HeardAgain`, `CollectToken`, `Advance`, `Recompute`, `Assign`, `TakeOver`, `StepDown`, `PullRequest`) or, for what the specification does not have, a verb and a noun of the code's (`LearnRequest`, `EndRequest`, `ExpireRequest`, `LoseKvCache`, `GiveBackRequest`, `DeclareLost`, `UpdateShard`, `EndCoordinatorRole`, `SendAssignment`); then `node`, the endpoint that made it, `req` and `attempt`, the request and the attempt that endpoint follows (a node's own transition has neither), and the action's fields. A value is named `kind:at:step`, then its all-reduce for a partial sum or a sum, and its slice for a slice of one (`protocol/trace.h`). Tracing changes nothing in the run.

### The oracle

The oracle (`simulator/oracle/`) shares no code with the protocol. It reads only facts (who holds what, who can reach whom) and decides independently whether the protocol did the right thing: no shard's chain of states may break without a recomputation, and no unbroken chain may stall.

- **What a node may start from.** The oracle takes a KV cache as the protocol may: a node with no KV cache takes the attempt's start, the empty KV cache in an attempt from the beginning, else the checkpoint of the start's step, its own or one held by any node it can reach; a node takes a farther state of its shard from a node it can reach (`kv_cache_transfer`).
- **Who holds a KV cache that can progress** has one definition (`GroundTruth::held`), used both by the oracle and by the check of whether a recomputation was needed.
- **Who can reach whom** (`FakeNetwork::reach`) is what the network and the relay settings allow, each way: a question directly or through a node the asker hears, and the answer back the way it came, or through a node the answerer hears, so that a question and its answer get there and back even across a one-way fault.
- **A recomputation was not needed** if the request could have finished in its attempt without it. The oracle learns of a recomputation from the coordinator's counts after the event it began in, before anything the coordinator sent reaches a node, and answers by running the same seed again with only the recomputations before it (`Coordinator::Simulation`, the one thing the simulation gives the coordinators besides holding back that they have every token until the checks at the end), the faults frozen from that event on. A recomputation needed only because the information was there but out of the coordinator's reach is shown as such ("information there"), not as a problem; so is one whose shard's farthest KV caches are on nodes the coordinator does not reach ("locations on the other side").
- **At most one recomputation after the last fault.** A fault is the simulation's (a node killed, stopped, restarted, cut off), a coordinator taking a node to have failed (`failure_timeout_ms` after it last heard of it, from its neighbours too), or a second coordinator of the request beginning. After the last one, a request is recomputed at most once. A recomputation is an attempt begun: two coordinators that begin the same attempt (the same count and start) make one, and the run's count of recomputations counts it once too.

**The oracle's times** are not fixed numbers. Each is the longest a legitimate path can take, computed from the run's facts (`GroundTruth::times`): the protocol's periods, the links' rates and delays, the bursts that may be queued ahead, the storage's speed, the compute side's speed, and a node's core (a crossing's first datagram out and last in; a step pushed back by its values' datagrams and its ticks). An unbroken chain must move within the time to find a node gone, ask around it, get a KV cache (from a checkpoint or from a node of the same shard), pull a step's values, and recompute what was kept. A broken chain must be recomputed within the time to find the shard gone, load it on a node, and get the checkpoint the nodes wait for. So the times hold at any speed: at 0.02 MB/s of storage, a chain of a 160-token run has 176 s to move; at the default 20 MB/s, 19 s. A run settles, and is judged, once nothing has happened for that long.

The simulator's unit tests (`simulator-tests`, `tests/simulator/oracle/ground_truth_test.cpp`) check each time against what it is made of, that a run's checkpoints fit the oracle's size, who holds a KV cache that can progress, and who reaches whom across one-way faults.

## The scenarios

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

- `simulator-tests`, the simulator's unit tests (`tests/simulator/`): the simulated links on messages sent by hand, with no protocol running: ordering on links, ordering on connections, loss in runs, the timing of pieces and bundles, the share of pieces that get through at 5% loss, and TCP's repair of lost segments (`tests/simulator/cluster/fake_network_test.cpp`); and the oracle's times (above).
- `simulation-any-location` is one run in which a node holds the only checkpoint of a shard it does not normally store, the completed checkpoint. Once the shard's nodes have failed, the new node finds the empty KV cache at a lost value, the coordinator recomputes from the completed checkpoint and tells the new node about that location, and the new node pulls the checkpoint from it.
- `simulation-all-off` is one run with every feature that only saves time switched off ([protocol.md](protocol.md#settings)): nothing pushed, every value pulled, no slices, no parity, no partial sums kept before their all-reduce, no KV cache from another node of the shard, no question through a third node. Three stages of two shards, two nodes a shard, 1% loss, one node down for a while and another killed: the request must still end with the reference's tokens and every shard's KV cache bit for bit, only later. It is what shows that the rules are right without what makes them fast.

## The odds a layout survives

How likely a layout is to survive losing some of its nodes for good at once, with no protocol run, is the program `survival-odds` (`experiments/predict/survival_odds.cpp`). That says what it takes to survive, not whether the protocol does; for that, run the protocol with `kill` or `killrand` faults.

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

`--random N` runs N seeds from `--first`, on 3 stages of 3 shards with two nodes each and 4 spare nodes unless told otherwise. Each seed draws its faults (nodes killed, restarted, stopped or cut off; nodes killed at random, as many as leave every shard a node and a stored copy) and the run's conditions (duplicated and late datagrams, late answers from the compute side, a memory limit, packets lost in runs in a third of the runs, a slow storage in about a third of the runs, and slices for every all-reduce that can have them in half of the runs).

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
