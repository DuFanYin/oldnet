# One run

```bash
docker exec oldnet ./build/simulate --stages 3 --P 3 --replication 2 --spares 4 --n-gen 40 --fault kill:4@10 --fault kill:13@10
```

`--stages` G and `--P` P make S = G × P shards, each with `--replication` nodes (node n's home shard is n mod S), plus `--spares` nodes beyond them. Each node's storage holds `--store` shards. The defaults are the target layout: 320 shards, 20 stages of 16, two nodes each and one more for the coordinator (641), each storing 5 shards; the made-up model's sizes and times are test constants unless a profile is given ([README.md](README.md)). All options are in `simulator/options.cpp`; the protocol's settings are set by name (`--set name=value`, [protocol.md](../protocol.md#settings)).

| | options |
|---|---|
| layout | `--stages`, `--P`, `--replication`, `--spares`, `--store` |
| requests | `--requests`, `--stagger` (seconds between them), `--prompt` (tokens), `--n-gen` |
| network | `--loss` (the share of IP packets lost), `--burst` (in runs this long on average), `--delay-ms` (one way, default 20), `--jitter-ms` (default 2), `--dup P` (duplicated datagrams), `--late P` and `--late-s` (late datagrams), `--up-mbit` and `--down-mbit` (a node's link up and down, default 20 and 100) |
| compute side | `--profile FILE` (the model's sizes and times, `key value` lines), `--step-ms`, `--allreduces` (per step), `--own-bytes` (the part of a partial sum that is the node's own share), `--cb-ms`, `--late-cb P`, `--mem-mb` (a node over this much memory goes off), `--mem-gbs` (the device's memory bandwidth, default 0.5), `--load-ms`, `--fetch-ms`, `--storage-mbs` (default 20) and `--storage-ms` (default 0.5), `--core in,out,instruction_ps,message_instructions` (a node's core: [README.md](README.md); `0,0,0,0` charges nothing), `--slow N` (node N computes slower), `--cold` (every node starts with empty memory), `--tiny-kv-caches` |
| the run | `--seed`, `--seconds` (the longest the run goes on; by default derived from the run's faults and the oracle's times), `--verbose` (every node's log, in virtual time), `--trace FILE` (every transition of the nodes' and coordinators' state, one line each, appended to FILE: [the trace](#the-trace)), `--no-checks` (the nodes' invariants not checked), `--twice` (the same seed again: every event must be the same), `--other-seed S` (another seed: the tokens must be the same), `--no-oracle`, `--done-at-once`, `--protocol-cost PCT` (the protocol's own work counted: [what it prints](#what-a-run-prints)) |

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

## What a run prints

A run prints each problem (`PROBLEM:`), its messages by kind (`messages:`), its records by why they were sent (`records:`), how out of date the nodes' directories were (`directories:`), and one line of results, `simulation-result:`, with these fields among others:

| field | what |
|---|---|
| `ok`, `pause`, `recomputations`, `assigns`, `coordinators` | whether it passed, the longest pause between two tokens, the recomputations, the assignments, and the coordinators the requests had in all |
| `fetches_cut`, `checkpoints_lost`, `checkpoints_refused`, `read_back_s`, `storage_waited_s` | fetches stopped, checkpoints lost before they were written or refused by the storage, time spent reading checkpoints back, time the storages' pieces waited for others' |
| `taken`, `not_taken`, `asked_say`, `promised`, `by_order`, `catch_ups` | how values were pulled and asked for |
| `checkpoints_mb`, `kv_caches_mb`, `repaired_mb`, `bulk_asks` | megabytes of checkpoints and KV caches sent, and of pieces sent again |
| `wiped`, `learnt`, `told_older` | wiped storages, and the incarnations relearnt |

A run that did not finish says where each request is waiting.

With `--protocol-cost PCT` the run counts the protocol's own work on each device, its node's and its coordinators': the host's instructions and cycles of the calling thread in user mode (`device/clock.h`, `ThreadCounters`: `perf_event`), from each input to the protocol (a message, a tick, a wake, the compute's or the storage's answer) until it returns, but what it asks of the simulation meanwhile (sending, the compute side, the storage, the log), which is charged its own way (`Machine::InProtocol`, `Machine::Outside`). A line `protocol-cost:` says the share of a device's core it took, at what an instruction of the protocol's code takes the device's core (`CoreCosts::instruction_ps`, whatever the host's load): at most and on its device, and on average, with what the run charged for it on average (each input its kind's average: [README.md](README.md)); the instructions a second at most, a step on average, the host's cycles an instruction (by which `instruction_ps` was set), each kind of input's instructions on average, and a device's inputs of each kind a second. Past PCT% of a device's core on average it is a problem (0: said only): the average, not the busiest device, which moves with the nodes a fault happens to take. The counts are the host's, not virtual: the line differs from run to run and is not part of a run's outcome (`tests/check.sh` compares the rest).

## The trace

The trace (`--trace FILE`) is for following a run step by step, and for checking it against the specification (`spec/integrated/`). It begins with a header: `# layout`, `# settings` and a `# request` line for each request. Each line after it is a time in seconds and an endpoint, then `key=value` fields: a fault the simulation made (`fault=Off`, `fault=Restart` with `wiped`), or one transition of the protocol's state. A transition's `action` is the specification's (`MakePart`, `MakeSum`, `Finish`, `Follow`, `TakeStart`, `CatchUp`, `Save`, `Take`, `Snapshot`, `Drop`, `CanProgress`, `DeclareFailed`, `HeardAgain`, `CollectToken`, `Advance`, `Recompute`, `Assign`, `TakeOver`, `StepDown`, `PullRequest`) or, for what the specification does not have, a verb and a noun of the code's (`LearnRequest`, `EndRequest`, `ExpireRequest`, `LoseKvCache`, `GiveBackRequest`, `DeclareLost`, `UpdateShard`, `EndCoordinatorRole`, `SendAssignment`); then `node`, the endpoint that made it, `req` and `attempt`, the request and the attempt that endpoint follows (a node's own transition has neither), and the action's fields. A value is named `kind:at:step`, then its all-reduce for a partial sum or a sum, and its slice for a slice of one (`protocol/trace.h`). Tracing changes nothing in the run.
