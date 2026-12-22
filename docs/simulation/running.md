# One run

```bash
docker exec oldnet ./build/simulate --stages 3 --P 3 --replication 2 --spares 4 --n-gen 40 --fault kill:4@10 --fault kill:13@10
```

`--stages` G and `--P` P make S = G × P shards, each with `--replication` nodes (node n's home shard is n mod S), plus `--spares` nodes beyond them. Each node's storage holds `--store` shards. The defaults are the target layout: 320 shards, 20 stages of 16, two nodes each and one more (641), each storing 5 shards; the made-up model's sizes and times are test constants unless a profile is given ([README.md](README.md)). All options are in `simulator/options.cpp`. The protocol's settings are set by name (`--set name=value`, [protocol.md](../protocol.md#settings)); the times that follow from the network (`ask_again_ms`, `up_mbit`, `window_kb`) are derived from the run's network unless set (`derive_times`).

| | options |
|---|---|
| layout | `--stages`, `--P`, `--replication`, `--spares`, `--store` |
| requests | `--requests`, `--start` (when the first starts, 1 s), `--stagger` (seconds from one request done to the next) or `--every` (from one started to the next, done or not), `--prompt` (tokens), `--n-gen` |
| network | `--loss` (the share of IP packets lost), `--burst` (in runs this long on average), `--delay-ms` (one way, default 20), `--jitter-ms` (default 2), `--dup P` (duplicated datagrams), `--late P` and `--late-s` (late datagrams), `--up-mbit` and `--down-mbit` (a node's link up and down, default 20 and 100) |
| compute side | `--profile FILE` (the model's sizes and times, `key value` lines), `--step-ms`, `--allreduces` (per step), `--own-bytes` (the part of a partial sum that is the node's own share), `--cb-ms` (answers up to this late), `--late-cb P` (a step the protocol dropped still answers, changed, with this chance), `--mem-mb` (a node over this much memory goes off), `--mem-gbs` (the device's memory bandwidth, default 0.5), `--load-ms`, `--shard-mb` (a shard's weights as pulled), `--storage-mbs` (default 20) and `--storage-ms` (default 0.5), `--core in,out,instruction_ps,message_instructions` (a node's core: [README.md](README.md); `0,0,0,0` charges nothing), `--slow N` (node N computes three times slower), `--cold` (every node starts with nothing read), `--tiny-kv-caches` |
| the run | `--seed`, `--seconds` (the longest the run goes on; by default from the run's facts: [checks.md](checks.md#when-a-run-ends)), `--verbose` (every node's log, in virtual time), `--twice` (the same seed again: every event must be the same), `--other-seed S` (another seed: the tokens must be the same), `--protocol-cost PCT` (the protocol's own work counted: [what it prints](#what-a-run-prints)) |
| many runs | `--suite` (`--only NAME`: the scenarios whose names begin so), `--random N` and its switches ([scenarios.md](scenarios.md)) |

Faults (`--fault`, any number of them):

| fault | what |
|---|---|
| `kill:NODES@T` | the nodes' power goes off at T seconds; what they had in memory is gone |
| `restart:NODES@T1-T2` | off at T1; their processes start again at T2, with their storage |
| `wipe:NODES@T1-T2` | like `restart`, with their storage wiped: its checkpoints and the shards it pulled are gone, and so is its incarnation |
| `stop:NODES@T1-T2` | the nodes stop, then run again; what came meanwhile waits in their kernel |
| `cut:SET@T1-T2` | SET is cut off from everything else (no T2: for good) |
| `cut:SET\|SET@T1-T2` | the two sets are cut off from each other; both still reach the rest |
| `oneway:SET\|SET@T1-T2` | what the first set sends the second is lost |
| `killrand:F@T` | a fraction F of the nodes, drawn from those still on |
| `corrupt:NODES@T` | the nodes' KV caches are changed: the checks must catch it |

A SET is a list of nodes and ranges, `c` for the first node of the coordinator's order (the node that takes the role first, unless it cannot be spared: `at_order`), `cI` for the one I places after it, `r` for every requester, `rI` for requester I: `0-15,40,c`. NODES is a SET of nodes only (`c` among them), all hit at once: `kill:0-3,7@60`. A fault whose nodes or set do not parse is refused, and the run with it.

## What a run prints

A run that did not finish says where each request waits ([checks.md](checks.md#when-a-run-ends)); then each problem (`PROBLEM:`), and one line of results, `simulation-result:` (`simulator/report.cpp`), with these fields:

| field | what |
|---|---|
| `ok`, `done`, `seed`, `nodes`, `shards`, `requests` | whether it passed, whether every request was done; the run |
| `t_end`, `first`, `total`, `pause` | when it ended; of the requests, the latest first token, the longest from a request to its last token, and the longest pause between two tokens (s) |
| `recomputations`, `needless`, `admissions`, `take_overs`, `moves` | attempts begun after the first, those of them not needed ([checks.md](checks.md#by-the-facts)), requests admitted into a lane, coordinator's roles taken (the first included), nodes wished onto another shard that went |
| `delivered`, `dropped`, `mbytes`, `events`, `hash` | the network's datagrams and bytes, the events run, and the hash of every event: the same seed, the same hash |
| `alive`, `unstored`, `possible`, `most_stored` | at the end: the nodes that take part, the shards none of them stores, whether a request could still be computed (a node for every shard and one more, every shard stored, the tables held), the most shards one stores |
| `wrong`, `mem_mb`, `forgotten_answers` | lines logged `WRONG` and tokens not the reference's; the most memory a node took (watched with `--mem-mb`); answers of the compute side, changed, to steps the protocol dropped (`--late-cb`) |
| `datagrams_out`, `mbytes_out`, `pieces_in`, `pieces_unused` | what the nodes sent; the pieces they took in, and those of them they had no use for (a value already held, or a piece sent twice) |
| `checkpoints_lost`, `checkpoints_refused`, `read_back_s`, `storage_waited_s`, `rows_remote`, `to_unknown`, `wiped`, `learnt` | said only when there were any: checkpoints lost before they were written or refused by the storage, time spent reading them back, time the storages' pieces waited for others'; steps of a stage that reads the tables whose rows came from another node; datagrams to a requester whose address the node had not learnt; storages wiped, and incarnations learnt of others |

`--twice` and `--other-seed` add a line each: the same events again, the same tokens with another seed.

With `--protocol-cost PCT` the run counts the protocol's own work on each device: the host's instructions and cycles of the calling thread in user mode (`device/clock.h`, `ThreadCounters`: `perf_event`), from each input to the protocol (a message; a tick; a call, the compute's or the storage's answer) until it returns, but what it asks of the simulation meanwhile (sending, the compute side, the storage, the log), which is charged its own way (`Machine::InProtocol`, `Machine::Outside`). A line `protocol-cost:` says the share of a device's core it took, at what an instruction of the protocol's code takes the device's core (`CoreCosts::instruction_ps`, whatever the host's load): at most and on its device, and on average, with what the run charged for it on average (each input its kind's average: [README.md](README.md)); the instructions a second at most, a step's on average, the host's cycles an instruction, each kind of input's instructions on average, and a device's inputs of each kind a second. A second line gives one input's instructions at the most, by kind; a third, in a run of 16 tokens or more, each kind's average in the first eighth of the tokens and in the last. Past PCT% of a device's core on average it is a problem (0: said only): the average, not the busiest device, which moves with the nodes a fault happens to take; so is, in a run with no fault, a kind of input that takes a quarter more in the last eighth than in the first, since what a node keeps does not grow as a request goes on. The counts are the host's, not virtual: the lines differ from run to run and are not part of a run's outcome (`tests/check.sh` compares the rest).
