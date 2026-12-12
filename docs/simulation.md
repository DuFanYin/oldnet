# The simulation

`simulate` (`simulator/`) runs the protocol of a whole run in one process: every node's `NodeProtocol` and every request's `ClientProtocol` (`protocol/`), a made-up network, a made-up compute side and virtual time. One thread, one queue of events ordered by time; every random draw comes from the seed, so the same seed gives the same run, event for event. Hundreds of nodes run for minutes of virtual time in seconds of real time, so the rules can be tried on hundreds of seeds and on faults no test bench can make: deterministic simulation testing.

What is real in it: the rules, every line of `protocol/`, the same code the runtime's processes run. What is made up:

- the network: links with a delay and a rate, access switches and a core switch, TCP connections as the runtime has them (in order while a connection holds, what it holds lost when it breaks), datagrams that can be lost (`--loss`: an IP packet's chance; a datagram larger than one is lost when one of its fragments is), doubled or late, and otherwise come in the order they were sent from one endpoint to another, jitter or not (one path's queues keep it), a value's pieces (one IP packet each) lost each on its own but taken through the network in bundles of up to 60000 bytes of data, each as one message of their bytes and headers, handed in order when it comes (a piece at a time would be some thousands of events a value; the bundle leaves the sender's link up and takes the receiver's link down as a whole), multicast to a stage's nodes under the sender's access switch (no switch routes it), a node's messages to a client lost until the client's address came to the node's process, with a datagram from the client or with a message of the client's that another node passed on, which carries the address that node learnt (the runtime learns a client's address so; a restart forgets it), shards fetched over the links they cross; with `--queue` a message waits on its sender's link up behind the messages sent before it, and on its receiver's link down behind those that reached the receiver's access switch before it, as a switch serves a port (whole messages, store-and-forward; the links to and from the core do not queue; a connection's messages stay in order on the way). Were the link down taken when a message is sent, a small message queued behind its sender's checkpoint copies would hold it, idle, for the messages that reach the switch before it does;
- the compute side: a node has one CPU; a step is its all-reduces plus one pieces of compute (`--step-ms` a decode step), and a step waiting at an all-reduce gives the CPU to another request's step, in the runtime's order (fewer tokens, then the lower request number; one to go first that becomes ready takes the CPU at once, the rest of the piece computed later); its answers reach the protocol a little later (`--cb-ms`);
- the model: everything a step gives is a hash of what went in, so any node computing a shard's step gives the same bits, a state that missed anything gives other bits, and the tokens do not depend on timing.

## One run

```bash
docker exec oldnet ./build/simulate --stages 3 --P 3 --replicas 2 --spares 4 --n-gen 40 --fault kill:4@10 --fault kill:13@10
```

`--stages` G and `--P` P make S = G × P shards, each with `--replicas` nodes (node n's home shard is n mod S), and `--spares` nodes beyond them; each node's storage holds `--store` shards. The defaults are the layout of 224 shards: 14 stages of 16, two nodes each. The options are in `simulator/main.cpp`; the protocol's settings go by name (`--set name=value`, [protocol.md](protocol.md#settings)).

| | options |
|---|---|
| layout | `--stages`, `--P`, `--replicas`, `--spares`, `--store`, `--leaf` (nodes on an access switch, in order; 0: one switch), or `--leaf-stages K` (each node under its home stage's switch, K stages a switch: the emulator's placement) |
| requests | `--requests`, `--stagger` (seconds between them), `--prompt` (tokens), `--n-gen` |
| network | `--loss`, `--jitter`, `--queue` (links that queue), `--dup P` (datagrams doubled), `--late P` and `--late-s` (datagrams up to this many seconds late) |
| compute side | `--step-ms`, `--allreduces` (a step's), `--cb-ms`, `--late-cb P` (a step replaced still calls back, a little later), `--mem-mb` (a node over this much memory goes off), `--load-ms` (a shard read from storage), `--fetch-ms` (a shard fetched over one link with nothing else on it: its size at the link's rate; a fetch whose load a later one replaced stops), `--storage-mbs` (default 20: the storage writes checkpoints and reads them back one at a time at this rate, a read before the writes waiting, off the node's loop; one is read from memory until written, and lost with the process before; 0: at once), `--slow N` (node N computes slower), `--cold` (every node loads its home shard at the start, as a node with its memory empty), `--tiny-states` |
| clients | `--delegate T` (a second client takes request 1 over at T seconds, with the tokens the user has), `--second T` (a second client of request 1 from T seconds on) |
| a run | `--seed`, `--seconds` (the most a run goes on), `--settle` (how long it goes on after the requests are done, the last fault and the last work), `--verbose` (every node's log with the virtual time), `--twice` (the same seed again: every event must be the same), `--other-seed S` (another seed: the tokens must be the same), `--no-judge`, `--done-at-once` (the clients say they have every token at once, as the runtime's do, not after the checks at the end) |

Faults (`--fault`, any number):

| fault | what |
|---|---|
| `kill:N@T` | node N's power off at T seconds: what it had in memory is gone |
| `restart:N@T1-T2` | off at T1, its process starts again at T2 with its storage |
| `stop:N@T1-T2` | node N stopped, then running again |
| `cut:SET@T1-T2` | SET cut off from everything else (no T2: for good) |
| `cut:SET\|SET@T1-T2` | the two sets cut off from each other; both reach the rest |
| `oneway:SET\|SET@T1-T2` | what the first set sends the second is lost |
| `leaf:L@T1-T2`, `core@T1-T2` | an access switch, the core switch down |
| `killrand:F@T` | a fraction F of the nodes, drawn from those not off |
| `corrupt:N@T` | node N's states changed: the checks must say so |
| `wipe:N@T1-T2` | as `restart`, its storage wiped: its incarnation and checkpoints gone (its shards there again) |

A SET is nodes and ranges of nodes, `c` for every client, `cI` for client I: `0-15,40,c`.

A run passes when every request gets its tokens, those of the request computed in one place; nothing logged `WRONG` (the compute side holds the protocol to its contract); every shard ends with a ready node, and every ready node with every request's state at its end, bit for bit the reference's; there was no recomputation that was not needed and no assignment that took a shard's last usable state away; no running node has a record of another newer than that node's own, and no node learnt its incarnation from others without a storage wiped; every running node a client with every token reaches has let the request go three and a half poll periods after the client said so, keeping nothing of it but its tokens (the clients say so only once the states at the end have been checked, unless `--done-at-once`; a counterfactual's clients do not say so); and the simulation's own judge (`judge.cpp`, which shares no code with the protocol and reads facts only) agrees, and saw no shard's chain of states broken without a recomputation, nor whole without progress. A run prints what its nodes did (`counts:`), its messages by kind (`messages:`), each problem (`PROBLEM:`), and one line of results, `simulation-result: ok=... pause=... recomputations=... assigns=...` (and, when there were any, the fetches stopped, the checkpoints lost with their process before they were written and those refused, and the storages' time reading checkpoints back: `fetches_cut=... checkpoints_lost=... checkpoints_refused=... read_back_s=...`; the messages nodes could not send a client whose address they had not learnt: `to_unknown_client=...`; with storages wiped, how many, the incarnations learnt and the nodes told their record was older: `wiped=... learnt=... told_older=...`). A run that did not finish says where each request waits. The judges' times are fixed (a chain whole must move within 30 s, a broken one be recomputed within the time to find a shard gone and assign it a node, a counterfactual runs 10 s) and take a checkpoint as had at once (the judge: a node without a state, from one of the shard's givers only, D2, with the tokens it carries, D1, and any from the attempt's start on, where the protocol pulls the start's or the common one: more hopeful there, which can report a problem that is not one but hides none): they hold for a storage that reads a shard's checkpoint in a few seconds at most. With `--storage-mbs` below 0.2 (the random sets draw 0.2 to 5) a checkpoint read alone, or waiting for a write, takes longer, and runs are reported for that alone (at 0.02, 8 of the long set's 50).

## The scenarios

```bash
docker exec oldnet ./build/simulate --suite
```

Thirty-one scenarios on 3 stages of 3 shards, two nodes each and 4 spare nodes. Twenty-six try the protocol, each with what it predicts before it runs: done or not, how many recomputations, the longest pause between two tokens. A node killed, both nodes of a shard, a cut in halves, a client cut off from a shard, a delegate taking over, two clients of one request, a fault in a long prompt, messages lost one way (a node's, a client's). Five break something on purpose: clients that recompute too soon or never, a compute side that does not yield, a node's states changed, a protocol that never pulls; each must be reported. `ctest` runs it as `simulation-suite`.

`simulate --check-net` (`ctest`: `simulation-net`) checks the links that queue on messages sent by hand, no protocol running: a message sent later that reaches the receiver's switch first goes first, as datagrams and on connections; a connection across the core, with jitter, delivers in order; a value's 100 pieces come in order, in two bundles, at the times their bytes take; of 2000 pieces with 5% of packets lost, 1860-1940 come, in order, from every bundle (none lost whole).

`ctest`'s `simulation-givers` is one run (3 stages of a shard, 9 nodes) where a node holds the only checkpoint of a shard it is not a giver of: it fetched the shard, made the checkpoint there and restarted on its home shard; the client must recompute from the start, and the judge must find that needed.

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

`--random N` runs N seeds from `--first`, on 3 stages of 3 shards with two nodes each and 4 spare nodes unless given. Each seed draws its faults (nodes killed, restarted, stopped, cut off, switches down, nodes killed at random, as many as leave every shard a node and a node that stores it) and the world's switches (links that queue, datagrams doubled and late, the compute side's answers late, a memory bound, access switches: of S nodes each, a replica of every shard under each, or of a stage's nodes each; a slow storage, 0.2-5 MB/s, in about a third of the runs). Predicted before any run: every request done; no recomputation that was not needed; no node left behind; no assignment that took a shard's last usable state away. The last lines give the seeds with a problem, the recomputations and why, the longest pauses, and how many runs had each fault and switch.

| option | the runs |
|---|---|
| `--hard` | 5% loss, jitter, two slow nodes, and half the nodes killed come back |
| `--long` | 160 tokens and 3-9 faults a run |
| `--csever` | cuts between a client and nodes too |
| `--deleg` | the first client cut off for a while or for good, and a delegate takes over |
| `--prefill` | a prompt of 256 tokens, faults from 0.5 s |
| `--chunks` | a prompt of 256 tokens in chunks of 64 (`chunk_len`: each value of a chunk in tens of pieces), faults from 0.5 s; half the seeds lose 0.5-3% of IP packets |
| `--oneway` | half the cuts between two sets one way |
| `--wipes` | the restarts drawn wipe the node's storage (`wipe`) |
| `--each` | a line for every seed with a recomputation or a long pause |
