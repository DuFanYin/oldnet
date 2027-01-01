# The mathematical model

The mathematical model (`formulas/`) works out what the system should do from what it is given: the device, the network, the language model on its layout, and the protocol's rules and settings. It runs no protocol and sends no datagram. It has two uses.

- **To know a number before it is measured.** A measured time alone says nothing about whether it is good. Beside a derived one it does: if the two agree, the parts of that time are understood, and if they do not, either the derivation leaves something out or the program does something that it should not.
- **To choose the parameters.** The failure timeout, how often a KV cache is saved as a snapshot and how many shards a node stores are all compromises. The model says what each choice costs on either side.

How it stands beside the specifications, the simulator and the emulator is in [`overview.md`](overview.md).

## How it is laid out

The model is a set of Python modules, one for each question, and one C++ program, `survival-odds`. A module that answers a question is run by itself and prints one number a line: a key, the value, and in most cases what it is.

```bash
uv run -m formulas.survival      # in the container, from the repository's root, once the C++ is built
```

This document gives none of the printed values, because they change with the program and its settings.

| the question | module |
|---|---|
| What are the device, the network and the layout that all the other numbers are for? | `example` |
| Can a request still be completed after a random loss? | `survival`, and the program `survival-odds` |
| How long does a token take, and the first token of a prompt? | `token_time` |
| How fast could a token be if the protocol cost nothing? | `ideal_time` |
| What does a node hold in its memory, and how many nodes may there be? | `memory` |
| What does a step write in the log, and how large is a snapshot? | `log`, `snapshot` |
| How long is a value on its way, how long does a pull of weights take, how fast does gossip spread? | `link` |
| How much do the nodes send? | `traffic` |
| When is a node taken as failed, and how often wrongly? | `absence` |
| How long is a recovery, part by part? | `recovery`, `replay`, `shard_lost`, `resumed` |
| How does a request fare while nodes keep leaving and coming back? | `churn` |
| What do snapshots cost, and what do they save? | `snapshot_cost` |
| What follows from the number of shards that a node stores? | `stored_shards` |
| What are the ranges of the numbers that a person chooses? | `chosen` |
| What would other ways give, or another model on other devices? | `rotation`, `token_only`, `other_spec` |

Three more modules print nothing by themselves: `facts` reads what the others start from, `slices` walks an all-reduce node by node, and `churn_drawn` draws a request over nodes that come and go.

## What it takes as given

| what | where it is kept |
|---|---|
| **the device**: one core counted as 0.25 GHz of the host's, memory read at 0.5 GB/s, 200 MiB of memory for a node, a storage of 32 GB at 20 MB/s with 0.5 ms for each access; what the kernel's work on a datagram costs the core | `device/spec.h` |
| **the network**: 20 Mbit/s up and 100 down, 20 ms one way, 2 ms of jitter on average and at most twice that, one datagram in a thousand lost | `device/network.h` |
| **the model on the layout** of 20 stages of 16 shards: for each stage how long a step computes, the bytes of its all-reduces and of its output, the size of a shard's weights and of a snapshot; how many instructions the protocol spends on each kind of input | the profile and the planning's data, `simulator/profiles/` |
| **the protocol's settings**: the failure timeout, the refresh and gossip intervals, how often the protocol is called, the prompt's chunk, the longest request | `protocol/base/settings.h`, as the program `plan` prints them |

Part of the profile is itself measured: what a step's operations take beyond the reading of its weights, and the protocol's instructions for each input. The model starts from the cost of each small piece of work, and derives what the whole takes when many such pieces wait for one another across the network.

Everything below assumes the same as the system does: nodes are destroyed at random, the set of nodes is fixed, and all nodes are one kind of device.

## The odds of survival

**The question.** Some of the nodes, drawn at random, are destroyed at once. How likely is it that the request can still be completed?

**The idea.** Two conditions decide it, and together they are exact: at least as many nodes are left as there are shards, and every shard's weights are in the storage of a node that is left. The first is a comparison. The second is a matter of counting. The layout divides the shards into blocks, and a node stores one whole block, so a shard is lost only when every node of its block is. The blocks have no node in common. For each block one can write down in how many ways it loses some of its nodes and keeps at least one, and multiplying these over the blocks gives the number of kill sets that leave every shard stored. Divided by the number of all kill sets of that size, this is the probability. It is exact, not an estimate from draws.

**What follows.** The first of the two conditions to fail sets the limit. With enough shards stored on each node it is the first, the number of nodes, so that every spare may be lost: with k nodes for a shard, (k−1)/k of all nodes. Storing still more shards on each node then does not raise that limit. It shortens the recovery, because fewer weights have to be pulled.

**Where.** `survival-odds` computes the odds for any number of nodes, shards stored and nodes destroyed (`--odds`), the most that may be destroyed at given odds (`--most`), and draws a kill set for a run (`--draw`). Its check compares the odds with every kill set of small layouts and with draws on large ones (`--check`), and the same check must fail for odds that are wrong on purpose (`--broken`). `survival` counts the same way and prints what other designs would keep of the same nodes: a majority within each shard, a majority of five nodes that decide for all, or no node ever moving to another shard.

## The time of a token

**The question.** How long does a token take with nothing failing, and where does the time go?

**The idea.** A step goes through the stages one after another. In each stage, stretches of computing alternate with all-reduces, then the output is handed to the next stage. At the end come the head and the way of the token back to the first stage. `token_time` adds these up. An all-reduce lasts as long as its slices take on the uplink and the latest of them takes on its way, twice, because it has two rounds. The device has one core, and the protocol's work goes first on it, so the computing is drawn out by the share of the core that the protocol takes. Each term is also divided by what the time is spent on (computing, the protocol's work, waiting to be asked, waiting for the uplink, bytes, the way, repairs), so that it can be laid beside the account of a run that `experiments.record.steps` gives. The same formula gives a token with the optimizations off, with datagrams lost singly or in runs, and with delays that differ between pairs of nodes. On a prompt's chunk, whose values are several times larger, it gives the first token, as a least and a most. It also gives what a token takes longer once nodes are destroyed and their shards filled again.

**The best that could be reached.** `ideal_time` asks how far a token is from what the device and the network would allow. It walks a token from node to node with nothing of the protocol charged: no work of its own, no parity, no wait for a value that is already produced. It does so for the all-reduce as the protocol does it, and for the best way that was found, which the protocol does not use. The second is the yardstick. It is **not a proved lower bound**: a better way to do the all-reduces would lower it. The module prints which share of its pace a measured token reaches. What is missing is the price of the protocol, and of the way it does its all-reduces, when nothing fails.

## Memory, the log and storage

**Memory.** Every item of a node's memory has an upper bound that follows from the rules: the weights, the KV cache, the values of the steps in progress, what a node makes and reads for others, the socket buffers, the tables about other nodes. The planning adds them up (`planning/budget.h`), and refuses a layout whose heaviest node does not fit. `memory` prints the sum for the layout with different numbers of nodes. Only the tables and the socket buffers grow with the number of nodes, so the memory also limits how many nodes there may be, and the module prints that limit.

**The log.** A step writes to the log what its stage took from others and what the node itself gives to the next stage. Its own partial sums inside the stage are not among them, because their totals are. `log` prints the bytes and the time to write them. Replay, backfill and traffic all start from these bytes.

**A snapshot.** Its size depends on the kinds of layer in the stage. A recurrent layer has a state of fixed size, and what an attention layer keeps grows with every position. So about half the stages have snapshots that hardly grow with the request (`snapshot`).

**How many shards a node stores.** `stored_shards` takes this number as its variable and prints everything that moves with it: the tables in memory, the storage filled, the bytes to hand out before the first request, the odds of survival, the share of vacant shards whose weights must be pulled, and how long a wiped storage takes to fill again. It also prints how few nodes an adversary who knows the layout would have to pick to lose a shard. More shards stored make recovery shorter and that number larger, and are paid for in storage and in the bytes handed out.

## The link and the traffic

**One value, and a pull of weights.** `link` holds what follows from the network's delay, rate and loss and the storage's rate: when an answer must have come, how long a value takes from the ask to its last piece, how many pieces one parity should cover. For weights the uplink of the node that provides them is the narrow place. A downlink takes in five uplinks, so a node pulls from up to five others at once, and when several pull from few, they share those uplinks. The time given for this is the **least** possible: it assumes that the nodes that pull divide the providers evenly among them.

**Gossip.** In each round every node exchanges what it knows with one other, so the number of nodes that know a piece of news about triples, and the last few take a little longer. The time until all know it grows with the logarithm of the number of nodes. This time is the base of the failure timeout.

**Traffic.** A value is sent once to each node that wants it. So `traffic` counts what the nodes that are there take, plus what they say all the time whether or not a request is going on. Each spare on a shard adds one more taker, and that is the running cost of spares. After a loss, the module goes stretch by stretch: nothing but gossip and repeated asks while the loss is being found, then the weights pulled, the logs filled, nothing for replay, which reads the node's own log, and afterwards less than before, because fewer nodes are given each step.

## A live node taken as failed

**The question.** How long must a node hear nothing of another before it takes it as failed, and how often is it wrong?

**The idea.** The timeout has a range. It must be longer than the age that the news of a live node can reach. That is the time gossip takes to reach all, and a margin on top: half of that time again, or the time for which a node may hear nothing before it stops judging others, whichever is longer. Below this, live nodes are taken as failed though nothing has happened. That breaks a premise of the protocol, and the planning refuses such a setting. At the other end, waiting longer than a replacement takes is only a waste of time.

**What `absence` prints.** The range; how long a node may be cut off with nobody taking it as failed; the odds that a live node is judged failed because datagrams were lost; and the odds that a requester which is there is forgotten. These odds are upper bounds. The module also shows a limit: after a very large loss, gossip often meets nodes that are gone, news travels more slowly, and the margin that the timeout has in normal times is used up. A wrong judgement is then possible, and it costs a move that was not needed.

`planning/numbers.h` computes the same range for any layout. The program `plan` prints it, and a run whose timeout nobody set by hand takes a longer one than the default if its layout needs it (`run_settings`). `chosen` prints the ranges of the timeout and of the refresh interval side by side, and the relations that must hold between the times whatever is chosen.

## The parts of a recovery

When a shard has lost all its nodes, the request stands still until another node serves it. The parts are those that [`recovery.md`](../protocol/recovery.md) describes, and each has its own derivation.

| part | the idea | module |
|---|---|---|
| **found and filled** | The timeout, less the age that the last news of a node already has when it fails, and half a gossip interval on average until the spare goes. It does not depend on how many shards were lost, except that the last of many shards waits nearly a whole gossip interval | `shard_lost`, `recovery` |
| **weights pulled** | Only where a block has fewer nodes left than it has shards. Then nodes that do not store the shard must come, and they share the uplinks of those that do. The block that is worst off sets the time | `recovery`, `link` |
| **weights loaded** | The storage's rate, and what the node writes to its log meanwhile | `recovery` |
| **caught up** | One replayed step is the stage's computing on the node alone: nothing is asked of others, and no one is waited for. The whole is that times the steps so far, or the steps since the snapshot. If other nodes of the shard keep the request going meanwhile, the steps made in that time are added | `replay`, `snapshot_cost` |
| **the next token** | The interrupted step was at some stage when the nodes went, with equal odds for each moment. If it had already passed the vacant shard's stage, it needs only that shard's part of the head, which takes the weights and no KV cache. Otherwise it waits for the replay | `shard_lost`, `resumed` |

`recovery` and `resumed` put the parts together for the loss of a share of all nodes. Which shards become vacant, who goes where and what must be pulled depends on who was destroyed, so they draw many kill sets from a fixed seed and print the median and the time that nine in ten stay within.

Three neighbouring cases are derived as well. A shard that has lost one of several nodes does not stop the request, but a step that was waiting for a value of the lost node waits until another is asked (`shard_lost`). Filling a log from other nodes is faster than replaying it, so it is mostly hidden behind the replay (`replay`). A stage that has lost all its nodes, and its logs with them, makes every step again at the ordinary pace of a step (`shard_lost`).

**Expected, and at most.** The modules give the time to expect. The longest that a recovery may take is worked out separately, in `planning/recovery_bound.h`: the slowest way for a loss to be found, every pull one after another from a single node, the load, and every missing step made again. The two answer different questions. A run that takes longer than the first is to be explained, and one that takes longer than the second has failed.

## Nodes that keep leaving and returning

**The question.** Each node is up for some time on average, then off for some time with its storage kept. How much slower is a request, and when can it no longer finish?

**The idea.** Two conditions must hold. The first is static: enough nodes are up at any one time, which is counted as for survival. The second is dynamic: a shard that becomes vacant must recover before too many others do. Vacancies come at a rate that follows from the number of nodes on each shard and from how often a node leaves, and each stops the request for as long as a recovery takes. If they come independently, the share of time in which none is in progress falls exponentially with the rate times the length of a stop. Without snapshots, a stop grows with the steps already made, so the same nodes that carry a short request easily may never finish a long one.

`churn` gives this in closed form. Beside it, `churn_drawn` plays the same rules one departure after another, for what the closed form simplifies: the pulls, nodes that return before their shard is filled, and spells with too few nodes. `churn` prints both, and takes much longer than the other modules because of the draws.

**Snapshots.** With snapshots, a stop no longer grows with the request, as long as the node that comes has the stage's log up to the snapshot. The copies cost uplink, core and storage all the time. `snapshot_cost` works out both sides for different intervals: how much slower a request becomes with nothing failing, and how much shorter a stop becomes. It also covers the node that has no log of the stage and must fill it first. A short interval costs more and saves little more, and a long one leaves much to replay. The module prints both sides for the default of `snapshot_every` and for half and twice that interval.

## Other ways, and another system

Some modules reckon designs that the protocol does not have, so that a choice can be weighed by numbers. `rotation` lets one node serve several shards in turn, which needs fewer nodes, but the weights must be read from the storage again and again. `token_only` keeps no log and computes everything again from the tokens, or replays several steps at a time.

`other_spec` puts a much larger model on larger devices through the same modules. It shows which conclusions belong to the protocol and which to this instance. Its inputs are published sizes and round assumptions, and no program was run of it.

## What holds the model to the rest

**One set of facts.** `formulas/facts.py` holds no copy of a fact of the device, the network or the model. It asks the programs `device-info` and `plan`, which are built from `device/` and `planning/`, and reads the profile that the simulator is given for this layout. So the formulas, the planning and the simulator start from the same rates and sizes.

**One place for each number.** A quantity is worked out in one module, and the others take it from there. Where the planning works out the same quantity in C++, the module asserts that the two agree: the time to an answer, the pull of a shard, the age of the oldest news, the time to find a loss. In the other direction, a unit test of the simulator compares the replayed step, the log's times and the core's work on a step's pieces with the numbers of the model (`tests/simulator/run/run_rates_test.cpp`).

**Cited numbers.** `formulas/cited.tsv` lists the numbers that are quoted from the model, each with its module and key. `tests/cited_numbers.py` runs every module listed there and compares what it prints with the list, character by character. A change of a fact or of a formula therefore shows at once in every number that it moves, and has to be accounted for.

**Tests of the formulas.** `tests/formulas/` holds them against something independent where that is possible: the bounds of survival against every kill set of small layouts, the odds that a requester is forgotten against the rule itself, the storage and the tables against the plan.

**Runs.** Three comparisons join the model to what was run.

| | what is compared | how |
|---|---|---|
| `experiments.record.measured` | single numbers that the formulas give, such as a token, a first token, a replayed step, the bytes sent | It reads them from the records of a set of runs made for the purpose, simulated or real |
| `experiments.record.parts` | each part of the recoveries of a batch of simulated runs | It divides the time taken by the time due, which the simulator's oracle worked out in the run. For a part that is due an average, the median of the batch must be at most 5% over it |
| the bound of a recovery | every pause of a run | The oracle applies it during a simulation, and `experiments.record.verdict` to the record of any run |

The oracle's due times are not the printed numbers of `formulas/`. They follow from the same rates, but from the facts of that one run: who used whose uplink, storage and core, and what went ahead ([`simulator.md`](simulator.md)). The formulas say what to expect of a layout, and the oracle what was due in one run.

## What it does not derive

Some quantities are only measured. Where a formula needs one, it stands as a named constant in the module that it belongs to.

- **The cost of the smallest pieces of work**: what the operations of a step take on the device, what the kernel and the protocol spend on a datagram. These come from measurements and are the model's inputs.
- **A token's time, where other formulas use it.** `token_time` derives it, but the modules on recovery, churn, snapshots and traffic take the one measured in simulation. The same holds for a prompt's chunk in `ideal_time`. So what they predict rests on a measured token, and not on the device's facts alone.
- **Small delays fitted to runs**: how long a vacant shard's part of the head takes once the weights are in, and how much later a request is for each node that leaves or returns while others are on its shard.
- **A token with the optimizations off.** Two factors in it are fitted or unexplained, and the formula gives less than the simulation shows.
- **Who pulls from whom.** Pulls of weights take longer than `recovery` gives when several nodes pull, because nodes choose their providers on their own and some choose the same. `link` also prints the time with providers drawn at random, which shows the size of that effect, but `recovery` uses the least time.
- **Loading beside a long log.** `recovery` prints how much longer the weights take when the storage also writes a log, but the times that it draws for whole recoveries leave this out, so after a long prompt they are too short.
- **What real processes add.** The model describes the simulated device and network. How far a run of real processes is from that is measured by running the same layout both ways ([`emulator.md`](emulator.md)).

It also says nothing about correctness. That the tokens are right, and that no order of events leaves a request stuck, is for the specifications and the oracle.
