# spec/

TLA+ specifications of the protocol: its rules, each in a model small enough that TLC tries every order in which things can happen, faults among them, and tells whether what the rules are for still holds.

- To read one: its first lines (`<layer>/<model>/<Model>.tla`) say which rules it stands behind, in what worlds it was checked, how far and how long; its `README.md`, what each world and each broken variant shows.
- To run them: `docker exec -w $PWD oldnet spec/run.sh --fast`, a minute or two ([Tools](#tools)).
- What was not checked to the end is said so, there and in `expected.tsv` (`unfinished`), and stands for nothing.

## Design: a chain of assumptions and guarantees

The protocol is in layers, and so is its specification: each layer takes for granted what the layer below it brings about, and brings about what the layer above takes for granted. One model a layer (or a dimension of one), each small enough to be checked through; the sentence that joins two layers is written once, in `common/`, and both the model that checks it and the model that assumes it take it from there.

| layer | directory | what it is about | takes for granted | brings about | models |
|---|---|---|---|---|---|
| what is observed | `observed/` | the requester's tokens | nothing | the tokens are the reference's, in order, all of them | `ideal` |
| decisions | `decisions/` | what is computed and kept; which request is computed; who is on which shard | `Fetched`; `Truth`, `IsFailed`; `Listed` | `Ideal` (by refinement) | `shard-storage`, `vacant-shards`, `log-replay`, `log-replay-partial-view`, `request-queue` |
| the exchange | `exchange/` | how a value a node lacks comes to it; how a node comes to know whom to ask | `Truth`, `IsFailed` | `Fetched`, `Listed` | `fetch`, `storage-reads`, `on-demand-values`, `ask-places`, `many-fetchers`, `provider-slots`, `counterpart`, `fetch-several`, `kept-asks`, `roster` |
| evidence | `evidence/` | how datagrams become what a node may believe of another | the network loses, repeats, delays and reorders; a node restarts | `Truth`, `IsFailed` | `peer-records`, `node-liveness` |

The joining sentences (the contracts):

| contract | what it says | checked by | taken for granted by |
|---|---|---|---|
| `Truth` | what a node holds of another was said by that one, no earlier than the node's own stamp it echoes; a later record stands, never an earlier one again | `peer-records` (`RecordIsTrue`, `RecordNoOlderThanEcho`, `LaterRecordStands`), for one peer | every other model: a record, a view, whom a node takes as up |
| `IsFailed` | a node that has heard others for the timeout, and hears them still, takes another as failed once nothing that says it ran, heard of itself or of others, is younger than the timeout; one that was killed is taken as failed in the end, by every node; one that is running and within reach of the rest is not | `node-liveness` (`KilledIsFailed`, `RunningIsNotFailed`); what a node hears by its own asking, for one peer, `peer-records` (`NoMisjudgement`, `KilledIsFailed`, `HeardAgain`) | `shard-storage` (`DeclareFailed`, `Misjudge`, `HearReport`), `vacant-shards` (`declared_failed`), `log-replay`, `log-replay-partial-view` (`MisjudgedMove`, `SeemsFilled`), `fetch` (`DeclareFailed`, `Misjudge`), `request-queue` (`DeclareFailed`, `AllWordsArrived`) |
| `Fetched` (`common/FetchGuarantee.tla`) | a value that a running node within reach goes on holding comes to whoever lacks it | `fetch`, `storage-reads`, `on-demand-values`, `ask-places`, `many-fetchers`, `provider-slots`, `fetch-several`, `kept-asks` | `log-replay`, `log-replay-partial-view`: a step is enabled once a running node holds its input; `shard-storage`: a shard's weights come, whole, of a running node that holds them; `log-replay`: a running node gives what is in its storage (a step of its log, a token of its header, a partial sum of a handoff, a snapshot, a shard's weights) at once, wherever it is now; `request-queue`: a request itself and its tokens come, by name, of a running node that holds them |
| `Listed` | every node keeps a roster, an entry a node, each changed by its node alone and saying no more than that node has and all its storage holds: while two nodes stay running, each comes to hold the other's entry as that one says it, and the same entry of every node, with no third running node for it; an entry a node holds is never put back to one said before it, unless the node it is of restarted with its storage wiped | `roster` (`SaysOnlyWhatItHas`, `SaysAllItStores`, `EntriesReachEveryone`, `RostersAgree`, `NoOlderEntryReplacesNewer`, `ShardPeersKnowEachOther`, `HolderIsFound`) | `fetch`: the fetcher's candidates off the layout; `shard-storage`: whom a node pulls a shard's weights of; `vacant-shards`: who else is on a shard, which shards have a node; `log-replay`: a node knows at once who is on its shard, and a node that may leave, which shard has no node (save for the misjudged moves it models) |
| `Filled` | a node that can be spared goes by itself to a shard with no node: while as many nodes as there are shards stay running, every shard has a node in the end; there are finitely many moves; with no kill none leaves a shard vacant, and with one none does on the word of a node that was gone before the one that moves had a shard to go to | `vacant-shards` (`Filled`, `MovesEnd`, `NoMoveVacatesShard`, `NoMoveOnWordBeforeKill`), each node with a roster of its own | `shard-storage`, `log-replay`, `log-replay-partial-view` (`FillVacantShard`): all nodes judge by one roster, or which node goes to which shard is left open |
| `Filled` | while as many nodes as there are shards are running, and each shard's weights are in the storage of one of them, every shard comes to have a node on it that has its weights | `shard-storage` (`FilledInTheEnd`) | `log-replay-partial-view`: a node on a shard has its weights, and `Feasible` counts nodes alone |
| `NoStall` | while the world is feasible (as many nodes as there are shards are running, and every shard's weights and the request are in the storage of one of them), a request that is not done has a step that can be made: a step of the request, a replay, a log filled of the stage's others, a move to a shard with no node; what happens by itself comes to an end, so it ends done | `log-replay` (`NoStall`, `ProgressMeasureGrows`), `log-replay-partial-view` (`NoStall`), of one request; a step of theirs has one all-reduce, and their worlds with a handoff have no decoded step | `request-queue`: the nodes that compute a request produce its next token (`ProduceToken`); it has no shards and no logs |
| `Ideal` | what the requester may observe | `request-queue`, of each request (refinement) | nothing |

Checked is not proved: a sentence holds in every order of events of the worlds its models name, which are small, and nothing is said of larger ones. And that what one model takes for granted is what another checks is read, not checked, where the model above has nothing the layer below is made of (`log-replay` has no datagrams): the table says which sentence it is, so that it is one sentence.

Rules written once (`common/`): `Search.tla`, the search in turn (`fetch`, `storage-reads`, `on-demand-values`, `fetch-several`, `kept-asks`); `FetchGuarantee.tla`, the form of `Fetched`; `StageLog.tla`, the stages, the nodes on their shards and the log (`log-replay`, `log-replay-partial-view`); `Numbers.tla`, the greatest, the least and the sum; more as they are found in two models.

How the models are kept small:

- a model varies one thing: one value or several (`fetch`, `fetch-several`), one fetcher or several, one kind of fault a world; where two things meet, a world of its own;
- no quantities: how many bytes or how long is the mathematical model's and the measurements'; a specification says "once", "at most one", "in the end";
- a rule is in the specification with a broken variant that a named property catches, or it is not a rule yet.

## Layout

One directory a layer, and in it one directory a model; `common/` is what several models share.

Eighteen models. What each checks, and what it stands on, is in its own readme.

- [`ideal`](observed/ideal/Ideal.tla): what the requester of a request may observe, with no mechanism in it. It has no worlds of its own: `request-queue` is held against it.
- [`shard-storage`](decisions/shard-storage/README.md): which shards' weights the nodes' storages hold, and of whom a node pulls the weights it lacks. There is no request in it; `log-replay-partial-view` has one, and takes a node's weights for granted.
- [`vacant-shards`](decisions/vacant-shards/README.md): how a shard with no node comes to have one, each node deciding by a roster of its own. `shard-storage`, `log-replay` and `log-replay-partial-view` take one roster for all, or leave open which node goes.
- [`log-replay`](decisions/log-replay/README.md): the values of one request: the log, replay, the ordinary step, snapshots, leaving a shard. No messages and no roster: a value comes to whoever asks for it.
- [`log-replay-partial-view`](decisions/log-replay-partial-view/README.md): `log-replay`, small, with what it takes as given put back: what a node says apart from what it holds, rosters that may be old, asks that bring nothing, a network that is cut.
- [`request-queue`](decisions/request-queue/README.md): how a request comes in, waits its turn and ends, with no node in a place of its own. The one model with several requests; it has no shards and no log.
- [`fetch`](exchange/fetch/README.md): how a node takes one value of another, by datagrams: whom it asks, and when it switches. The value lies in the provider's memory. The other models of this layer but `roster` each add one thing to it.
- [`storage-reads`](exchange/storage-reads/README.md): the value lies in the provider's storage, and to read it takes time.
- [`on-demand-values`](exchange/on-demand-values/README.md): the value is produced only when it is asked for, from what the fetcher itself has, so that each waits for the other.
- [`ask-places`](exchange/ask-places/README.md): a node keeps the asks it cannot give for at once, a bounded number: what becomes of one fetcher whose ask may find no place.
- [`many-fetchers`](exchange/many-fetchers/README.md): the same bound with every fetcher in it, each with a value of its own and free to switch.
- [`provider-slots`](exchange/provider-slots/README.md): how many nodes have pieces on their way to one fetcher at once, and when one that it left counts no more. It has ticks, as `node-liveness` has.
- [`counterpart`](exchange/counterpart/README.md): whom a node asks first, so that the nodes that hold a value are asked by as many each. To `fetch` it is all one who is first.
- [`fetch-several`](exchange/fetch-several/README.md): several values asked of the same nodes at once: what is each value's own, and what is the node's.
- [`kept-asks`](exchange/kept-asks/README.md): an optimization on top of the rest: a value is asked for before it is produced, and costs no one-way delay once it is.
- [`roster`](exchange/roster/README.md): how a node comes to know who is on which shard and what each storage holds, and so whom to ask.
- [`peer-records`](evidence/peer-records/README.md): what a node may believe of one other by the datagrams between the two, and when it takes it as failed.
- [`node-liveness`](evidence/node-liveness/README.md): the same of all the nodes, each asking but one at a time: how long ago a node was last alive is passed on.

Around a model, by kind:

- `<layer>/<model>/worlds/`: the configurations the model must pass, one world each, named for its shape and then for what befalls it (`2-stages-of-2-shards-4-nodes-1-restart`). Beside the properties its README names, a world checks `TypeOK`, that every variable keeps to its kind and its range (where a world has two configurations, one of them does).
- `<layer>/<model>/broken/`: the model's broken variants, in one module that extends it (`<Model>Broken.tla`), and a configuration for each, named for what is wrong in it (`leaves-on-any-nodes-word`), which swaps the variant in (`Op <- Other`) on a world. Each must be caught.
- `<layer>/<model>/premises/`: the same where it is no rule that is broken but a premise that does not hold. Each must be caught.
- `<layer>/<model>/apart/`: what a README says beside its tables: that a state comes about, or that a change of a rule holds.

What ties the code to the models is the simulator's oracle (`simulator/oracle/`): on every run of the code it checks, by itself and reading none of the code's own judgements, the properties a run can show (that a move leaves no shard vacant, `NoMoveVacatesShard`; that nothing is kept of a request that is over, `NothingKeptOnceOver`).

## Tools

The tools run on the JVM inside the `oldnet` container (installed by hand, not in the Dockerfile yet):

- Java: `openjdk-21-jre-headless` (apt).
- TLC and SANY: `/opt/tla/tla2tools.jar` (latest release of tlaplus/tlaplus).

`run.sh` runs TLC on one configuration, at low priority on pinned cores, so that it does not disturb timing runs:

```
docker exec -w $PWD oldnet spec/run.sh decisions/log-replay/worlds/2-stages-3-nodes-1-misjudged
```

It takes the configuration's path from this directory, checks a world on the model and a broken one on the model's broken variants, and pins TLC to the CPUs in `TLC_CPUS` (a `taskset` list; default `8-15,40-47`, one whole CCD; the container must have them), with one worker a CPU. Deadlock checking is off: a state where nothing more happens is legitimate (a request finished, every shard with a node and the faults spent).

`expected.tsv` has a line for each configuration: what must come of it (every property holds, or the one that must fail), how many distinct states there are, how long it took, and a number for the text it was checked on (the configuration and the modules it stands on, their comments left out). Every run is held against its line. A configuration that was not run to the end has its line too (`unfinished`), and is told apart: it is no pass.

```
docker exec -w $PWD oldnet spec/run.sh --fast      # a minute or two: half of the configurations
docker exec -w $PWD oldnet spec/run.sh --all       # all of them: hours, the longest world by itself an hour and a half
docker exec -w $PWD oldnet spec/run.sh --changed   # runs nothing: what was checked on another text than today's
```

`--fast` is for as one goes along: every model is in it with its broken variants, and most with a world. Once a model is changed, `run.sh --all --changed` runs what stands on the text that changed, and `--write` puts what came out into the table. `spec/run.sh` alone tells the rest.
