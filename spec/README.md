# spec/

TLA+ specifications of the protocol: its rules, each in a model small enough that TLC tries every order in which things can happen, faults among them, and tells whether what the rules are for still holds.

- To read one: its first lines (`<layer>/<model>/<Model>.tla`) say which rules it stands behind, in what worlds it was checked, and how far; the comments at its properties and at its broken variants (`broken/<Model>Broken.tla`), what each asks and what each breaks. [The models](#the-models) says of each what it takes for granted and leaves out, and [What checking them found](#what-checking-them-found) what came of it.
- To run them: `docker exec -w $PWD oldnet spec/run.py --fast`, a minute or two ([Tools](#tools)).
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

Around a model, by kind:

- `<layer>/<model>/worlds/`: the configurations the model must pass, one world each, named for its shape and then for what befalls it (`2-stages-of-2-shards-4-nodes-1-restart`). Beside the properties its configuration names, a world checks `TypeOK`, that every variable keeps to its kind and its range (where a world has two configurations, one of them does).
- `<layer>/<model>/broken/`: the model's broken variants, in one module that extends it (`<Model>Broken.tla`), and a configuration for each, named for what is wrong in it (`leaves-on-any-nodes-word`), which swaps the variant in (`Op <- Other`) on a world. Each must be caught.
- `<layer>/<model>/premises/`: the same where it is no rule that is broken but a premise that does not hold. Each must be caught.
- `<layer>/<model>/apart/`: what is said of a model beside its worlds and its broken variants: that a state comes about, or that a change of a rule holds.

What ties the code to the models is the simulator's oracle (`simulator/oracle/`): on every run of the code it checks, by itself and reading none of the code's own judgements, the properties a run can show (that a move leaves no shard vacant, `NoMoveVacatesShard`; that nothing is kept of a request that is over, `NothingKeptOnceOver`).

## The models

Eighteen. A module's first lines say which rules it stands behind and in what worlds it was checked; the comment at a property says what it asks, and the one at a broken variant (`broken/<Model>Broken.tla`) what is wrong in it. What came of each configuration is its line of `expected.tsv`. Here, of each model: what it checks, what it takes for granted, and what it leaves out.

### What is observed

- **[`ideal`](observed/ideal/Ideal.tla)**: what the requester of a request may observe, with no mechanism in it. It has no worlds of its own: `request-queue` is held against it.

### Decisions

- **[`shard-storage`](decisions/shard-storage/ShardStorage.tla)**: which shards' weights the nodes' storages hold, and what goes by it: which node goes to a shard no node is on, and of whom a node pulls the weights it lacks. It says when the other models may take a node's weights for granted: while each shard's weights stay in the storage of a node that is running, every shard comes to have a node on it that has them.
  - *Takes for granted*: every node hears what every other says of its storage (`Listed`), and at once (nodes with a roster each are `vacant-shards`'); what a running node goes on holding comes to one that lacks it (`Fetched`), which needs a node to know at once that its storage was wiped; a pull that waits its turn is late, not lost.
  - *Leaves out*: the request (`log-replay-partial-view` has it); the tables some stages' steps read; a storage that is full; time, and so what the order of the pairs spares of it.
- **[`vacant-shards`](decisions/vacant-shards/VacantShards.tla)**: how a shard with no node comes to have one, with nobody to assign it: each node decides for itself, by its own roster, and leaves its shard only on the word of a node of a lower id that is on it.
  - *Takes for granted*: every node is heard by every other in the end (`Listed`); one that was killed is taken as failed in the end, and one that is running by mistake a bounded number of times (`IsFailed`); a cut heals.
  - *Leaves out*: the request and the weights; time. The program looks for its pair once a gossip interval, and the model at every change: the model is the stricter of the two.
- **[`log-replay`](decisions/log-replay/LogReplay.tla)**: the values of one request. No value is lost: a node writes what it used and made of each step to its log, one that lost its KV cache replays its own log, and a step nobody holds is done as an ordinary step. A node leaves its shard safely. With a configuration's switches it has the request's header and its end (when a node may drop a request), a storage found too full (which logs may go), and snapshots of the KV cache (what must be whole before one is installed).
  - *Takes for granted*: who holds a value provides it at once (`Fetched`: there are no messages); a node knows at once who is on its shard (`Listed`).
  - *Leaves out*: more requests than one; a step's several all-reduces (a step has one, and an entry of the log is a step whole) and the head's (`on-demand-values`); a snapshot's segments and how a node finds who holds one; a storage too full for the log of the stage a node is on; time. Its worlds with a handoff have no decoded step and no header: what a snapshot needs of the partial sums and what it needs of the header are each checked in worlds of their own.
- **[`log-replay-partial-view`](decisions/log-replay-partial-view/LogReplayPartialView.tla)**: `log-replay`, small, with what it takes as given put back, to see whether the rules that hold apart hold together: what a node says it holds apart from what it holds, whom a node asks found in a roster that may be old, a value taken only of a node that says it holds it and does, and a network that cuts a node off.
  - *Takes for granted*: a record is its node's and current (`Truth`), `IsFailed`, and `Fetched` in the form that an ask that brings nothing is no step.
  - *Leaves out*: the request's header and its lane (`request-queue`); which of several nodes goes to which shard (`vacant-shards`); records heard late; how a fetcher switches (`fetch`) and the roster's datagrams (`roster`); the weights in the roster (`shard-storage`).
- **[`request-queue`](decisions/request-queue/RequestQueue.tla)**: how a request comes in, waits its turn and ends, with no node in a place of its own: a requester numbers its requests itself, each node keeps a header, and computes the first of what it has. The one model with several requests, and the one held against `ideal` (by refinement). Nothing of the requester's is fair: it may fall silent at any time.
  - *Takes for granted*: the nodes that compute a request produce its next token (`NoStall`); a request and its tokens come, by name, of a running node that holds them (`Fetched`); the timeout is longer than a word takes to come round.
  - *Leaves out*: shards, stages and where each node is; the logs and the KV cache's content; a node's word late on its way; a stream of requests without end. Three nodes and two requesters with a fault were not checked to the end (`unfinished`).

### The exchange

- **[`fetch`](exchange/fetch/Fetch.tla)**: how a node takes one value of another, by datagrams: whom it asks, and when it switches. The value lies in the provider's memory. The other models of this layer but `roster` each add one thing to it.
  - *Takes for granted*: a node's record says what the node said last (`Truth`, `IsFailed`); a cut heals, which is the one place that says datagrams between two running nodes get through in the end; and two premises of the device's: two answers compared are as far apart as an uplink takes to send one thing of the value's class, and what is of a higher class is bounded.
  - *Leaves out*: the roster's datagrams (`roster`); a node's words and the piece after them lost one without the other (`storage-reads`). Every fault at once does not finish: each world bounds the faults of one kind.
- **[`storage-reads`](exchange/storage-reads/StorageReads.tla)**: the value lies in the provider's storage, and to read it takes time, more than any number of asks and answers: what a node answers meanwhile, and how the fetcher goes by it.
  - *Takes for granted*: `fetch`'s premise, and beside it that the next ask is late enough for what a node sends right after its answer to have come; that the fetcher's ask is kept (`ask-places`).
  - *Leaves out*: nodes that do not answer (`fetch`). That the fetcher asks for the pieces it lacks alone, and that what a node reads for others is bounded, cost bytes and memory when broken, which nothing here counts.
- **[`on-demand-values`](exchange/on-demand-values/OnDemandValues.tla)**: the value is produced only when it is asked for, from what the fetcher itself has (the head's partial sum), so that each waits for the other.
  - *Takes for granted*: a producer that has the input comes to the end of producing (the device's); a fetcher that asks comes to have the input (the last stage's output is produced before the head's all-reduce, and waits for nothing of it).
  - *Leaves out*: how long a round is, which is why a producer says that it is producing; the bound on the asks kept (`ask-places`); what else waits on an uplink (`storage-reads`, `fetch`).
- **[`ask-places`](exchange/ask-places/AskPlaces.tla)**: a node keeps the asks it cannot give for at once, a bounded number in places of two kinds (for what is in its storage, for what is not produced yet): what becomes of one fetcher whose ask may find no place.
  - *Takes for granted*: whoever has an ask for what is in a storage kept is done some day.
- **[`many-fetchers`](exchange/many-fetchers/ManyFetchers.tla)**: the same bound with every fetcher in it, each with a value of its own and free to switch by `fetch`'s rule.
  - *Takes for granted*: an ask and its answer are one act (datagrams lost and late are `fetch`'s); the asks of others come to an end, which here they do because each fetcher wants one value.
- **[`provider-slots`](exchange/provider-slots/ProviderSlots.tla)**: how many nodes have pieces on their way to one fetcher at once, and when one that it left counts no more: an ask expires a stall timeout and two one-way delays after the fetcher last asked the node, and by nothing else. It has ticks, as `node-liveness` has: the rule is a relation of two clocks.
  - *Takes for granted*: a datagram takes a bounded time. Not that datagrams come in the order sent: every world reorders them.
  - *Leaves out*: an ask that says a piece was lost; answers that say how much is before the value; several values at once.
- **[`counterpart`](exchange/counterpart/Counterpart.tla)**: whom a node asks first, so that the nodes that hold a value are asked by as many each. To `fetch` it is all one who is first; here a state is a placement of the nodes, with no time and no datagrams.
  - *Takes for granted*: the askers' rosters agree (where they do not, the pairings differ, which costs time and nothing else).
- **[`fetch-several`](exchange/fetch-several/FetchSeveral.tla)**: several values asked of the same nodes at once: what is each value's own, and what is the node's. With one value the two cannot be told apart.
  - *Leaves out*: datagrams lost and nodes known to hold a value (`fetch`). Three candidates or three values were not checked to the end; the two are already apart with two of each.
- **[`kept-asks`](exchange/kept-asks/KeptAsks.tla)**: an optimization on top of the rest: a value is asked for before it is produced, by a list of what a node awaits of another, and costs no one-way delay once it is. The core stays beneath it.
  - *Takes for granted*: a node's datagrams come to the fetcher in the order sent, or are lost.
  - *Leaves out* (a first cut): cut paths; a node refuted by where it is or by being past the step; a planned node that produces the value later than it is needed; values produced when asked for, and several of one pair; the requester.
- **[`roster`](exchange/roster/Roster.tla)**: how a node comes to know who is on which shard and what each storage holds, and so whom to ask: an entry a node, changed by that node alone, passed on by gossip.
  - *Takes for granted*: a running node gossips once a period; a datagram to a running node within reach comes unless it is lost, and a node cut off is joined again; a node takes another as failed by asking it (`IsFailed`).
  - *Leaves out*: the logs an entry may say (no property turns on them); what a node does with the roster (it only finds whom to ask: what is concluded is concluded on a node's own answer); the digest (a datagram carries a whole roster); the roster's size and how soon it spreads, which are the mathematical model's.

### Evidence

- **[`peer-records`](evidence/peer-records/PeerRecords.tla)**: what a node may believe of one other by the datagrams between the two, and when it takes it as failed: stamps and their echoes, asks said again at twice the wait, a round.
  - *Takes for granted*: a datagram is on its way a bounded time, or it is late, which is a fault; what is due is done at its time.
  - *Leaves out* (a first cut): several peers, and what one node hears coming to all (`node-liveness`); a datagram that carries part of what a node says; losses in a row; a peer that speaks first; the observer's own restart.
- **[`node-liveness`](evidence/node-liveness/NodeLiveness.tla)**: the same of all the nodes, each asking but one at a time: how long ago a node was last known to be alive is passed on, dated by the hearer's own clock, and a node judges only while it hears somebody.
  - *Takes for granted*: nothing of the network for the age never being too young, nor for a killed node being taken as failed by those that hear each other; that no running node is taken as failed stands on a network that is timely and on a timeout that covers how old an age comes to be while a word goes round.

## What checking them found

What the models showed beyond their properties holding: a rule that had to change, a premise that had to be said, or a rule that turned out to be thrift.

**A rule changed, or a constraint on the code**

- *What is due is done at its time* (`peer-records`). With nothing that makes a node ask again when the ask is due, one lost datagram has a running peer taken as failed. For the code: what is due is seen at its time, whatever else comes in.
- *The longest wait before an ask is said again* (`peer-records`) is the failure timeout less two transits, over the losses in a row to be survived and one: then one ask is still answered within the timeout, however far the doubling has gone. With the timeout itself as the longest wait the same holds only while the timeout is many times the first interval.
- *A word must come after the pair* (`vacant-shards`). With no kill the age of a word does not matter. With one it does: nodes killed together are not taken as failed together, so for a while the shard to be filled is vacant to a node and the other node of its own shard, gone as well, is not taken as failed yet. A word from before lets it go, and a second shard is vacant. What is left is a node that answers and is killed then, before the other has gone.
- *A snapshot is installed only where three things are whole* (`log-replay`): the stage's steps in the log, the node's own shard's partial sums of the handoffs, and at the last stage the header's tokens. Installing is as many replays in one, and a replay leaves the partial sum or the token beside the KV cache; a node past steps whose partial sums or tokens nobody holds will not make them, and the request stalls in a feasible world. So a shard's partial sums are kept beyond the shard, with its snapshots.
- *A node leaves a request it is still to compute only after a timeout* (`request-queue`). That another node holds a request whole is a denial until it is heard, and right after a request came, or after two nodes hear one another again, it may only not have been heard yet: a node that switched at once would drop a KV cache and replay it later, for nothing.
- *As many writers as storages that may be wiped, and one more* (`request-queue`): a request told to the requester as written by so many nodes survives one wipe fewer, not more. It is lost only until its requester says it again.
- *A step of a log that cannot be read is a wipe* (`log-replay-partial-view`). A node that takes the step out of its log and runs on has a KV cache past the hole, so neither replay, nor the ordinary step, nor filling the log brings it back; where it alone held the step, whoever needs it waits for good.
- *An ask expires by time alone* (`provider-slots`). Three things look as if they could free a slot and do not: that the node answered that it does not hold the value (a piece it sent before may come after), that it restarted (the last ask may come to it after, and its storage still holds the value), and that every piece asked of it has come (which holds only while a node that was killed is down for longer than a round trip).
- *What is the value's and what is the node's* (`fetch-several`): the model as first written, right for one value, was its own second broken variant.
- *A node provides again only on evidence that what it gave was lost* (`kept-asks`). In the first run an ask by name that came to a node while what it had provided was on its way made it provide again, each time.
- *The roster* (`roster`): an entry that says what the layout says must still be sent (a node that moved and then restarts is back where the layout puts it, and every node that heard it move would keep "moved" for good); a node whose storage was wiped says itself again whenever it hears an entry of itself not before its own, ties included, at any time; and taking the heard entry as its own brings back a node that says it holds what it cannot give.

**What does not hold, and what it costs**

- *An entry of the roster can be put back, for a while, across a wiped storage* (`roster`): a node that had restarted and then has its storage wiped cannot know the start number it had, and a datagram sent before may stand in the place of its newer entry until it hears of it and says itself again. An entry only says whom to ask: it costs a wrong whom-to-ask for a while.
- *With a datagram lost and a higher class at once, a node that provides may be switched from* (`fetch`, `storage-reads`). It costs an ask of another node, and the value is taken all the same.
- *A shard left vacant on the word of a node killed just after it spoke* (`vacant-shards`, `log-replay`): the exception is a chain of words, and a fault after any of them excuses the move. The shard is filled again like any other, and nothing is lost.
- *A value several shards ask one shard for is not shared out* (`counterpart`): where the asking shards are down to one node each and the asked one is not, its first node is asked by all of them. Within a stage that costs nothing, since the step waits for the node that is alone anyway; from one stage to the next the first node sends its partial sum of the handoff once for every shard of the next stage.

**What only costs time, and what is thrift**

- *A node that says it holds a value it does not hold stalls nothing by itself* (`log-replay-partial-view`). No rule reads a record but to choose whom to ask, and a value is taken only of a node that holds it. It stalls the request once a rule waits for what is said: so that a node says only what it can read out is needed exactly where some rule defers to what is said, and the rules defer nowhere.
- *A wrong guess that only costs time in one rule becomes a stall where another reads it as a fact* (`log-replay-partial-view`): an ask that brought nothing read as "it has it no more"; a token the header tells was produced read as "do not produce it again"; the roster read as the answer that a node is on a shard.
- *A roster that is old, lacks a node or says too much only costs time* (`log-replay-partial-view`) while it is read for whom to ask alone.
- *That a log is the request's and the stage's, not the shard's nor the lane's, is thrift* (`log-replay-partial-view`): a node that leaves its shard, or switches to another request, keeps its log and goes on providing it. Break it and nothing fails, since a step nobody holds is done as an ordinary step; what the rule saves is the steps that would be done again.
- *A storage too full takes nothing that is needed* (`log-replay`): what must not happen is a KV cache ahead of the node's own log, and no more.
- *That the pairs stand in one order spares moves alone* (`vacant-shards`): with a spare node going to any vacant shard nothing is violated; several go to one shard, and all but one go on from there.
- *A node need not know whether the world is feasible* (`shard-storage`): in one that is not, what it does in vain is a move, and those come to an end.
- *What a crowd costs is time* (`many-fetchers`): a fetcher whose ask finds no place goes round the nodes while others are provided for.
- *Rules that no property here tells apart*, each there for what it spares: among the nodes that said they hold a value, the one asked last first, and the counterpart (`fetch`); that the node asked in a gossip answers with what it has later (`roster`); that a producer does not begin what it cannot produce, keeps what it produced until the next ask, and looks for the input in the round (`on-demand-values`); that every node of a shard computes (`log-replay`).

**What a model could not tell**

- *A model with no messages cannot tell three ways to a step apart* (`log-replay`): the sum of a node that did the step, the step filled into the log, and that node's input are one there, so that a rule broken in one way has another take its place. Those rules have no broken variant, and are to be matched in a model with messages.
- *The moves read nothing of the request* (`log-replay`): a property of the moves alone is checked with no step at all, in far fewer states.

## Tools

The tools run on the JVM. The `oldnet` container has them (the Dockerfile installs both); outside it, any Java 21 and a `tla2tools.jar` do, with `TLA_JAR` set to the jar's path:

- Java: `openjdk-21-jre-headless` (apt).
- TLC and SANY: `/opt/tla/tla2tools.jar` (a release of tlaplus/tlaplus).

`run.py` (Python, the standard library alone) runs TLC on one configuration, at low priority on pinned cores, so that it does not disturb timing runs:

```
docker exec -w $PWD oldnet spec/run.py decisions/log-replay/worlds/2-stages-3-nodes-1-misjudged
```

It takes the configuration's path from this directory, checks a world on the model and a broken one on the model's broken variants, and pins TLC to the CPUs in `TLC_CPUS` (a list such as `0-3,8`; by default all that the process may run on), with one worker a CPU. Deadlock checking is off: a state where nothing more happens is legitimate (a request finished, every shard with a node and the faults spent).

`expected.tsv` has a line for each configuration: what must come of it (every property holds, or the one that must fail), how many distinct states there are, how long it took, and a number for the text it was checked on (the configuration and the modules it stands on, their comments left out). Every run is held against its line. A configuration that was not run to the end has its line too (`unfinished`), and is told apart: it is no pass.

```
docker exec -w $PWD oldnet spec/run.py --fast      # a minute or two: half of the configurations
docker exec -w $PWD oldnet spec/run.py --all       # all of them: hours, the longest world by itself an hour and a half
docker exec -w $PWD oldnet spec/run.py --changed   # runs nothing: what was checked on another text than today's
```

`--fast` is for as one goes along: every model is in it with its broken variants, and most with a world. Once a model is changed, `run.py --all --changed` runs what stands on the text that changed, and `--write` puts what came out into the table. `spec/run.py` alone tells the rest.
