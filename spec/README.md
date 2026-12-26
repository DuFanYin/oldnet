# spec/

TLA+ specifications of the protocol.

## Design: a chain of assumptions and guarantees

The protocol is in layers, and so is its specification: each layer takes for granted what the layer below it brings about, and brings about what the layer above takes for granted. One model a layer (or a dimension of one), each small enough to be checked through; the sentence that joins two layers is written once, in `common/`, and both the model that proves it and the model that assumes it name it from there.

| layer | directory | what it is about | takes for granted | brings about | models |
|---|---|---|---|---|---|
| what is observed | `1-observed/` | the requester's tokens | nothing | the tokens are the reference's, in order, all of them | `ideal` |
| decisions | `2-decisions/` | what is computed, kept, dropped, recomputed; who is on which shard | `Taken`, `Known`; `Truth`, `AbsentByAsking`; `Settles`; `Roster` | `Ideal` (by refinement) | `integrated`, `lanes`, `storage`, `keep` |
| the role | `3-role/` | who holds the coordinator's role; two of them at once | `Truth`, `AbsentByAsking` | `Settles`; a request is done whichever side decided | `succession`, `sides` |
| the exchange | `4-exchange/` | how a value a node lacks comes to it | `Truth`, `AbsentByAsking` | `Taken`, `Known` | `taking`, `turns`, `awaiting` |
| evidence | `5-evidence/` | how datagrams become what a node may believe of another | the network loses, repeats, delays and reorders; a node restarts | `Truth`, `AbsentByAsking` | `evidence` |

The joining sentences (the contracts):

| contract | what it says | proved by | taken for granted by |
|---|---|---|---|
| `Truth` | what a node holds of another was said by that one, no earlier than the node's own stamp it echoes; a later statement stands, never an earlier one again | `evidence` (`SaidTrue`, `NotEarlier`, `LaterStands`), for one peer | every other model: a record, a view, what a coordinator believes |
| `AbsentByAsking` | a node takes another as absent only having asked it itself and heard nothing for the timeout; one that stopped is taken as absent in the end; one that is up and within reach is asked again and heard | `evidence` (`NoFalseAbsence`, `StoppedIsAbsent`, `HeardAgain`), for one peer, given that the node goes round (asks it once every so long, whatever came of the ask before) | `integrated` (`DeclareFailed`, `Misjudge`, `HeardAgain`), `succession`, `taking` (`quiet`) |
| `Taken` (`common/Take.tla`) | a value that an up node within reach goes on holding comes to whoever lacks it | `taking`, `turns`, `awaiting` | `integrated`: a step is enabled once an up node holds its input; `storage`: a shard's weights come, whole, of an up node that holds them and that the asker hears; `keep`: an up node gives what is in its storage (a step of its log, a part of a handoff, a shard's weights) at once, wherever it is now |
| `Roster` | every node comes to know who is on which shard and what each storage holds, by no one node in particular | no model yet | `keep`: a node knows at once who is on its shard, and a node that may leave, which shard has no node and whether there is a coordinator (save for the misjudged moves it models) |
| `Known` | while the coordinator believes a value held, the asker comes to have it, or the coordinator to believe it held no more | `taking` | `integrated`: a shard that waits for a value a believed node holds is not stalled |
| `Settles` | in the end one node holds the coordinator's role | `succession` | `integrated`, `lanes` |
| `Served` | while one node more than there are shards is up, and each shard's weights are in the storage of one of them, every shard comes to have a node on it that has its weights | `storage` (`Live`) | `integrated`, `lanes`: a node assigned to a shard has its weights at once, and `Feasible` counts nodes alone |
| `Ideal` | what the requester may observe | `integrated` (refinement) | nothing |

What a model takes for granted of the layer below is read, not checked, where the model above has nothing the layer below is made of (`integrated` has no datagrams): the table says which sentence it is, so that it is one sentence.

Rules written once (`common/`): `Search.tla`, the search in turn (`taking`, `turns`, `awaiting`); `Take.tla`, the form of `Taken`; more as they are found in two models.

How the models are kept small:

- a model varies one thing: one value or several (`taking`, `turns`), one taker or several, one kind of fault a world; where two things meet, a world of its own;
- no quantities: how many bytes or how long is the mathematical model's and the measurements'; a specification says "once", "at most one", "in the end";
- a rule is in the specification with a broken variant that a named property catches, or it is not a rule yet.

## Layout

One directory a layer, numbered from what is observed down to the datagrams, and in it one directory a model; `common/` is what several models share, `conformance/` what checks the code against a model.

Eleven models:

- `1-observed/ideal/Ideal.tla`: the top-level specification. It says only what the requester of a request may observe: its tokens, in order, each equal to the reference token, and (given a world that stays feasible) all of them. Every specification of the protocol is to refine it.
- `2-decisions/integrated/Integrated.tla`: the protocol, one request as a graph of named values, with faults, the coordinator's two decisions (assign, recompute) and retention, in one model with no exceptions (no time and no messages, only the order of events). It checks safety, liveness under a feasible world and the refinement of `Ideal`; each of its broken variants is caught, the rules that have none are listed, and one property, `NoMove`, does not hold where two nodes of a shard leave one after the other, which is open ([2-decisions/integrated/README.md](2-decisions/integrated/README.md)).
- `2-decisions/lanes/Lanes.tla`: requests at once, what they share: the shards the nodes are on, the coordinator's role, and what every node is told of each lane. A request is admitted into a lane under a new epoch, a node is told each lane as a lattice, and a node leaves its shard only as every lane lets it; it checks that no move loses a lane's farthest KV cache and that every request is done. Each rule has a broken variant that is caught ([2-decisions/lanes/README.md](2-decisions/lanes/README.md)).
- `2-decisions/storage/Storage.tla`: which shards' weights the nodes' storages hold, which `Integrated` and `Lanes` do not model: whether the world is feasible, which node is assigned to a shard nobody serves, and of whom a node pulls the weights it lacks. A coordinator hears every node and a node hears few, so what the coordinator counts it also tells. It checks that every shard comes to be served in a world that stays feasible, with nodes that stop and start again, storages emptied, a node taken as absent by mistake and two coordinators for a while. Each rule has a broken variant that is caught ([2-decisions/storage/README.md](2-decisions/storage/README.md)).
- `2-decisions/keep/Keep.tla`: one request with no value ever said to be gone, which is to replace the half of `Integrated`, `Lanes` and `Sides` that recomputes and retains: a node writes each step of its stage to its log, a node that lost its KV cache replays its own log, a step nobody holds is done as an ordinary step, and a node leaves its shard on the word of a lower id of its shard alone. No messages, no roster. It checks that a node holds every step it passed, that something can be done while the world is feasible and the request not done, that what happens by itself comes to an end, that no node's KV cache goes back for another's sake, and that a move with no fault leaves no shard empty. The rules a model with no messages can tell apart have broken variants that are caught; the ones it cannot are listed ([2-decisions/keep/README.md](2-decisions/keep/README.md)).
- `3-role/succession/Succession.tla`: which node holds the coordinator's role, a device's, which outlives requests. A node that can be spared takes the role over when it hears no coordinator, and a coordinator steps down for one before it in the order (the greatest id first); from any holders, with a network that cuts and heals and nodes that stop, there is in the end one coordinator exactly, once the world stays feasible (a coordinator node and a full set of compute nodes up). Each rule has a broken variant that is caught ([3-role/succession/README.md](3-role/succession/README.md)).
- `3-role/sides/Sides.tla`: two coordinators, which `Integrated` cannot tell apart (its attempt, start, low watermark and completed checkpoint are one for the whole world): a cut parts the nodes into two sides, each with a coordinator and what it is told, joined once they hear one another. It checks that the cut costs each side one new attempt at most and what is told after it heals one more, and that no node drops its KV cache for an attempt started where a shard was out of reach. The rule that keeps the last has a broken variant that is caught ([3-role/sides/README.md](3-role/sides/README.md)).
- `4-exchange/taking/Taking.tla`: how a node takes a value of another, by datagrams, which `Integrated` does not model: one node that lacks a value, the nodes that may hold it, the coordinator's records of them and what it tells; asks and answers are lost or cut off. It checks that a value an up node within reach holds is taken, also while another node answers, says it holds the value and gives nothing of it (the asker holds to no node), and that the coordinator does not go on counting as held a value the asker never gets, given that a cut path heals. Each rule it stands on has a broken variant that is caught ([4-exchange/taking/README.md](4-exchange/taking/README.md)).
- `4-exchange/turns/Turns.tla`: a node that lacks several values at once and asks the same candidates for them, which `Taking` (one value) cannot tell apart: the turn through the candidates and how long a candidate has been passed over are the value's, whether a node answers is the node's. It checks that each value an up node goes on holding is taken whatever else is asked for meanwhile ([4-exchange/turns/README.md](4-exchange/turns/README.md)).
- `4-exchange/awaiting/Awaiting.tla`: how a node takes a value before it is made, on top of the core that `Taking` and `Turns` check: the plan (the layout's makers, only ever refuted, and by nothing older than the question), the list (what the taker awaits of a node, said whole, a later version in the place of the one before) and what a node gives for it (once; again only when what it gave was lost). A first cut, for one value ([4-exchange/awaiting/README.md](4-exchange/awaiting/README.md)).
- `5-evidence/evidence/Evidence.tla`: how datagrams become what a node may believe of another, which every model above takes for granted: one node and one other, datagrams that are lost, late or cut off one way, a node that stops or is in its next life. What a node holds of another stands with the echo of the datagram that carried it and the later stands; a node is taken as absent only asked and not answered for the timeout, with the ask said again when due; one that stopped is taken as absent, and one taken as absent by mistake is heard again, for the asking goes round. A first cut, for one peer ([5-evidence/evidence/README.md](5-evidence/evidence/README.md)).

Around a model, by kind:

- `<layer>/<model>/worlds/`: the configurations the model must pass, one world each. A world is named for its shape (`g2n3`: two stages, three nodes; `g1p2n3`: one stage of two shards) and for what it changes (`g2n2-restart`: one restart); `-live` checks liveness in the same world.
- `<layer>/<model>/broken/`: the model's broken variants, in one module that extends it (`IntegratedBroken.tla`, `SuccessionBroken.tla`, `LanesBroken.tla`, `StorageBroken.tla`, `KeepBroken.tla`, `TakingBroken.tla`, `SidesBroken.tla`, `TurnsBroken.tla`, `AwaitingBroken.tla`, `EvidenceBroken.tla`), and a configuration for each, named for the variant it swaps in (`Op <- Other`) on a world. Each must be caught.

What checks the code against `Integrated`, in `conformance/` ([conformance/README.md](conformance/README.md)):

- `code.tsv`: where each name of `Integrated.tla` is in the code (`tests/spec_names.py` checks it);
- `Trace.tla`, `TraceGen.tla` and `trace.py`: a run's trace, checked against `Integrated`.

## Tools

The tools run on the JVM inside the `oldnet` container (installed by hand, not in the Dockerfile yet):

- Java: `openjdk-21-jre-headless` (apt).
- TLC and SANY: `/opt/tla/tla2tools.jar` (latest release of tlaplus/tlaplus).

`run.sh` runs TLC on one configuration, at low priority on pinned cores, so that it does not disturb timing runs:

```
docker exec -w $PWD oldnet spec/run.sh 2-decisions/integrated/worlds/g2n2
```

It takes the configuration's path from this directory, checks a world on the model and a broken one on the model's broken variants, and pins TLC to the CPUs in `TLC_CPUS` (a `taskset` list; default `8-15,40-47`, one whole CCD; the container must have them), with one worker a CPU. Deadlock checking is off: a state where nothing more happens is legitimate (a finished request, a held role with the faults spent).
