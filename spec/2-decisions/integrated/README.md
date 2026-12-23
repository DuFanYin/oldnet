# spec/2-decisions/integrated/

`Integrated.tla` is the integrated model of the protocol: one request, as a graph of named values, with
faults, the coordinator's two decisions and retention, in one model with no exceptions. Every
bit of a value is fixed by its name, so a value can be taken from anyone who has it, and made again on any
node.

A shard that has lost its KV cache cannot progress by itself: under tensor parallelism its next step needs
its stage's all-reduces, and nobody keeps them for long. So the request is **recomputed**: the coordinator
starts a new attempt, and every node starts again from the attempt's start, the completed checkpoint or the
empty KV cache. So the whole request starts again: with one request at a time the stages after the lost shard
recompute in its shadow; with several at once they take time from the others, never their bits. Everything else (retention, catching up from a node of the same shard,
checkpoints) makes a recomputation rarer or shorter. A node that follows a new attempt drops its values but
the tokens: every shard's progress is at the start then, and each value after it is made again.

## What it models

**Values.** `S(q, i)` is shard `q`'s KV cache after step `i` (`S(q, -1)` is the empty KV cache); a
node holds one KV cache. A step has rounds of all-reduce: `Part(q, i, r)` is shard `q`'s part of round `r` of
step `i`, `Sum(g, i, r)` the sum of stage `g`'s parts. Round 0 is the step's own: a node needs its sum to finish
the step. On a stage before the last, with several shards a stage, round 1 is the handoff: each shard makes its
part at the end of the step, and the next stage adds them. `Handed(g, i)` is the rest of what stage `g` hands
on, which every node of the stage makes. The input of step `i` of stage `g` is the request (`g = 0, i = 0`),
`T(i - 1)` (`g = 0`), or `Handed(g - 1, i)` and, with several shards a stage, `Sum(g - 1, i, 1)`. On the last
stage the sum of round 0 is the token `T(i)`. With one shard a stage there are no parts: a sum is made at the
step. Storage holds checkpoints `<<q, c>>`, which survive a stop but not a wipe.

**Evidence.** The model's evidence is the world's, stale in the ways the real one is: a node that has
stopped is **believed** to hold what it held until it is declared failed; a node that is up may be declared
failed by mistake (misjudged) and heard again later; a node hears of a new attempt some time after it starts.

**The rules**, each one definition:

| concept | definition |
|---|---|
| a shard's progress | the farthest step a believed node of it works from in the attempt; the attempt's start for a shard no believed node serves (`ShardProgress`) |
| a shard is still to come to step `i` | its progress is before `i` (`ToCome`): what a stage still needs of the stage before |
| a node goes on by computing | each value its next step takes of another node is kept, whoever holds it: the step's input (`Input`), and the other shards' parts of its sum. A token is kept until it is collected and held for good after; any other value while its step is in retention (`GoesOn`). So a node that takes only tokens (stage 0, one shard a stage) always goes on; any other, while it works from no more than the retention before the low watermark |
| a shard will make step `i` | a believed node of it that goes on works from before `i`; or none serves it and the attempt's start is before `i` (`WillMake`). Node by node: how far one node has come says nothing of what another holds or is still to make |
| the low watermark | the greatest lowest progress of the shards the coordinator told in the attempt: it starts at the attempt's start and does not go back in it when a fault takes a shard's progress back (`LowWatermark`, `told`). A value of step `i` is kept while `i > LowWatermark - K`, on every node, whichever shard it is on now (`InRetention`, `Retains`). Only a coordinator tells it: while none is up it stays where it was told last (`Tells`) |
| a step in flight | a node computes step `i` only while `i <= LowWatermark + J` (`InFlight`): its memory holds that many steps' values. So without a coordinator the nodes come to a halt `J` steps past the low watermark, until one takes the role over |
| a lost value | no believed node holds the value and it will not be made again, by how it is made: a shard's part, when its shard will not make the step again; what every node of a stage makes, when no shard of the stage will; a sum, when one of its parts is lost. Stage 0's input of step `i` never is once `T(i - 1)` is collected (`PartLost`, `HandedLost`, `SumLost`, `InputLost`, `TokenCollected`) |
| a node can progress | it works from before the earliest step its shard must make, it has its KV cache or the attempt's start is in storage, and neither the next step's input nor its sum is lost (`NodeCanProgress`). The coordinator judges it: it hears every node |
| a shard is stalled | it must make a step (its stage's output of that step is still to be used, and nobody holds it), believed nodes serve it, all of them follow the attempt, and none of them can progress (`Stalled`) |

**A node** computes a step in two halves when there is an all-reduce (`MakePart`, `Finish`), follows a greater
attempt by dropping its KV cache and its values but the tokens and taking the attempt's start (`Follow`,
`TakeStart`), takes the KV cache of a node of its shard farther on (`CatchUp`), and writes checkpoints to
storage (`Save`). It keeps its values when it leaves its shard: values go only with retention, with a new
attempt, with a fault, or with the request.

**The coordinator** collects tokens (`CollectToken`), moves the completed checkpoint up to a step every shard has in
storage and whose token is collected (`Advance`), assigns a node to a shard no believed node serves
(`Assign`, with the guard `LeaveOK`), and recomputes when a shard is stalled (`Recompute`): from the
completed checkpoint if every shard has it in storage, else from the empty KV cache. It tells the nodes the
lowest progress, and keeps the greatest it told in the attempt (`told`), which is the low watermark. Assigning
needs a coordinator that is up (`CoordinatorUp`): shards are the devices'. The completed checkpoint and the
attempt need one that holds the request (`CoordinatorThere`).

With `ROLE = TRUE` the coordinator is a role a node takes on, a device's, which outlives the request (`TakeOver`,
`EarlyTakeOver`, `StepDown`, `PullRequest`). When no coordinator is heard, any node that can be spared takes it
over (`Spare`: its shard keeps a believed node that ranks before it for good, so that the guard lets it go. Of the
nodes that go on, each but the one of the lowest id, while a lower one keeps up with it, a step behind at most; a
node that does not go on, left behind past the retention, for any node that ranks before it); which one,
the other requests on the nodes may decide, so none is put first. The nodes are in one order, the greatest id
first (`Order`), and a coordinator that hears one earlier in it steps down. A coordinator keeps its KV cache
until it may leave its shard (`LeaveKept`, with the guard `LeaveOK`), and has it again if it steps down first.

**Requests at once** share the nodes, their shards and the coordinator's role. Each request is this model, begun
where the requests before it left the nodes (`Init`): the nodes on any shards, and with `ROLE` at most one node
holding the role, which holds no KV cache of the request. A node leaves its shard only as every request it
computes lets it, so each request sees an `Assign`, a `TakeOver` or a `LeaveKept` of its own. What the requests
share is checked in [`../lanes/`](../lanes/README.md).

**Faults**: a stop (`Stop`), the only timeout (`DeclareFailed`: a stopped node is declared failed), a restart with an
empty memory on the home shard (`Restart`), a storage wipe (`Wipe`), and a misjudgement (`Misjudge`: a node
that is up is declared failed, then heard again by `HeardAgain`).

## Constants

| constant | meaning |
|---|---|
| `G`, `P`, `N` | stages, shards a stage, nodes (node `n`'s home shard is `n % (G * P)`) |
| `L` | steps (tokens) of the request |
| `K` | retention, in steps |
| `J` | steps in flight: a node computes no step more than `J` past the low watermark (`L` or more: it never binds) |
| `CP` | the steps a checkpoint is taken at |
| `F`, `RS`, `WP`, `HB` | at most so many stops, restarts, wipes and misjudgements |
| `ROLE`, `MJ` | the coordinator a role; at most `MJ` take-overs while a coordinator is up (two coordinators) |

## Properties

| property | what it says |
|---|---|
| `NoStall` | no end state short of the tokens in a feasible world (one node up a shard, one more for a coordinator that is a role) |
| `Live` | if the world stays feasible from some time on, every token arrives (under `FairSpec`) |
| `AtMostOneRecomputeAfterLastFault` | after the last fault, at most one attempt starts: a fault costs at most one recomputation |
| `NoMove` | leaving a shard never moves the farthest KV cache of a shard whose believed nodes are all up |
| `NothingLeft` | once every token is collected, no node that is up keeps anything of the request |
| `IdealSafe`, `IdealLive` | the refinement of `../../1-observed/ideal/Ideal.tla`, with `delivered <- collected` |

## Configurations

Each configuration in `worlds/` is one world. The safety ones check `NoStall`, `AtMostOneRecomputeAfterLastFault`,
`NoMove`, `NothingLeft` and `IdealSafe`; the `-live` ones check `Live` and `IdealLive` under `FairSpec`, in the
world of the same name.

| world | what it is |
|---|---|
| `g2n3` | two stages, 3 nodes, 3 steps, retention 1, a checkpoint at step 1, one stop, one restart |
| `g1p2n3` | one stage of two shards, otherwise as `g2n3` |
| `g3n4` | three stages, 4 nodes, otherwise as `g2n3` |
| `g2p2n5` | two stages of two shards, 5 nodes, 2 steps, a checkpoint at step 0, one stop, one restart |
| `g2n3-two-checkpoints` | `g2n3` with checkpoints at steps 0 and 1: the completed checkpoint moves within an attempt |
| `g2n3-wipe` | `g2n3` with one storage wipe |
| `g2n3-misjudge` | `g2n3` with one misjudgement |
| `g2n3-retention2` | `g2n3` with 4 steps and a retention of 2 |
| `g2n4-two-stops` | two stages, 4 nodes, two stops, one restart |
| `g2n4-coordinator-role` | two stages, 4 nodes, the coordinator a role, one misjudged take-over, one stop, one restart |
| `g2n4-left-behind` | two stages, 4 nodes, 4 steps, the coordinator a role, one stop, one step in flight, no catching up (`CatchUp <- NoCatchUp`): a node left behind, past the retention, with the fewest nodes up |
| `g1p2n2-two-restarts` | one stage of two shards, 2 nodes, otherwise as `g2n3` but two stops and two restarts: each shard's one node may start again behind the low watermark, past the retention |

`J` is the world's steps in every world but `g2n4-left-behind`: it never binds there.

Each rule has a broken variant, in `broken/IntegratedBroken.tla` (which extends `Integrated`), swapped in on a
world by a configuration in `broken/` named for it (`Op <- Other`); each must be caught:

| configuration | world | swapped in | what it breaks |
|---|---|---|---|
| `part-lost-ignoring-will-make` | `g2n3` | `PartLost <- PartLostIgnoringWillMake` | a part nobody holds is lost even while its shard will make it |
| `retains-by-own-shard` | `g2n3` | `Retains <- RetainsByOwnShard` | a node drops a value once its own shard's progress is past it, not the lowest progress |
| `stalled-counting-unheard` | `g2n3` | `Stalled <- StalledCountingUnheard` | a shard counts as stalled while some of its nodes have not heard of the attempt |
| `recompute-from-completed-always` | `g2n3` | `Recompute <- RecomputeFromCompletedAlways` | a new attempt starts from the completed checkpoint whether or not every shard has it in storage |
| `follow-keeping-cache` | `g2n3` | `Follow <- FollowKeepingCache` | a node that hears of a new attempt keeps its KV cache (it drops its values as `Follow` does) |
| `leave-unchecked` | `g2n3` | `LeaveOK <- LeaveUnchecked` | a node leaves its shard without the guard |
| `assign-dropping-values` | `g2n3` | `Assign <- AssignDroppingValues` | a node assigned to another shard drops its values, also in the current attempt |
| `recompute-keeping-told` | `g2n3` | `Recompute <- RecomputeKeepingTold` | the low watermark does not start again with a new attempt |
| `drop-values-no-start` | `g2n3-two-checkpoints` | `DropValues <- DropValuesNoStart` | storage keeps the completed checkpoint and later ones, not the attempt's start |
| `step-down-never` | `g2n4-coordinator-role` | `StepDown <- StepDownNever` | a coordinator never steps down |
| `spare-only-kept-up` | `g2n4-left-behind` | `Spare <- SpareOnlyKeptUp` | only a node that keeps up behind a lower one can be spared, not one left behind |
| `goes-on-by-input` | `g1p2n2-two-restarts` | `GoesOn <- GoesOnByInput` | a node goes on while its next step's input is kept, whatever became of the other shards' parts the step waits for |
| `fair-spec-no-declare-failed` | `g2n3` | `FairSpecNoDeclareFailed` | the only timeout never fires |
| `retains-no-handoff-part` | `g2p2n5-stop` | `Retains <- RetainsNoHandoffPart` | a node keeps no part of the handoff, as if it held the sum the next stage adds |

Catching up has no broken variant: it only saves time. A node that never catches up waits behind its
shard's progress, and the shard goes on from the nodes there; if they are lost, the shard is stalled and
recomputed, as after any fault, and a fault may come before a node has caught up anyway. So no property
here can tell (TLC checks every state of `g2n3` with catching up left out and finds no violation). The time it
saves is checked by the simulator: a node restarted beside a node of its shard takes that node's KV cache, and
when that node is killed later the shard goes on with no recomputation (scenario b4; without KV caches,
b4o recomputes once).

Dropping a node's values when it follows a new attempt has no broken variant either: keeping them is also
correct (TLC checks `g2n3` and `g1p2n3` with them kept and finds no violation). Dropping them saves
memory, and states: `g2n3` has 69% fewer, `g1p2n3` 36%.

## The code

What checks the code against this model is in [`../../conformance/`](../../conformance/README.md): where each of its
names is in the code, and a run's trace checked against it.

## Running

```
docker exec -w $PWD oldnet spec/run.sh 2-decisions/integrated/worlds/<world>
docker exec -w $PWD oldnet spec/run.sh 2-decisions/integrated/broken/<variant>
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19`, pinned to the CPUs in `TLC_CPUS` (a `taskset`
list; the container must have them), with one worker a CPU. Deadlock checking is off: a finished request has no
successors.

## Results

TLC, breadth first. A request begins with the nodes on any shards and the role held or not (`Init`), so every world has
more starts than it had when a request began with each node on its home shard and no coordinator. With them, 8
workers, no violation:

| world | distinct states | depth | TLC time |
|---|---:|---:|---:|
| `g2n3` | 8448052 | 37 | 7 min 13 s |

and each broken variant is caught, by the property listed (the states found by then depend on the workers' order):

| configuration | caught by | distinct states |
|---|---|---:|
| `part-lost-ignoring-will-make` | `AtMostOneRecomputeAfterLastFault` | 1136 |
| `retains-by-own-shard` | `AtMostOneRecomputeAfterLastFault` | 117082 |
| `retains-no-handoff-part` | `AtMostOneRecomputeAfterLastFault` | 2037698 |
| `stalled-counting-unheard` | `AtMostOneRecomputeAfterLastFault` | 11207 |
| `recompute-from-completed-always` | `AtMostOneRecomputeAfterLastFault` | 751844 |
| `follow-keeping-cache` | `AtMostOneRecomputeAfterLastFault` | 30440 |
| `assign-dropping-values` | `AtMostOneRecomputeAfterLastFault` | 1255595 |
| `recompute-keeping-told` | `AtMostOneRecomputeAfterLastFault` | 59771 |
| `drop-values-no-start` | `AtMostOneRecomputeAfterLastFault` | 55006658 |
| `leave-unchecked` | `NoMove` | 140 |
| `step-down-never` | `NoStall` | 3638 |
| `fair-spec-no-declare-failed` | `Live` | 12149 |

The rest was checked with the starts before. The model changed once since some of these were checked: a stage's hand-on joined its last
all-reduce (the next stage adds the hand-on's partial sums, and each node keeps its part of the sum its stage hands on).
With one shard a stage, or one stage, there are no partial sums to hand on, and the change leaves such a world as it
was: `g2n3` and `g1p2n3`, checked again, have the same states as before, to the state.

After that change, with 8 workers, no violation:

| world | distinct states | depth | TLC time |
|---|---:|---:|---:|
| `g2n3` | 1822258 | 38 | 2 min 34 s |
| `g1p2n3` | 4457388 | 41 | 13 min 27 s |
| `g2p2n5-stop` | 104225056 (not whole) | 18 (not whole) | stopped after 13 h 43 min |

`g2p2n5-stop`, the smallest world with a hand-on of partial sums, is checked to depth 18 only: every behaviour of up to
18 steps, none longer.

Since the coordinator keeps its KV cache until it may leave (`Spare`, `LeaveKept`), `g2n4-coordinator-role` with 8
workers for 1 h: 81.3 million distinct states, to depth 21, 25.9 million still to check when it was stopped; no
violation. The change does not reach a world with no coordinator's role (no node ever holds it there), and of the
broken variants only `step-down-never`, checked again, is of one with it.

Since the steps in flight are in the model (`J`, `InFlight`), only a coordinator that is up tells the low watermark
(`Tells`) and a node left behind can be spared (`Spare`), with 16 workers: `g2n4-left-behind`, whole, no violation
(399167 distinct states, depth 28, 15 s), and `spare-only-kept-up` is caught by `NoStall` (102654 distinct states by
then). A world with no coordinator's role is as it was, `J` its steps: `g2n3`, checked again, has the states it had
after whether a value will be made came to be asked of each node by itself (14849775 distinct of 98586626 generated;
the tables above are of the model before that). `g2n4-coordinator-role`, where the low watermark now stays while no coordinator is
up, was not checked again.

Since a node goes on by what its next step takes of the others (`GoesOn`, `Input`), value by value, with 16 workers,
whole, no violation: `g2n4-left-behind` (296083 distinct states, depth 28, 12 s), `g2n3` (7344565, depth 38, 5 min 27 s),
`g2n3-retention2` (43219218, depth 44, 41 min) and the new `g1p2n2-two-restarts` (671593, depth 42, 21 s);
`goes-on-by-input` is caught by `NoStall` (8820 distinct states by then, depth 13) and `spare-only-kept-up` still is. The
worlds of one shard a stage have fewer states than before (`g2n3` had 14849775), which is what a node of stage 0 left
behind going on, where the request was recomputed before, would give; the states were not compared one by one. A world
of several shards a stage is as it was, the definition saying there what the distance said (`g1p2n3`, `g2p2n5`: not
checked again). `g2n3-wipe`, `g2n3-misjudge` and `g2n3-two-checkpoints` have
not been checked whole since.

On the version before that, with 48 workers (three CCDs), checked whole, no violation; each has one shard a stage, or one
stage, which the change does not reach, and none was checked again:

| world | distinct states | depth | TLC time |
|---|---:|---:|---:|
| `g2n3-wipe` | 4713426 | 41 | 5 min |
| `g2n3-retention2` | 8536084 | 45 | 11 min |
| `g2n3-two-checkpoints` | 161358164 | 44 | 2 h 41 min |
| `g2n3-misjudge` | 78096888 | 52 | 1 h 5 min |
| `g2n3-live` | 1822258 | 38 | 16 min |
| `g1p2n3-live` | 4457388 | 41 | 1 h 15 min |

`g3n4` and `g2p2n5` were checked only on an earlier version of the model, in which a node kept its values when it
followed a new attempt, the low watermark could go back after a fault, and a collected token stood in for the last
stage's sum of its step: breadth first, to depth 23 and 20, with no violation. `g2n4-two-stops`,
`g2n4-coordinator-role`, `g2n4-coordinator-role-live` and `g2p2n5-live` have not been checked whole.

A broken recomputation shows as one more recomputation, not as a stall: a shard that cannot have its start
is stalled again, and the coordinator recomputes again (`recompute-from-completed-always`).

## What writing it down found

Each fix is a definition, not a case. The first eight were counterexamples of TLC; the ninth, and the
second half of the fourth, came from reading the code against the model; the tenth from runs of the simulator:

1. **An empty shard will make its values.** A shard with no believed node is given one, which works from
   the attempt's start. So whether a shard will make a step is decided by its progress, and the progress of
   a shard with no node is the attempt's start.
2. **The completed checkpoint never passes a token not yet collected.** An attempt from step `c` makes the
   tokens after `c`, and stage 0 takes `T(c)` as its input: every token up to `c` must have been
   delivered (`Advance` needs `c < collected`).
3. **A shard must make a step only while its output is still to be used**: on the last stage, a token not
   yet collected; on any other, a shard of the next stage will make the step. A shard is not "no longer
   needed" because some node of its stage has done the last step.
4. **A collected token is held for good**, as stage 0's input of the next step: the coordinator and the
   requester have it. It does not stand in for the last stage's sum of its step: a shard of the last
   stage that makes the step again needs its stage's sums, which only retention keeps (with one shard a
   stage the two are the same).
5. **Stalled is judged on the KV cache each node works from**: its own, or with none the attempt's start if
   it can have it. "The shard could progress from the start" was a node's property written as a shard's.
6. **Retention is measured by the slowest shard**, on every node. Measured by the last stage, it dropped
   values a shard still needed after a recomputation, when another shard of its stage went ahead on values
   kept from the attempt before (`retains-by-own-shard` is the same mistake, measured by the node's own
   shard).
7. **Values are the request's, not a shard's.** A node that leaves its shard (assigned, or for the
   coordinator's role) keeps them; only retention, a new attempt and faults take them away. Dropping them left a value that
   a node had skipped by catching up only on the node that was moved (`assign-dropping-values`).
8. **"Will make" and retention use the same progress.** A node behind its shard's progress, or one that
   has not heard of the attempt yet, takes the KV cache there and does not make the steps in between
   again. Counted as making them again, it made a value nobody would use look still needed, and the shard
   that had made it stalled.
9. **The low watermark is what the coordinator told.** A node takes only a greater one than the one it has,
   so it does not go back in an attempt when a fault takes a shard's progress back; it starts again at a new
   attempt. Kept from the attempt before, it is past the new attempt's first steps, and each of their
   values is dropped as soon as it is made (`recompute-keeping-told`).
10. **A node goes on while what its next step takes of the others is kept**, value by value. Written as a
    distance (it works from no more than the retention before the low watermark), it said the same of every
    node but one that takes only tokens, which are not kept by the retention: such a node, left behind, was
    judged unable to go on while it could, and the request was recomputed for nothing. No property here told
    the two apart (one recomputation after a fault is allowed); runs of the simulator did, on a layout of one
    shard a stage.
