# spec/integrated/

`Integrated.tla` is the integrated model of the protocol: one request, as a graph of named values, with
faults, the client's two decisions and the window of kept values, in one model with no exceptions. Every
bit of a value is fixed by its name, so a value can be taken from anyone who has it, and made again on any
node.

A shard that has lost its state cannot go on by itself: under tensor parallelism its next step needs its
stage's all-reduces, and nobody keeps them for long. So the request is **recomputed**: the client starts a
new attempt, and every node starts again from the attempt's start, the common checkpoint or the empty
state. With one request at a time the stages after the lost shard would wait for it anyway, so the whole
request starts again. Everything else (the window, catching up from a node of the same shard,
checkpoints) makes a recomputation rarer or shorter. A node that follows a new attempt drops its values but
the tokens: every shard's front is at the start then, and each value after it is made again.

## What it models

**Values.** `S(q, i)` is the state of shard `q` after step `i` (`S(q, -1)` is the empty state); a node
holds one state. `Part(q, i)` is shard `q`'s partial sum of step `i`. `Sum(g, i)` is the sum of stage
`g`'s parts: what step `i` hands on, and on the last stage the token `T(i)`. The input of step `i` of
stage `g` is the request (`g = 0, i = 0`), `T(i - 1)` (`g = 0`) or `Sum(g - 1, i)`. With one shard a
stage there is no all-reduce and `Part` never appears. Storage holds checkpoints `<<q, c>>`, which
survive a stop but not a wipe.

**Evidence.** The model's evidence is the world's, stale in the ways the real one is: a node that has
stopped is **believed** to hold what it held until it is judged gone; a node that is up may be judged gone
by mistake and heard again later; a node hears of a new attempt some time after it starts.

**The rules**, each one definition:

| concept | definition |
|---|---|
| a shard's front | the farthest step a believed node of it works from in the attempt; the attempt's start for a shard no believed node serves (`ShardFront`) |
| a shard will make step `i` | its front is before `i` (`WillMake`) |
| the window | the greatest least of the shards' fronts the client told in the attempt: it starts at the attempt's start and does not go back in it when a fault takes a front back (`Window`, `told`). A value of step `i` is kept while `i > Window - K`, on every node, whichever shard it is on now (`InWindow`, `Keeps`) |
| a dead end | no believed node holds the value and the shard that makes it will not make it; stage 0's input of step `i` never is once `T(i - 1)` is collected (`PartDeadEnd`, `SumDeadEnd`, `InputDeadEnd`, `TokenCollected`) |
| a node can go on | it works from before the earliest step its shard must make, it has its state or the attempt's start is in storage, and neither the next step's input nor its sum is at a dead end (`NodeCanGoOn`); a node with no state asks of the start and of the first step from it while it gets its shard's weights |
| a shard is stuck | it must make a step (its stage's output of that step is still to be used, and nobody holds it), believed nodes serve it, all of them follow the attempt, and none of them can go on (`Stuck`) |

**A node** computes a step in two halves when there is an all-reduce (`Half`, `Finish`), follows a greater
attempt by dropping its state and its values but the tokens and taking the attempt's start (`Follow`,
`TakeStart`), takes the whole state of a node of its shard farther on (`CatchUp`), and writes checkpoints to
storage (`Save`). It keeps its values when it leaves its shard: values go only with the window, with a new
attempt, with a fault, or with the request.

**The client** collects tokens (`Tok`), moves the common checkpoint up to a step every shard has in
storage and whose token is collected (`Advance`), assigns a node to a shard no believed node serves
(`Fill`, with the guard `LeaveOK`), and recomputes when a shard is stuck (`Recompute`): from the common
checkpoint if every shard has it in storage, else from the empty state. It tells the nodes the least of the
shards' fronts, and keeps the greatest it told in the attempt (`told`), which is the window. With `ROLE = TRUE` the client is a
role a node takes on (`TakeOver`, `EarlyTakeOver`, `Yield`, `PullReq`).

**Faults**: a stop (`Stop`), the only timeout (`Gone`: a stopped node is judged gone), a restart with an
empty memory on the home shard (`Restart`), a storage wipe (`Wipe`), and a misjudgement (`Hide`: a node
that is up is judged gone, then heard again by `Show`).

## Constants

| constant | meaning |
|---|---|
| `G`, `P`, `N` | stages, shards a stage, nodes (node `n`'s home shard is `n % (G * P)`) |
| `L` | steps (tokens) of the request |
| `K` | the window, in steps |
| `CP` | the steps a checkpoint is taken at |
| `F`, `RS`, `WP`, `HB` | at most so many stops, restarts, wipes and misjudgements |
| `ROLE`, `MJ` | the client a role; at most `MJ` take-overs while a client is there (two clients) |

## Properties

| property | what it says |
|---|---|
| `NoStall` | no end state short of the tokens in a feasible world (one node up a shard, one more for a client that is a role) |
| `Live` | if the world stays feasible from some time on, every token arrives (under `FairSpec`) |
| `AtMostOneRecomputeAfterLastFault` | after the last fault, at most one attempt starts: a fault costs at most one recomputation |
| `NoMove` | leaving a shard never moves the farthest state of a shard whose believed nodes are all up |
| `NothingLeft` | once every token is collected, no node that is up keeps anything of the request |
| `IdealSafe`, `IdealLive` | the refinement of `../ideal/Ideal.tla`, with `delivered <- ct` |

## Configurations

Each `.cfg` is one world. The correct ones check `NoStall`, `AtMostOneRecomputeAfterLastFault`, `NoMove`,
`NothingLeft` and `IdealSafe`; the `-live` ones check `Live` and `IdealLive` under `FairSpec`.

| cfg | world |
|---|---|
| `i-g2n3` | two stages, 3 nodes, 3 steps, window 1, a checkpoint at step 1, one stop, one restart |
| `s-g1p2n3` | one stage of two shards, otherwise as `i-g2n3` |
| `g3n4` | three stages, 4 nodes, otherwise as `i-g2n3` |
| `g2p2n5` | two stages of two shards, 5 nodes, 2 steps, a checkpoint at step 0, one stop, one restart |
| `c-g2n3` | `i-g2n3` with checkpoints at steps 0 and 1: the common checkpoint moves within an attempt |
| `w-g2n3` | `i-g2n3` with one storage wipe |
| `h-g2n3` | `i-g2n3` with one misjudgement |
| `k-g2n3` | `i-g2n3` with 4 steps and a window of 2 |
| `f-g2n4` | two stages, 4 nodes, two stops, one restart |
| `r-g2n4` | two stages, 4 nodes, the client a role, one misjudged take-over, one stop, one restart |

Each rule has a broken variant, swapped in by its `.cfg` (`Op <- Other`), that must be caught:

| cfg | swapped in | what it breaks |
|---|---|---|
| `brk-dead-end-unmade` | `PartDeadEnd <- PartDeadEndIgnoringFront` | a part nobody holds is a dead end even while its shard will make it |
| `brk-window-own-shard` | `Keeps <- KeepsByOwnShard` | a node drops a value once its own shard's front is past it, not every shard's |
| `brk-stuck-unheard` | `Stuck <- StuckCountingUnheard` | a shard counts as stuck while some of its nodes have not heard of the attempt |
| `brk-common-always` | `Recompute <- RecomputeFromCommonAlways` | a new attempt starts from the common checkpoint whether or not every shard has it in storage |
| `brk-follow-keeping` | `Follow <- FollowKeepingState` | a node that hears of a new attempt keeps its state (it drops its values as `Follow` does) |
| `brk-leave` | `LeaveOK <- LeaveUnchecked` | a node leaves its shard without the guard |
| `brk-fill-dropping` | `Fill <- FillDroppingValues` | a node assigned to another shard drops its values, also in the current attempt |
| `brk-window-across-attempts` | `Recompute <- RecomputeKeepingTold` | the window does not start again with a new attempt |
| `brk-drop-no-start` | `DropValues <- DropValuesNoStart` | storage keeps the common checkpoint and later ones, not the attempt's start |
| `brk-yield-never` | `Yield <- YieldNever` | a client never yields |
| `brk-no-gone` | `FairSpecNoGone` | the only timeout never fires |

Catching up has no broken variant: it only saves time. A node that never catches up waits behind its
shard's front, and the shard goes on from the front's nodes; if they are lost, the shard is stuck and
recomputed, as after any fault, and a fault may come before a node has caught up anyway. So no property
here can tell (TLC checks every state of `i-g2n3` with catching up left out and finds no violation). The time it
saves is checked by the simulator: a node restarted beside a node of its shard takes that node's state, and
when that node is killed later the shard goes on with no recomputation (scenario b4; without whole states,
b4o recomputes once).

Dropping a node's values when it follows a new attempt has no broken variant either: keeping them is also
correct (TLC checks `i-g2n3` and `s-g1p2n3` with them kept and finds no violation). Dropping them saves
memory, and states: `i-g2n3` has 69% fewer, `s-g1p2n3` 36%.

## Where its names are in the code

`code.tsv` gives, for every top-level name of `Integrated.tla`, what it is (an action of the protocol, a
definition the protocol draws, the world's, or the spec's own), where the code has it (a file and a
function, one for each participant that draws it: a node's, a coordinator's) and the transition log's
action it writes. `tests/spec_names.py` checks it as part of `tests/check.sh`: every name of the spec is in
the table and nothing else is, and every function it gives is defined where it says. With `--logs` it also
checks that the protocol writes each log action; the transition log takes the spec's names as the protocol
is restructured, and the check then runs with it.

## Checking a trace

`Trace.tla` checks a run against the spec. Its events are the code's transitions (the transition log's
actions, and the faults the simulator writes), and each must be a step `Integrated` allows from the state the
events before it left, or leave that state as it is. The code is finer than `Integrated` in three ways, and
the trace takes each in the one way that keeps `Integrated`'s rules (the module's head says how):

- a node takes a value, a state or a checkpoint at one moment and uses it later: the read is checked when it
  is taken, and the copy counts as there for the node that took it;
- a step has several all-reduces, and the head's across stages: `Part(q, i)` is made with the step's first
  all-reduce, `Sum(g, i)` is what the stage hands on, and to the stage's own nodes any of the step's sums;
- judgements are each observer's: `Integrated`'s `status` follows those that act, the coordinator's of a
  node and a node's of the coordinator.

The code also keeps a prompt's chunks for a window of their own (`chunks_kept`); the trace's window, which
stands for `Integrated`'s, takes it for the chunks.

`trace.py run TRACE` reads a simulation's trace (`simulator --trace`): its head gives the constants (the
layout, the window, the checkpoint steps, each request's steps), and each request is checked with the
faults while it runs. `trace.py check LOG CFG` checks a log of events with a `.cfg`'s constants.
`trace.py gen CFG DEPTH SEED [WANT]` tests the mapping itself: `TraceGen.tla` writes each step of
`Integrated` as the code's events (the values taken before a step, a snapshot before a state is taken, the
judgement that makes a node gone), and TLC's simulation of it gives behaviours, optionally ones that take
the action `WANT`, which `check` must accept; a behaviour with one event changed must be rejected at that
event.

## Running

```
docker exec -w $PWD oldnet ./run.sh <cfg>
```

`run.sh` runs TLC at `nice 19`, pinned to the CPUs in `TLC_CPUS` (a `taskset` list; the container must
have them), with one worker a CPU. Deadlock checking is off: a finished request has no successors.

## Results

TLC with 48 workers (three CCDs). On this version, the correct configurations checked whole find no violation:

| cfg | distinct states | depth | TLC time |
|---|---:|---:|---:|
| `i-g2n3` | 1822258 | 38 | 2 min |
| `s-g1p2n3` | 4457388 | 41 | 6 min |

and each broken variant is caught:

| cfg | caught by | distinct states |
|---|---|---:|
| `brk-dead-end-unmade` | `AtMostOneRecomputeAfterLastFault` | 690 |
| `brk-window-own-shard` | `AtMostOneRecomputeAfterLastFault` | 57412 |
| `brk-stuck-unheard` | `AtMostOneRecomputeAfterLastFault` | 11339 |
| `brk-common-always` | `AtMostOneRecomputeAfterLastFault` | 164217 |
| `brk-follow-keeping` | `AtMostOneRecomputeAfterLastFault` | 19516 |
| `brk-leave` | `NoMove` | 640 |
| `brk-fill-dropping` | `AtMostOneRecomputeAfterLastFault` | 319603 |
| `brk-window-across-attempts` | `AtMostOneRecomputeAfterLastFault` | 58925 |
| `brk-drop-no-start` | `AtMostOneRecomputeAfterLastFault` | 6445420 |
| `brk-yield-never` | `NoStall` | 1405 |
| `brk-no-gone` | `Live` | 13191 |

The other worlds were checked on the version before this one, in which a node kept its values when it followed
a new attempt, the window could go back after a fault, and a collected token stood in for the last stage's sum
of its step. Checked whole, with no violation:

| cfg | distinct states | depth | TLC time |
|---|---:|---:|---:|
| `w-g2n3` | 16315403 | 42 | 6 min |
| `k-g2n3` | 48748903 | 47 | 20 min |
| `i-g2n3-live` | 6441603 | 40 | 33 min |
| `s-g1p2n3-live` | 2575106 | 35 | 12 min |

Stopped at a time cap or when their metadata reached 40 GB, with no violation: every state up to the depth below
was checked (breadth first).

| cfg | distinct states | depth reached | TLC time |
|---|---:|---:|---:|
| `c-g2n3` | 479819027 | 33 | 2 h 28 min |
| `g2p2n5` | 228288698 | 20 | 1 h 48 min |
| `h-g2n3` | 100375694 | 28 | 20 min |
| `g3n4` | 78614566 | 23 | 16 min |

`f-g2n4`, `r-g2n4`, `r-g2n4-live` and `g2p2n5-live` were not run.

A broken recomputation shows as one more recomputation, not as a stall: a shard that cannot have its start
is stuck again, and the client recomputes again (`brk-common-always`).

## What writing it down found

Each fix is a definition, not a case. All but the last were counterexamples of TLC; the last, and the
second half of the fourth, came from reading the code against the model:

1. **An empty shard will make its values.** A shard with no believed node is given one, which works from
   the attempt's start. So whether a shard will make a step is decided by its front, and the front of a
   shard with no node is the attempt's start.
2. **The common checkpoint never passes a token not yet collected.** An attempt from step `c` makes the
   tokens after `c`, and stage 0 takes `T(c)` as its input: every token up to `c` must have been
   delivered (`Advance` needs `c < ct`).
3. **A shard must make a step only while its output is still to be used**: on the last stage, a token not
   yet collected; on any other, a shard of the next stage will make the step. A shard is not "no longer
   needed" because some node of its stage has done the last step.
4. **A collected token is held for good**, as stage 0's input of the next step: the client and the
   requester have it. It does not stand in for the last stage's sum of its step: a shard of the last
   stage that makes the step again needs its stage's sums, which only the window keeps (with one shard a
   stage the two are the same).
5. **Stuck is judged on each node's own working state**: its state, or with none the attempt's start if
   it can have it. "The shard could go on from the start" was a node's property written as a shard's.
6. **The window is measured by the slowest shard**, on every node. Measured by the last stage, it dropped
   values a shard still needed after a recomputation, when another shard of its stage went ahead on values
   kept from the attempt before (`brk-window-own-shard` is the same mistake, measured by the node's own
   shard).
7. **Values are the request's, not a shard's.** A node that leaves its shard (assigned, or for the
   client's role) keeps them; only the window, a new attempt and faults take them away. Dropping them left a value that
   a node had skipped by catching up only on the node that was moved (`brk-fill-dropping`).
8. **"Will make" and the window use the same front.** A node behind its shard's front, or one that has
   not heard of the attempt yet, takes the front's whole state and does not make the steps in between
   again. Counted as making them again, it made a value nobody would use look still needed, and the shard
   that had made it stuck.
9. **The window is what the client told.** A node takes only a greater window than the one it has, so the
   window does not go back in an attempt when a fault takes a shard's front back; it starts again at a new
   attempt. Kept from the attempt before, it is past the new attempt's first steps, and each of their
   values is dropped as soon as it is made (`brk-window-across-attempts`).
