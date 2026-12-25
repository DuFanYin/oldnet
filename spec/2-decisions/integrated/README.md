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
| a shard will make step `i` | a believed node of it works from before `i`; or none serves it and the attempt's start is before `i`: a shard with no node is `Assign`'s, and the node sent there works from the start (`WillMake`). Node by node: how far one node has come says nothing of what another holds or is still to make. Whether a node before `i` can go on is not worked out for it: if it cannot, it lacks a value itself and says so |
| the low watermark | the greatest lowest progress of the shards the coordinator told in the attempt: it starts at the attempt's start and does not go back in it when a fault takes a shard's progress back (`LowWatermark`, `told`). A value of step `i` is kept while `i > LowWatermark - K`, on every node, whichever shard it is on now (`InRetention`, `Retains`). Only a coordinator tells it: while none is up it stays where it was told last (`Tells`) |
| a step in flight | a node computes step `i` only while `i <= LowWatermark + J` (`InFlight`): its memory holds that many steps' values. So without a coordinator the nodes come to a halt `J` steps past the low watermark, until one takes the role over |
| a lost value | no believed node holds the value and it will not be made again, by how it is made: a shard's part, when its shard will not make the step again; what every node of a stage makes, when no shard of the stage will; a sum, when one of its parts is lost. Stage 0's input of step `i` never is once `T(i - 1)` is collected (`PartLost`, `HandedLost`, `SumLost`, `InputLost`, `TokenCollected`) |
| a question and its answers | a node asks the others about what it lacks now; its question is its attempt, its shard and how far it is (`Key`). An answer is what the answerer says of itself when it answers: the shard it serves, how far it is, its attempt, which of the question's values it holds, which checkpoints of the asker's shard it stores, and its life (`AnswerOf`). It stands for its question in its attempt (`AnsOK`); it is void once the asker's question changes, once the answerer is declared failed, or once the asker hears a later life of the answerer (`LaterLife`, `HearLife`). What happens after an answer and is not yet heard is a later fault's |
| a node is stuck | it follows the attempt, and: it does not go on, by its own position and the low watermark it is told, with no answers (`GoesOn`: a node that does not go on does not ask for its next step's values, so only this can say it); or every other believed node and the collector have answered its present question in its attempt (`AllAnswered`), and by its own state as it is and the answers (`AView`) what it does next it cannot do: with no KV cache the start is nowhere to be had; with one, its next step's input or sum is lost (`Stuck`) |
| a shard is stalled | believed nodes serve it, each follows the attempt, and each says it is stuck (`ShardStalled`). The coordinator concludes nothing of what is lost |
| catching up on the last stage | no farther than the tokens collected (`CatchUp`): the token of each step a node skips is the collector's already. So a node of the last stage past a step holds its token until it is collected, and a token held by nobody is one no node of the last stage is past: it will be made, or a node lacks something and says so. Who collects the tokens says nothing of their being lost |
| the start of a new attempt | the completed checkpoint if, by what every believed node answered the coordinator it stores in the attempt, every shard has it in storage; else the empty KV cache (`StorageAnswered`, `NewStart`) |
| leaving a shard | the node holds no KV cache, or a believed node ranks before it by that node's answer to the leaver's present question, of the leaver's attempt, against the leaver's own position as it is (`LeaveOK`, `GoesBy`) |

**A node** computes a step in two halves when there is an all-reduce (`MakePart`, `Finish`), follows a greater
attempt by dropping its KV cache and its values but the tokens and taking the attempt's start (`Follow`,
`TakeStart`), takes the KV cache of a node of its shard farther on (`CatchUp`), and writes checkpoints to
storage (`Save`). It keeps its values when it leaves its shard: values go only with retention, with a new
attempt, with a fault, or with the request.

**The coordinator** collects tokens (`CollectToken`), moves the completed checkpoint up to a step every shard has in
storage and whose token is collected (`Advance`), assigns a node to a shard no believed node serves
(`Assign`, with the guard `LeaveOK`), and recomputes when a shard is stalled
(`Recompute`), once every believed node has answered it what it stores (`SAnswer`): from the completed checkpoint
if, by the answers, every shard has it in storage, else from the empty KV cache. It tells the nodes the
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

**Questions and answers** (`Answer`, `SAnswer`, `HearLife`). An ask carries only its question and goes
void with it, so an ask and its later answer are one action: the answerer answers while the question stands, at a
moment of its own, and the asker keeps the answer, which may be old by the time it is used. A node is asked again
when its answer would differ. The asker hears the answerer's life with the answer; the first word of a later life
is an action of its own, so that an answer of an earlier life stands until then.

**Faults**: a stop (`Stop`), the only timeout (`DeclareFailed`: a stopped node is declared failed), a restart with an
empty memory on the home shard, in a new life (`Restart`), a storage wipe (`Wipe`), and a misjudgement (`Misjudge`: a
node that is up is declared failed, then heard again by `HeardAgain`).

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
| `NoRecomputeWithoutAFault` | with no fault, no attempt starts but the first |
| `NoMove` | leaving a shard never moves the farthest KV cache of the attempt (`ActualProgress`: of a node that follows the attempt, or in storage) of a shard whose believed nodes are all up, but by a later fault: every node the leave went by (`GoesBy`) has stopped since it answered, or has started again since and the leaver has not heard that later life (`LaterFault`) |
| `NothingLeft` | once every token is collected, no node that is up keeps anything of the request |
| `LastStagePastHoldsToken` | a node of the last stage that is up and past a step holds that step's token until it is collected |
| `RecomputeOnlyWhenServed` | a new attempt starts only while every shard has a believed node on it. Checked in the worlds of one fault: a shard with no node is `Assign`'s, and its values are not lost. With two faults a right recomputation of another shard may come while one is empty |
| `IdealSafe`, `IdealLive` | the refinement of `../../1-observed/ideal/Ideal.tla`, with `delivered <- collected` |

## Configurations

Each configuration in `worlds/` is one world; the safety ones check `NoStall`, `LastStagePastHoldsToken`,
`AtMostOneRecomputeAfterLastFault`, `NoRecomputeWithoutAFault`, `NoMove`, `NothingLeft` and `IdealSafe`, and those of
one fault `RecomputeOnlyWhenServed`.

| world | what it is |
|---|---|
| `g2n2` | two stages, 2 nodes, 2 steps, retention 1, no fault |
| `g2n2-stop` | `g2n2` with one stop |
| `g2n2-restart` | `g2n2` with one stop and one restart: an answer of the earlier life stands until the later life is heard |
| `g2n3-spare` | two stages, 3 nodes, 1 step, one stop: a shard that loses its only node is `Assign`'s, and no attempt starts while it has none |
| `g2n2-live` | `g2n2-restart` under `FairSpec`: `Live` and `NoStall` |
| `g2n2-wipe` | `g2n2` with a checkpoint at step 0, one stop, one restart, one wipe: a storage emptied between its answer and the attempt that starts by it counts as after that attempt (`StartGone`) |

Each rule of the answers has a broken variant, in `broken/IntegratedBroken.tla` (which extends `Integrated`), swapped
in on a world by a configuration in `broken/` named for it (`Op <- Other`); each must be caught:

| configuration | world | swapped in | what it breaks |
|---|---|---|---|
| `answer-older-than-question` | `g2n2` | `Question <- QuestionOlder`, `SameQuestion <- SameQuestionOlder`, `Clamp <- ClampNone` | an answer stands while the asker's attempt and shard stay, though it has moved on since it asked |
| `answer-of-earlier-attempt` | `g2n2-restart` | `AnsAttempt <- AnsAttemptAny` | an answer of an earlier attempt is taken as of the asker's |
| `stuck-before-all-answered` | two stages, 3 nodes, 2 steps, no fault | `AllAnswered <- AllAnsweredNever` | stuck is said before every believed node has answered; one with no answer is counted absent |
| `later-life-not-voiding` | `g2n2-restart` | `LaterLife <- LaterLifeNever` | a later life of the answerer heard does not void its answer |
| `catch-up-last-stage-unbounded` | two stages, 3 nodes, 2 steps, one stop | `CatchUp <- CatchUpUnbounded` | a node of the last stage catches up past the tokens collected |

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

TLC, breadth first, 16 workers, each world whole:

| world | result | distinct states | depth | TLC time |
|---|---|---:|---:|---:|
| `g2n2` | no violation | 1256 | 13 | 0 s |
| `g2n2-stop` | no violation | 1777 | 13 | 0 s |
| `g2n2-restart` | no violation | 94805 | 28 | 5 s |
| `g2n3-spare` | no violation | 334312 | 17 | 38 s |
| `g2n2-live` | `Live` holds | 94805 | 28 | 34 s |
| `g2n2-wipe` | no violation | 5139874 | 43 | 13 min 58 s |

Each broken variant is caught, by the property listed (the states found by then depend on the workers' order):

| configuration | caught by | steps | distinct states |
|---|---|---:|---:|
| `answer-older-than-question` | `NoRecomputeWithoutAFault` | 11 | 9561 |
| `answer-of-earlier-attempt` | `AtMostOneRecomputeAfterLastFault` | 16 | 63251 |
| `stuck-before-all-answered` | `NoRecomputeWithoutAFault` | 10 | 216891 |
| `later-life-not-voiding` | `NoMove` | 9 | 5415 |
| `catch-up-last-stage-unbounded` | `LastStagePastHoldsToken` (and `NoStall`, at 12 steps, with the invariant left out) | 6 | 6134 |

Not in `worlds/`, for they take longer: two stages, 3 nodes, 2 steps, one stop (the world of
`catch-up-last-stage-unbounded`, any start), whole, no violation (2455733 distinct states, depth 29, 5 min 24 s); one stage
of two shards, 2 nodes, 3 steps, two stops and two restarts, not whole in 15 min (18.7 million distinct states, no
violation).

## What writing it down found

Each fix is a definition, not a case.

1. **An empty shard will make its values.** A shard with no believed node is given one, which works from
   the attempt's start. So whether a shard will make a step is decided by its progress, and the progress of
   a shard with no node is the attempt's start.
2. **The completed checkpoint never passes a token not yet collected.** An attempt from step `c` makes the
   tokens after `c`, and stage 0 takes `T(c)` as its input: every token up to `c` must have been
   delivered (`Advance` needs `c < collected`).
3. **A collected token is held for good**, as stage 0's input of the next step: the coordinator and the
   requester have it. It does not stand in for the last stage's sum of its step: a shard of the last
   stage that makes the step again needs its stage's sums, which only retention keeps (with one shard a
   stage the two are the same).
4. **Retention is measured by the slowest shard**, on every node. Measured by the last stage, it dropped
   values a shard still needed after a recomputation, when another shard of its stage went ahead on values
   kept from the attempt before.
5. **Values are the request's, not a shard's.** A node that leaves its shard (assigned, or for the
   coordinator's role) keeps them; only retention, a new attempt and faults take them away.
6. **"Will make" and retention use the same progress.** A node behind its shard's progress, or one that
   has not heard of the attempt yet, takes the KV cache there and does not make the steps in between again.
7. **The low watermark is what the coordinator told.** A node takes only a greater one than the one it has,
   so it does not go back in an attempt when a fault takes a shard's progress back; it starts again at a new
   attempt.
8. **A node goes on while what its next step takes of the others is kept**, value by value: written as a
   distance, it judged a node of stage 0 left behind unable to go on while it could.
9. **Who lacks a value says it is lost; the coordinator counts the sentence.** Concluded by the coordinator from
   what each node last said of itself, both ends were old and of different moments: an upstream node's word
   after it dropped a value with a downstream node's word before it made the token gave "this token is to be
   made again, and its input is gone", with no fault. Said by the node that lacks it, its own end is as it is.
10. **Of another node, only what it said, and only an answer to the present question.** Working out from another
    node's step and one's own low watermark whether it can still go on joins two moments that never were; a node
    before the step counts as making it (if it cannot, it lacks a value itself and says so). An answer older than
    the question, of an earlier attempt, or missing (stuck said before every believed node answered) each made a
    recomputation with no fault, or a second one after it.
11. **A later life voids what the earlier said.** A node that answered, stopped and started again before it was
    declared failed still ranked before the asker by its old answer, and the asker left its shard with the
    farthest KV cache. An answer stands until a later life of its answerer is heard; what happens before that is
    heard is a later fault's (`LaterFault`). A KV cache of an earlier attempt is no one's farthest: the node
    holding it drops it as it follows (`ActualProgress`).
12. **A node that does not go on says so itself, with no answers.** It does not ask for its next step's values,
    so it never has answers about them.
13. **A last-stage node catches up no farther than the tokens collected**, so that a last-stage node past a step
    holds its token until it is collected (`LastStagePastHoldsToken`). Then a token held by nobody is one no node
    of the last stage is past: it will be made, or a node lacks something and says so. Without the bound, a node
    that caught up past a token whose holder then stopped left nobody lacking anything, and the request stalled.
14. **The start of a new attempt is taken by the storage the nodes answer**, in the attempt. A storage emptied between
    its answer and the recomputation still costs one more attempt, and no rule can spare it: whoever decides by an
    answer decides a while after it was given. So such a fault counts as after the attempt that starts by the answer
    (`StartGone`), and `AtMostOneRecomputeAfterLastFault` says what it said: one attempt after the last fault. Only an
    answer to the coordinator's question excuses it: a start chosen by an older word does not. (The model keeps an
    answer for the whole attempt; the code asks anew if the stall went away and came back, which is stricter.)
