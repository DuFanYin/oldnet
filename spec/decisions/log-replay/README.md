# spec/decisions/log-replay/

`LogReplay.tla` checks that no value is lost and that a node leaves its shard safely, with no messages and no time. A node writes to its storage (its log) what it used and made of each step of its stage, and a node that lost its KV cache replays its own log; no value is ever said to be gone, and a step nobody holds is done as an ordinary step. A node leaves its shard on the word of a node of its shard with a lower id, heard since there is a shard for it to go to.

## The model

One request, `G` stages of `P` shards each, `N` nodes. Node `n`'s home shard is `n % (G * P)`, and it is there at the start. The request has `StepCount` steps, of which the first `PromptSteps` are the prompt's. The requester is silent for good: the prompt is in every node's storage, the tokens in the last stage's log.

A step `t` of stage `g` takes an input (stage 0: a chunk of the prompt or token `t - 1`; another stage: the output of stage `g - 1` at `t` and, with more shards than one a stage, the sum of that stage's handoff, added of its shards' partial sums), then waits for the stage's all-reduce. An entry of the log is a step whole: its input and the sum. A node's partial sum of a handoff is kept apart (`handoff_partial_sums`).

| variable | what it is |
|---|---|
| `node_state[n]` | `"running"`, `"off"` (down, may come back) or `"gone"` |
| `current_shard[n]` | the shard it is on |
| `weights_loaded[n]`, `stored_weights[n]`, `request_stored[n]` | its shard's weights are loaded; the shards whose weights its storage holds; the request is in its storage |
| `kv_cache_step[n]` | its KV cache: the last step it has done (-1: none) |
| `awaiting_sum[n]` | `"none"`, or it has the next step's input in hand, has produced its partial sum of the all-reduce and waits for the sum: `"any"` (of who has it, or added of the partial sums), `"parts"` (the partial sums only: a variant's alone, see "Rules with no variant here") |
| `log[n][g]` | its log of stage `g`: the steps it holds whole. It stays when the node leaves the stage |
| `handoff_partial_sums[n]` | the partial sums of handoffs in its storage |
| `move_confirmed_by[n]`, `no_fault_since_word[n]` | the nodes whose word it has that they are on its shard, heard since it may go (the word may be old by the time it goes); no fault since it had the first of them |

Who provides what is taken as given, with no messages: any running node provides what is in its storage, wherever it is now (`LoggedSomewhere`, `HandoffAvailable`), and a node of the stage provides what it has in hand (`InputAvailable`).

| action | what it does |
|---|---|
| `LoadWeights(n)` | a node on a shard loads its weights, of its storage or pulled of one that stores them |
| `BackfillLog(n)` | the next step of its log, of another node that holds it; at any time |
| `Replay(n)` | a step in its log, on its own KV cache, asking nothing of anyone; its partial sum of the handoff is produced again |
| `TakeInput(n)` | a step not in its log: the input of who has it, and its partial sum of the all-reduce produced |
| `FinishStep(n)` | the sum of a node that has it, or added of every shard's partial sum, whichever comes first: the step goes into the log |
| `HearConfirmation(n, m)` | `n` has `m`'s word that it is on `n`'s shard; `m` has a lower id. Only while `n` may find itself paired with a shard (`MayBeMatched`): one has no node, or `n` may still take one so wrongly. When that is over the words are gone. The rule is `../vacant-shards/`'s, where each node has a pair of its own |
| `FillVacantShard(n, q)` | a node that has such a word goes by itself to a shard with no node. Which of several goes to which of several shards is left open: that is `../vacant-shards/`'s, where each node judges by a roster of its own |
| `MisjudgedMove(n)` | the same to a shard that has a node, taken wrongly to have none (at most `MaxMisjudgements` times) |
| `Kill(n)`, `GoDownToRestart(n)`, `Wipe(n)`, `Restart(n)` | at most `MaxKills`, `MaxRestarts`, `MaxWipes`, and `MaxFaults` in all. A node restarts at home with no KV cache; a restart loses the last steps of the log that were not written yet, with the KV cache; a kill or a wipe loses the storage. A fault is only taken while the rest still hold every shard's weights and the request |

### Dropping the request (`WithHeader`)

With `WithHeader` the request's header is in the model, small. A token a node comes to hold, produced or filled into its last stage's log, goes into its header (`header_tokens`, in its storage; a restart takes a token with its step of the log if that was not written, a wipe the header whole), and a node takes the tokens its header lacks of a node whose header has them. The requester may end the request at any time, once (`MaxEnds`), and a node that is running is told it (`has_heard_end`: the lane's last admission row, kept once heard; a wipe takes it). A node drops the request once its own header has every token, or once it was told the end (`MayDropRequest`): it drops its KV cache, its log and its partial sums, and computes the request no more; told the end, it drops its header too, the request itself with it.

| action | what it does |
|---|---|
| `TakeTokens(n)` | the tokens `n`'s header lacks, of running nodes whose headers have them |
| `EndRequest` | the requester ends the request (a step of the world's, as a fault is) |
| `HearEnd(n)` | a running node is told the end (`EndReaches`: at any time after it is said) |
| `DropRequest(n)` | a node that drops the request drops what it computes of it, and, told the end, its header |

Without `WithHeader` (and with `MaxEnds = 0`) these variables keep their first values, and the model is the one without a header.

### A storage too full (`StorageMayBeFull`)

With `StorageMayBeFull` a node's storage may be found too full at any time, whatever fills it, and the node drops its log of a stage it is not on, its partial sums of that stage's handoffs with it, while the request goes on (`MakeRoom(n, g)`; which stage first is left open, so any order is covered). It is the one rule that drops a log before the request is over. It is a step of the world's, not the protocol's: `NoStall` does not count it as something that can be done. Never of the stage the node is on (`MayDropLog`).

Nothing stalls for it. A node that needs step `t` of a stage lacks it either because nobody within reach provided it yet, or because nobody holds it. A node that is on the stage and passed step `t` holds it (`KvCacheWithinLog`: the log of its own stage is not dropped). So if nobody holds it, no node now on the stage has passed it, and they do it as an ordinary step. What is dropped was the copy of a node that is not there to do the step, and nothing is concluded from its being gone.

So what must not happen is a KV cache ahead of the node's own log, and no more: a node may drop its log of the stage it is on too, of a request it holds no KV cache of (`MayDropAnyLogWhileNotComputing`, in the `-any-stage` worlds). It does the steps again, or fills them of the others. That is a request that waits its turn in the node's queue (`../request-queue/`), whose KV cache the node dropped first; here, with one request, it is a node that has not begun. `ProgressMeasureGrows` is not claimed of it: a node that fills again what it dropped could go round for ever, so it is not to fill the log of a request while that waits.

The rules a broken variant swaps out are operators of their own: `LogWithStep`, `HandoffPartialSumsWithStep`, `AwaitedFrom`, `MayBackfillLog`, `MayReplay`, `MayDropLog`, `HasLowerId`, `ReadyToLeave`, `MayDropRequest`, `EndReaches`.

Not modelled: messages (who holds a value provides it at once: `Fetched`, `../../exchange/fetch/`), the roster that says who is where (a node knows at once who is on its shard), more requests than one, a storage too full for the log of the stage a node is on (what a node does then is start no step; that it fits is the plan's), and time. A step here has one all-reduce, and an entry of the log is a step whole: a step's several all-reduces, each value written as it comes, are not here, nor is the head's all-reduce at the last stage (`../../exchange/on-demand-values/`). The worlds with a handoff (two stages of two shards) have no decoded step: both their steps are the prompt's.

## Properties

| property | kind | what it says |
|---|---|---|
| `KvCacheWithinLog` | invariant | a node has done no step further than its log is whole: a node that passed a step holds it |
| `NoStall` | invariant | while the world is feasible (as many nodes as there are shards running, every shard's weights and the request in the storage of one of them) and the request is not done (every token in the last stage's log or the header of a running node, or the request ended), something can be done |
| `ProgressMeasureGrows` | action | every step but a fault, a misjudged move or the requester's end raises a bounded progress measure (dropping a log for want of room too): what happens by itself comes to an end, so with `NoStall` it ends done (and with `NothingKeptOnceOver`, dropped) |
| `NoKvCacheRollback` | action | a node's KV cache goes back only by its own fault or its own move, never by another's, or as it drops the request, the request over for it (its own header has every token, or it was told the end) |
| `NothingKeptOnceOver` | invariant | once the request is complete or ended, while a running node keeps something of it (what it computes of it; once ended its header and the request too), something can be done: with `ProgressMeasureGrows`, in the end no running node keeps anything of it |
| `NoLogDroppedEarly` | action | a node lets a request's log go only once the request is over for it, a fault aside (with `StorageMayBeFull`: its log of the stage it is on) |
| `NoMoveVacatesShard` | action | a move leaves no shard without a node, unless a fault came after the word the node went on |
| `NoMoveEverVacatesShard` | action | the same with no exception: it holds in a world with no fault |

`NoMoveVacatesShard`'s exception is a chain: `n` went on the word of `m`, `m` on the word of `k`, and so on. A fault after any word of the chain excuses the move, also one that came before `n`'s own word: `m` has the word of a lower `k`, `k` is killed, `n` hears `m` now, `m` leaves, and `n` leaves on `m`'s word. That vacates the shard; the shard is filled again like any other, and nothing is lost. With the exception at `n`'s own word alone, `2-stages-6-nodes-moves-only-1-kill` breaks `NoMoveVacatesShard` in exactly that way. The ghost `no_fault_since_word` carries the chain: on hearing `m`, `n` takes `m`'s.

## Worlds

| world | what it is | checks |
|---|---|---|
| `2-stages-3-nodes-1-misjudged` | 2 stages of 1 shard, 3 nodes, 3 steps; no fault, one misjudged move | `KvCacheWithinLog`, `NoStall`, `NoMoveVacatesShard`, `NoKvCacheRollback`, `ProgressMeasureGrows` |
| `2-stages-3-nodes-1-fault` | the same with one fault: a kill, a restart or a wipe | the same |
| `2-stages-3-nodes-2-faults` | the same with a kill, a restart and a wipe, two of them in all | the same |
| `1-stage-of-2-shards-3-nodes-2-faults` | 1 stage of 2 shards (an all-reduce of partial sums), 3 nodes, 2 steps; two faults as above | the same |
| `2-stages-of-2-shards-5-nodes-1-misjudged` | 2 stages of 2 shards (a handoff), 5 nodes, 2 steps of prompt; no fault, one misjudged move | the same |
| `2-stages-of-2-shards-5-nodes-1-fault` | the same with one fault | the same |
| `2-stages-6-nodes-moves-only-3-misjudged` | moves alone: 6 nodes, 3 and 3 on the two shards; no fault, three misjudged moves | `NoMoveEverVacatesShard` |
| `2-stages-6-nodes-moves-only-1-kill` | moves alone, 6 nodes; one kill, two misjudged moves | `NoMoveVacatesShard` |
| `2-stages-3-nodes-header-1-fault` | 2 stages of 1 shard, 3 nodes, 2 steps; one fault, a kill, a restart or a wipe; `WithHeader`, and the requester may end the request at any time | `KvCacheWithinLog`, `NoStall`, `NothingKeptOnceOver`, `NoMoveVacatesShard`, `NoKvCacheRollback`, `ProgressMeasureGrows`, `NoLogDroppedEarly` |
| `2-stages-2-nodes-header-1-fault` | `2-stages-3-nodes-header-1-fault` with no spare node: 2 nodes, one fault, a restart or a wipe | the same |
| `2-stages-3-nodes-header-1-kill` | `2-stages-3-nodes-header-1-fault` with one kill alone, the spare node going to the shard left vacant | the same |
| `2-stages-3-nodes-full-storage` | `2-stages-3-nodes-1-misjudged` with `StorageMayBeFull`: a node that moved drops, at any time, the log it left behind | as `2-stages-3-nodes-1-misjudged`, and `NoLogDroppedEarly` |
| `2-stages-3-nodes-1-fault-full-storage` | `2-stages-3-nodes-1-fault` with `StorageMayBeFull` | the same |
| `2-stages-of-2-shards-5-nodes-full-storage` | `2-stages-of-2-shards-5-nodes-1-misjudged` with `StorageMayBeFull`: the partial sums of a handoff go with the log | the same |
| `2-stages-3-nodes-header-1-kill-full-storage` | `2-stages-3-nodes-header-1-kill` with `StorageMayBeFull` | as `2-stages-3-nodes-header-1-fault` |
| `2-stages-3-nodes-1-fault-full-storage-any-stage` | `2-stages-3-nodes-1-fault-full-storage`, and a node drops its log of any stage of a request it holds no KV cache of (`MayDropLog <- MayDropAnyLogWhileNotComputing`) | `KvCacheWithinLog`, `NoStall`, `NoMoveVacatesShard`, `NoKvCacheRollback` |
| `2-stages-of-2-shards-5-nodes-full-storage-any-stage` | `2-stages-of-2-shards-5-nodes-full-storage`, the same: a handoff's partial sums go with the log | the same |

`2-stages-3-nodes-header-1-fault` asks whether a node lets a request's log go too early (`NoLogDroppedEarly`), and whether it drops everything once the request is complete or ended (`NothingKeptOnceOver`), with an end at any time and a fault. Of the three faults only a kill needs the third node (as many nodes as there are shards must stay running); a restart and a wipe have what they need with two. The two worlds below it in the table have each what its fault needs.

The two `moves-only` worlds have no step (`StepCount = 0`). What moves a node (`HearConfirmation`, `FillVacantShard`, `MisjudgedMove`, and a fault's `Kill`) reads `node_state`, `current_shard`, `move_confirmed_by`, `no_fault_since_word`, `stored_weights`, `request_stored` and the counts, nothing of the request; the request's variables are only written by a move, never read. So the moves of a world with steps are those of the same world without, and a property of the moves alone is checked as well with no step, in far fewer states.

## Broken variants

In `broken/LogReplayBroken.tla` (which extends `LogReplay`), swapped in by a configuration in `broken/` named for it:

| configuration | on | swapped in | result |
|---|---|---|---|
| `drops-step-before-written` | `2-stages-3-nodes-1-misjudged` with no misjudged move | `LogWithStep <- LogWithoutStepBefore`: a step's copy in memory is dropped as the next step comes, before it was written | `NoStall` violated: the one node of the last stage drops token 0 as it produces token 1; nobody holds token 0 and nobody produces it again. `KvCacheWithinLog` is violated before that, as the step is dropped |
| `keeps-last-handoff-only` | `2-stages-of-2-shards-5-nodes-1-misjudged` with no misjudged move | `HandoffPartialSumsWithStep <- LastHandoffPartialSumsOnly`: a node keeps its partial sum of the last handoff it produced only | `NoStall` violated: stage 0 does both steps before stage 1 starts; stage 1 needs the sum of step 0's handoff, whose partial sums nobody keeps, and stage 0 never does step 0 again |
| `leaves-on-any-nodes-word` | `2-stages-3-nodes-1-misjudged` with two misjudged moves | `HasLowerId <- AnyOtherNode`: a node leaves on the word of any node of its shard | `NoMoveVacatesShard` violated: two nodes of a shard each hear the other and both leave |
| `premises/no-move-vacates-shard-despite-kill` | `2-stages-6-nodes-moves-only-1-kill` | nothing: `NoMoveEverVacatesShard`, `NoMoveVacatesShard` with no exception | violated, and the kill is in the counterexample: two nodes hear the lowest of their shard, it is killed, and both leave. Not a broken rule: it shows the exception is needed |
| `drops-request-once-last-token-produced` | `2-stages-2-nodes-header-1-fault` with a wipe alone and no end | `MayDropRequest <- MayDropRequestOnceLastTokenProduced`: a node drops the request once it is told the last token was produced, whether its own header has every token or not | `NoStall` violated, 13 states: both steps done, stage 0's node is told the last token was produced and drops its log; stage 1's one node is wiped, token and log with it; it comes back, and nobody does stage 0's step 0 again |
| `end-told-to-one-node` | `2-stages-2-nodes-header-1-fault` with no fault | `EndReaches <- EndReachesOneNode`: the end is told to one node alone, the one the requester spoke to | `NothingKeptOnceOver` violated, 5 states: node 0 hears the end and drops the request; node 1 never hears it, and keeps the request itself for good |
| `drops-any-log-when-full` | 2 stages of 1 shard, 2 nodes, 2 steps, `StorageMayBeFull`, no fault | `MayDropLog <- MayDropAnyLog`: with no room a node drops any log, of the stage it is on too | `NoStall` violated, 6 states: a node drops a step it has passed; its KV cache is ahead of its log, so it neither replays nor does the step again, and whoever needs the step waits for good |
| `replays-with-anothers-log` | 2 stages of 1 shard, 2 nodes, 2 steps, one restart | `MayReplay <- MayReplayOnlyWhatAnotherHolds`: a node replays a step of its log only with what another node that holds the step provides it | `NoStall` violated, 8 states: the one node of a stage restarts, its log whole and its KV cache empty; nobody else holds its steps, and it never moves again |

### Rules with no variant here

A model with no messages cannot tell these rules apart, because in it the three ways a node comes to a step of its stage that another node has done are one: the sum of that node (`FinishStep` on `LoggedSomewhere`), the step filled into its log (`BackfillLog`), and the input of that node (`InputAvailable` on `LoggedSomewhere`). Break one way and another takes its place. Each variant below was checked and not caught; they are to be matched in a model with messages, where the ways are separate asks of separate nodes and a node may answer one and not the other.

| rule | variant (operator) | worlds (distinct states, no violation) |
|---|---|---|
| both ways to the sum at once | `AwaitedFrom(n) == IF LoggedSomewhere(StageOf(n), kv_cache_step[n] + 1) THEN "any" ELSE "parts"`: a node asks for the sum first; if nobody has it, it waits for the parts alone | 1 stage of 2 shards, 3 nodes, 3 steps, no fault (797); `1-stage-of-2-shards-3-nodes-2-faults` (71,460); `2-stages-of-2-shards-5-nodes-1-fault` (453,521). A node that waits for a part its peer no longer has fills the step from that peer's log |
| the log filled at any time | `MayBackfillLog(n) == awaiting_sum[n] # "none"`: only with the next step's input in hand | `2-stages-3-nodes-2-faults` (280,588). A step in another's log is an input there, and is then the sum on `LoggedSomewhere` |
| the same | `MayBackfillLog(n) == kv_cache_step[n] = -1`: only while the node has no KV cache yet | `2-stages-3-nodes-2-faults` (342,799) |
| leaving waits for nothing | `ReadyToLeave <- ReadyOnceAnotherCaughtUp`: a node leaves only once a lower node of its shard has its log as far as its own | `2-stages-3-nodes-1-fault` (21,390); `2-stages-of-2-shards-5-nodes-1-fault` (226,398); `2-stages-3-nodes-2-faults` (345,301). The one that stays fills its log of the one that would leave, at any time, so the wait comes to an end: it costs time, for nothing |

That a word counts only from the pair on has none here either: `NoMoveVacatesShard` excuses any fault after the word, old or not. Which fault may come between is `../vacant-shards/`'s to say (`NoMoveOnWordBeforeKill`), and its variants are there.

The rule that every node of a shard computes has no variant either: without it no property changes, it only makes the shard go on at once when one of its nodes is lost.

## Results

TLC, breadth first, 4 workers on 2 cores of a busy machine, at most 10 minutes each.

| configuration | distinct states | depth | time |
|---|---:|---:|---:|
| `2-stages-3-nodes-1-misjudged` | 3,086 | 28 | 1 s |
| `2-stages-3-nodes-1-fault` | 28,344 | 35 | 4 s |
| `2-stages-3-nodes-2-faults` | 417,812 | 45 | 34 s |
| `1-stage-of-2-shards-3-nodes-2-faults` | 40,506 | 26 | 6 s |
| `2-stages-of-2-shards-5-nodes-1-misjudged` | 26,982 | 28 | 12 s |
| `2-stages-of-2-shards-5-nodes-1-fault` | 295,154 | 35 | 1 min 6 s |
| `2-stages-6-nodes-moves-only-3-misjudged` | 15,424 | 17 | 3 s |
| `2-stages-6-nodes-moves-only-1-kill` | 58,363 | 18 | 5 s |
| `2-stages-2-nodes-header-1-fault` | 2,714 | 21 | 4 s |
| `2-stages-3-nodes-header-1-fault` | 755,823 | 32 | 2 min 24 s |
| `2-stages-3-nodes-header-1-kill` | 21,812 | 25 | 4 s |
| `2-stages-3-nodes-full-storage` | 4,306 | 29 | 2 s |
| `2-stages-3-nodes-1-fault-full-storage` | 36,088 | 36 | 6 s |
| `2-stages-of-2-shards-5-nodes-full-storage` | 34,494 | 29 | 17 s |
| `2-stages-3-nodes-header-1-kill-full-storage` | 23,892 | 26 | 5 s |
| `2-stages-3-nodes-1-fault-full-storage-any-stage` | 50,948 | 42 | 4 s |
| `2-stages-of-2-shards-5-nodes-full-storage-any-stage` | 39,796 | 29 | 8 s |
| `drops-step-before-written` (broken) | 199 | 14 | |
| `keeps-last-handoff-only` (broken) | 850 | 13 | |
| `leaves-on-any-nodes-word` (broken) | 141 | 6 | |
| `premises/no-move-vacates-shard-despite-kill` | 1,313 | 6 | |
| `drops-request-once-last-token-produced` (broken) | 181 | 13 | |
| `end-told-to-one-node` (broken) | 43 | 6 | |
| `drops-any-log-when-full` (broken) | 17 | 6 | |
| `replays-with-anothers-log` (broken) | 85 | 8 | |

No violation in the worlds; each broken variant is caught on the property its table names. A broken variant's depth is the states of its counterexample; that and its distinct states vary by a few from run to run.

## Running

```
TLC_CPUS=0-7,32-39 spec/run.sh decisions/log-replay/worlds/2-stages-of-2-shards-5-nodes-1-misjudged
TLC_CPUS=0-7,32-39 spec/run.sh decisions/log-replay/broken/keeps-last-handoff-only
```

inside the container, from the repository's root.
