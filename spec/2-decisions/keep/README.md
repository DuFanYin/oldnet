# spec/2-decisions/keep/

`Keep.tla` checks that no value is lost and that a node leaves its shard safely, with no messages and no time. A node writes to its storage (its log) what it used and made of each step of its stage, and a node that lost its KV cache replays its own log; no value is ever said to be gone, and a step nobody holds is done as an ordinary step. A node leaves its shard on the word of a node of its shard with a lower id, however old that word is.

## The model

One request, `G` stages of `P` shards each, `N` nodes. Node `n`'s home shard is `n % (G * P)`, and it is there at the start. The request has `T` steps, of which the first `PR` are the prompt's. The requester is silent for good: the prompt is in every node's storage, the tokens in the last stage's log.

A step `t` of stage `g` takes an input (stage 0: a chunk of the prompt or token `t - 1`; another stage: what stage `g - 1` handed on at `t` and, with more shards than one a stage, the sum of that stage's handoff, added of its shards' parts), then waits for the stage's all-reduce. An entry of the log is a step whole: its input and the sum. A node's part of a handoff is kept apart (`hp`).

| variable | what it is |
|---|---|
| `st[n]` | `"up"`, `"off"` (down, may come back) or `"gone"` |
| `at[n]` | the shard it is on |
| `w[n]`, `wt[n]`, `pr[n]` | its shard's weights are loaded; the shards whose weights its storage holds; the request is in its storage |
| `p[n]` | its KV cache: the last step it has done (-1: none) |
| `in[n]` | `"none"`, or it has the next step's input in hand, has made its part of the all-reduce and waits for the sum: `"any"` (of who has it, or added of the parts), `"parts"` (the parts only: a variant's alone, see "Rules with no variant here") |
| `lg[n][g]` | its log of stage `g`: the steps it holds whole. It stays when the node leaves the stage |
| `hp[n]` | the parts of handoffs in its storage |
| `said[n]`, `ok[n]` | the nodes whose word it has that they are on its shard (the word may be old); no fault since it had the first of them |

Who gives what is taken as given, with no messages: any up node gives what is in its storage, wherever it is now (`Logged`, `Handoff`), and a node of the stage gives what it has in hand (`InputThere`).

| action | what it does |
|---|---|
| `Load(n)` | a node on a shard loads its weights, of its storage or pulled of one that stores them |
| `FillLog(n)` | the next step of its log, of another node that holds it; at any time |
| `Replay(n)` | a step in its log, on its own KV cache, asking nothing of anyone; its part of the handoff is made again |
| `TakeInput(n)` | a step not in its log: the input of who has it, and its part of the all-reduce made |
| `Finish(n)` | the sum of a node that has it, or added of every shard's part, whichever comes first: the step goes into the log |
| `Hear(n, m)` | `n` has `m`'s word that it is on `n`'s shard; `m` has a lower id |
| `Fill(n, q)` | a node that has such a word goes by itself to a shard with no node. Which of several goes to which of several shards is left open: that is `../filling/`'s, where each node judges by a roster of its own |
| `Misjudged(n)` | the same to a shard that has a node, taken wrongly to have none (at most `MIS` times) |
| `Stop(n)`, `Restart(n)`, `Wipe(n)`, `Back(n)` | at most `DN`, `RS`, `WP`, and `FA` in all. A node starts again at home with no KV cache; a restart loses the last steps of the log that were not written yet, with the KV cache; a stop or a wipe loses the storage. A fault is only taken while the rest still hold every shard's weights and the request |

### Letting the request go (`HEAD`)

With `HEAD` the request's head is in the model, small: a token a node comes to hold, made or filled into its last stage's log, goes into its head (`hd`, in its storage; a restart takes a token with its step of the log if that was not written, a wipe the head whole), and a node takes the tokens its head lacks of a node whose head has them. The requester may end the request at any time, once (`ENDS`), and a node that is up is told it (`te`: the lane's last admission row, kept once heard; a wipe takes it). A node lets the request go once its own head has every token, or once it was told the end (`LetsGo`): it drops its KV cache, its log and its parts, and computes the request no more; told the end, it drops its head too, the request itself with it.

| action | what it does |
|---|---|
| `TakeTokens(n)` | the tokens `n`'s head lacks, of up nodes whose heads have them |
| `End` | the requester ends the request (a step of the world's, as a fault is) |
| `HearEnd(n)` | an up node is told the end (`EndHeard`: at any time after it is said) |
| `Drop(n)` | a node that lets the request go drops what it computes of it, and, told the end, its head |

Without `HEAD` (and with `ENDS = 0`) the new variables keep their first values and the model is the one first checked: every world above sets `HEAD = FALSE`.

### A storage too full (`ROOM`)

With `ROOM` a node's storage may be found too full at any time, whatever fills it, and the node lets go of its log of a stage it is not on, its parts of that stage's handoffs with it, while the request goes on (`MakeRoom(n, g)`; which stage first is left open, so any order is covered). It is the one rule that drops a log before the request is over. It is a step of the world's, not the protocol's: `NoStall` does not count it as something that can be done. Never of the stage the node is on (`MayLetGoLog`).

Nothing stalls for it. A node that needs step `t` of a stage lacks it either because nobody within reach gave it yet, or because nobody holds it. A node that is on the stage and passed step `t` holds it (`Kept`: the log of its own stage is not let go of). So if nobody holds it, no node now on the stage has passed it, and they do it as an ordinary step. What is let go of was the copy of a node that is not there to do the step, and nothing is concluded from its being gone.

So what must not happen is a KV cache ahead of the node's own log, and no more: a node may let go of its log of the stage it is on too, of a request it holds no KV cache of (`MayLetGoLogUncomputed`, in the `-uncomputed` worlds). It does the steps again, or fills them of the others. That is a request that waits its turn in the node's queue (`../queue/`), whose KV cache the node let go of first; here, with one request, it is a node that has not begun. `Onward` is not claimed of it: a node that fills again what it let go of could go round for ever, so it is not to fill the log of a request while that waits.

The rules a broken variant swaps out are operators of their own: `Logs`, `Parts`, `Waits`, `MayFill`, `MayReplay`, `MayLetGoLog`, `Lower`, `Ready`, `LetsGo`, `EndHeard`.

Not modelled: messages (who holds a value gives it at once: `Taken`, `../../4-exchange/taking/`), the roster that says who is where (a node knows at once who is on its shard), more requests than one, a storage too full for the log of the stage a node is on (what a node does then is start no step; that it fits is the plan's), and time.

## Properties

| property | kind | what it says |
|---|---|---|
| `Kept` | invariant | a node has done no step further than its log is whole: a node that passed a step holds it |
| `NoStall` | invariant | while the world is feasible (as many nodes as there are shards up, every shard's weights and the request in the storage of one of them) and the request is not done (every token in the last stage's log or the head of an up node, or the request ended), something can be done |
| `Onward` | action | every step but a fault, a misjudged move or the requester's end raises a bounded rank (letting go of a log for want of room too): what happens by itself comes to an end, so with `NoStall` it ends done (and with `LetGo`, let go) |
| `NoneTakenBack` | action | a node's KV cache goes back only by its own fault or its own move, never by another's, or as it lets the request go, the request over for it (its own head has every token, or it was told the end) |
| `LetGo` | invariant | once the request is done or ended, while an up node keeps something of it (what it computes of it; once ended its head and the request too), something can be done: with `Onward`, in the end no up node keeps anything of it |
| `NoneDroppedEarly` | action | a node lets a request's log go only once the request is over for it, a fault aside (with `ROOM`: its log of the stage it is on) |
| `NoneEmptied` | action | a move leaves no shard without a node, unless a fault came after the word the node went on |
| `NoneEmptiedEver` | action | the same with no exception: it holds in a world with no fault |

`NoneEmptied`'s exception is a chain: `n` went on the word of `m`, `m` on the word of `k`, and so on. A fault after any word of the chain excuses the move, also one that came before `n`'s own word: `m` has the word of a lower `k`, `k` stops, `n` hears `m` now, `m` leaves, and `n` leaves on `m`'s word. That empties the shard; the shard is filled again like any other, and nothing is lost. With the exception at `n`'s own word alone, `g2n6-moves-stop` breaks `NoneEmptied` in exactly that way. The ghost `ok` carries the chain: on hearing `m`, `n` takes `m`'s.

## Worlds

| world | what it is | checks |
|---|---|---|
| `g2n3-quiet` | 2 stages of 1 shard, 3 nodes, 3 steps; no fault, one misjudged move | `Kept`, `NoStall`, `NoneEmptied`, `NoneTakenBack`, `Onward` |
| `g2n3-fault` | the same with one fault: a stop, a restart or a wipe | the same |
| `g2n3-faults` | the same with a stop, a restart and a wipe, two of them in all | the same |
| `g1p2n3-faults` | 1 stage of 2 shards (an all-reduce of parts), 3 nodes, 2 steps; two faults as above | the same |
| `g2p2n5-quiet` | 2 stages of 2 shards (a handoff), 5 nodes, 2 steps of prompt; no fault, one misjudged move | the same |
| `g2p2n5-fault` | the same with one fault | the same |
| `g2n6-moves` | moves alone: 6 nodes, 3 and 3 on the two shards; no fault, three misjudged moves | `NoneEmptiedEver` |
| `g2n6-moves-stop` | moves alone, 6 nodes; one stop, two misjudged moves | `NoneEmptied` |
| `g2n3-drop` | 2 stages of 1 shard, 3 nodes, 2 steps; one fault, a stop, a restart or a wipe; `HEAD`, and the requester may end the request at any time | `Kept`, `NoStall`, `LetGo`, `NoneEmptied`, `NoneTakenBack`, `Onward`, `NoneDroppedEarly` |
| `g2n2-drop` | `g2n3-drop` with no spare node: 2 nodes, one fault, a restart or a wipe | the same |
| `g2n3-drop-stop` | `g2n3-drop` with one stop alone, the spare node going to the shard left empty | the same |
| `g2n3-full` | `g2n3-quiet` with `ROOM`: a node that moved lets go, at any time, of the log it left behind | as `g2n3-quiet`, and `NoneDroppedEarly` |
| `g2n3-full-fault` | `g2n3-fault` with `ROOM` | the same |
| `g2p2n5-full` | `g2p2n5-quiet` with `ROOM`: the parts of a handoff go with the log | the same |
| `g2n3-full-drop` | `g2n3-drop-stop` with `ROOM` | as `g2n3-drop` |
| `g2n3-full-fault-uncomputed` | `g2n3-full-fault`, and a node lets go of its log of any stage of a request it holds no KV cache of (`MayLetGoLog <- MayLetGoLogUncomputed`) | `Kept`, `NoStall`, `NoneEmptied`, `NoneTakenBack` |
| `g2p2n5-full-uncomputed` | `g2p2n5-full`, the same: a handoff's parts go with the log | the same |

`g2n3-drop` asks whether a node lets a request's log go too early (`NoneDroppedEarly`), and whether it lets everything go once the request is done or ended (`LetGo`), with the head, an end at any time and a fault. Of the three faults only a stop needs the third node (as many nodes as there are shards must stay up); a restart and a wipe have what they need with two. The two worlds below it have each what its fault needs.

The two `moves` worlds have no step (`T = 0`). What moves a node (`Hear`, `Fill`, `Misjudged`, and a fault's `Stop`) reads `st`, `at`, `said`, `ok`, `wt`, `pr` and the counts, nothing of the request; the request's variables are only written by a move, never read. So the moves of a world with steps are those of the same world without, and a property of the moves alone is checked as well with no step, in far fewer states.

## Broken variants

In `broken/KeepBroken.tla` (which extends `Keep`), swapped in by a configuration in `broken/` named for it:

| configuration | on | swapped in | result |
|---|---|---|---|
| `let-go-unwritten` | `g2n3-quiet` with no misjudged move | `Logs <- LogsLetGo`: a step's copy in memory is let go as the next step comes, before it was written | `NoStall` violated: the one node of the last stage lets token 0 go as it makes token 1; nobody holds token 0 and nobody makes it again. `Kept` is violated before that, as the step is let go |
| `parts-last-only` | `g2p2n5-quiet` with no misjudged move | `Parts <- PartsLastOnly`: a node keeps its part of the last handoff it made only | `NoStall` violated: stage 0 does both steps before stage 1 starts; stage 1 needs the sum of step 0's handoff, whose parts nobody keeps, and stage 0 never does step 0 again |
| `lowest-leaves` | `g2n3-quiet` with two misjudged moves | `Lower <- LowerAny`: a node leaves on the word of any node of its shard | `NoneEmptied` violated: two nodes of a shard each hear the other and both leave |
| `no-exception-stop` | `g2n6-moves-stop` | nothing: `NoneEmptiedEver`, `NoneEmptied` with no exception | violated, and the stop is in the counterexample: two nodes hear the lowest of their shard, it stops, and both leave. Not a broken rule: it shows the exception is needed |
| `drop-when-told` | `g2n2-drop` with a wipe alone and no end | `LetsGo <- LetsGoWhenTold`: a node lets the request go once it is told the last token was made, whether its own head has every token or not | `NoStall` violated, 13 states: both steps done, stage 0's node is told the last token was made and drops its log; stage 1's one node is wiped, token and log with it; it comes back, and nobody does stage 0's step 0 again |
| `end-to-one` | `g2n2-drop` with no fault | `EndHeard <- EndHeardByOne`: the end is told to one node alone, the one the requester spoke to | `LetGo` violated, 5 states: node 0 hears the end and drops the request; node 1 never hears it, and keeps the request itself for good |
| `lets-go-any-log` | 2 stages of 1 shard, 2 nodes, 2 steps, `ROOM`, no fault | `MayLetGoLog <- MayLetGoAnyLog`: with no room a node lets go of any log, of the stage it is on too | `NoStall` violated, 6 states: a node lets go of a step it has passed; its KV cache is ahead of its log, so it neither replays nor does the step again, and whoever needs the step waits for good |
| `replays-of-others` | 2 stages of 1 shard, 2 nodes, 2 steps, one restart | `MayReplay <- MayReplayOfOthers`: a node replays a step of its log only with what another node that holds the step gives it | `NoStall` violated, 8 states: the one node of a stage starts again, its log whole and its KV cache empty; nobody else holds its steps, and it never moves again |

### Rules with no variant here

A model with no messages cannot tell these rules apart, because in it the three ways a node comes to a step of its stage that another node has done are one: the sum of that node (`Finish` on `Logged`), the step filled into its log (`FillLog`), and the input of that node (`InputThere` on `Logged`). Break one way and another takes its place. Each variant below was checked and not caught; they are to be matched in a model with messages, where the ways are separate asks of separate nodes and a node may answer one and not the other.

| rule | variant (operator) | worlds (distinct states, no violation) |
|---|---|---|
| both ways to the sum at once | `Waits(n) == IF Logged(Stage(n), p[n] + 1) THEN "any" ELSE "parts"`: a node asks for the sum first; if nobody has it, it waits for the parts alone | 1 stage of 2 shards, 3 nodes, 3 steps, no fault (1,594); `g1p2n3-faults` (156,142); `g2p2n5-fault` (924,511). A node that waits for a part its peer no longer has fills the step from that peer's log |
| the log filled at any time | `MayFill(n) == in[n] # "none"`: only with the next step's input in hand | `g2n3-faults` (583,169). A step in another's log is an input there, and is then the sum on `Logged` |
| the same | `MayFill(n) == p[n] = -1`: only while the node has no KV cache yet | `g2n3-faults` (727,422) |
| leaving waits for nothing | `Ready <- ReadyBehindNone`: a node leaves only once a lower node of its shard has its log as far as its own | `g2n3-fault` (45,318); `g2p2n5-fault` (470,716); `g2n3-faults` (750,599). The one that stays fills its log of the one that would leave, at any time, so the wait comes to an end: it costs time, for nothing |

The rule that every node of a shard computes has no variant either: without it no property changes, it only makes the shard go on at once when one of its nodes is lost.

## Results

TLC, breadth first, 8 workers on 4 cores of a busy machine, at most 10 minutes each.

| configuration | distinct states | depth | time |
|---|---:|---:|---:|
| `g2n3-quiet` | 5,694 | 29 | 1 s |
| `g2n3-fault` | 58,438 | 36 | 6 s |
| `g2n3-faults` | 890,732 | 46 | 54 s |
| `g1p2n3-faults` | 86,338 | 28 | 7 s |
| `g2p2n5-quiet` | 50,814 | 29 | 15 s |
| `g2p2n5-fault` | 596,344 | 36 | 1 min 29 s |
| `g2n6-moves` | 55,808 | 20 | 3 s |
| `g2n6-moves-stop` | 195,484 | 20 | 9 s |
| `g2n2-drop` | 2,714 | 21 | 1 s |
| `g2n3-drop` | 1,605,536 | 33 | 2 min 21 s |
| `g2n3-drop-stop` | 34,590 | 25 | 5 s |
| `g2n3-full` | 8,134 | 30 | 2 s |
| `g2n3-full-fault` | 73,166 | 37 | 10 s |
| `g2p2n5-full` | 65,838 | 30 | 15 s |
| `g2n3-full-drop` | 36,670 | 26 | 6 s |
| `g2n3-full-fault-uncomputed` | 104,014 | 43 | 10 s |
| `g2p2n5-full-uncomputed` | 76,442 | 30 | 3 s |
| `let-go-unwritten` (broken) | 491 | 14 | |
| `parts-last-only` (broken) | 1,679 | 14 | |
| `lowest-leaves` (broken) | 222 | 6 | |
| `no-exception-stop` | 958 | 8 | |
| `drop-when-told` (broken) | 181 | 13 | |
| `end-to-one` (broken) | 66 | 5 | |
| `lets-go-any-log` (broken) | 27 | 6 | |
| `replays-of-others` (broken) | 90 | 8 | |

No violation in the worlds; each broken variant is caught on the property its table names. A broken variant's depth is the states of its counterexample; that and its distinct states vary by a few from run to run.

## Running

```
TLC_CPUS=0-7,32-39 spec/run.sh 2-decisions/keep/worlds/g2p2n5-quiet
TLC_CPUS=0-7,32-39 spec/run.sh 2-decisions/keep/broken/parts-last-only
```

inside the container, from the repository's root.
