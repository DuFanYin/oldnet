# spec/decisions/request-queue/

`RequestQueue.tla` checks how a request comes in, waits its turn and ends, with no node in a place of its own. A requester has one request at a time and numbers it itself; the number is the request's name and its place. Each node keeps a header: of every requester the greatest number it heard of, whether it has that request itself, and the tokens made of it; it computes the first of what it has, but for what another node says it holds every token of. The requester counts for itself how many nodes wrote its number.

## The model

There is no time and no messages, only the order of events. To hear is an act (`Hear`): node `n` joins into its header one thing another node says, running and on the same side of a cut. Of a request it may hear the name alone, the request itself coming later (`NameMayComeFirst`). The tokens of a request it has a node asks for by name, of a node that has more (`TakeTokens`; how, is `../../exchange/fetch/`). A token is produced by `NodesPerToken` nodes at once (one a shard of one stage), running, on one side, each computing the request (`ProduceToken`). With `NodesPerToken = 1` a node computes, at each step, what it is to compute then; with `NodesPerToken > 1` each holds a run of its own (the KV cache), and takes up another as a step of its own (`SwitchRun`).

A node's header is in two places: `headers[n]`, what it put in its storage and acts on, and `written_headers[n]`, what is written, which is what it says, gives and is counted for. A kill loses what was put and not written. A number new to a node that came with the request itself may be written first and the request after it (`Write`, `NumbersWrittenFirst`), and a kill may come between the two: the node restarts with the number alone, and says so.

An entry of a header, one of each requester, is its `number`, the `tokens` made of the request, -1 if the request itself is not here, and a ghost, `index`: which of the requester's requests it is.

| rule | operator | what it says |
|---|---|---|
| the number a request takes | `ChosenNumber`, `StartRequest` | one more than the greatest a node reported since the requester had this request, and than any it used |
| ending | `AnnounceNumber`, `EndRequest` | a number a requester says ends whatever it asked for under a smaller one. With no other request to ask for, it says its chosen number with no request behind it, for which it need hear nobody |
| two entries join | `JoinedEntry` | the greater number stands, with the request itself or without: a name heard ends what was before it |
| what is queued | `Queued` | the request itself is here, and its last token not produced |
| what a node is to compute | `ToCompute`, `CompleteElsewhere` | what is queued, but for those a node that is running and heard says it holds every token of |
| which of them | `RequestToCompute`, `FirstOf` | the least number, of the same number the least requester; whether the requester talks is not asked. With none to compute, it keeps the run it holds |
| switching drops the run alone | `HeadersAfterDisplacing` | nothing of the header of the request left goes |
| what a node tells of | `TellableRequests` | every request it has, each in its turn, computed to its last token or not. A number with no request behind it is not in the turn |
| ... and answers | `AnsweredRequests` | to a node that tells of a request: that the requester is at a greater number |
| what number it reports | `GreatestKnownNumber`, `MayReport` | the greatest of its entries and of what others reported to it since it started (in memory alone); to a requester, once it heard one other node |
| accepted, or known to have ended | `HearWrote`, `EnoughWriters` | the requester was told by `RequiredWriters` nodes that they wrote its number, with the request itself if there is one |
| whom it tells | `TalksTo` | one node after another: it turns from one that told it so, and passes over one that does not answer. An empty number goes round among the nodes only to those that have a request of its, so that `RequiredWriters` nodes write it is the requester's own doing |

`NetworkActs` is what the network does by itself: every act but the requester's (`StartRequest`, `EndRequest`, `FallSilent`, `TalkAgain`, `TakeToken`) and the faults. Fairness is one: `WF_vars(NetworkActs)`. **Nothing of the requester's is fair**: it may fall silent at any time. The network's acts are finitely many in any behavior, so it comes to do nothing more (`AtRest`), and `AcceptedIsCompleteOrEnded` and `QueuesDrain` hold if and only if what they ask for holds in every state at rest, which is an invariant and is checked far faster.

### A word heard late (`HearsCompletionLater`)

As it stands so far it is known at once to all that hear a node that it holds every token of a request. That hides a fault: a node must not drop a request it is still to compute for one that is computed already, for it would lose its KV cache and replay it later, for nothing. A node computes the first of its requests that no node it hears says it holds whole. That is a denial, and right after a request came, or right after two nodes hear one another again, it may only not have been heard yet. With `HearsCompletionLater`, to hear it is an act of its own. What each node heard of each other one multiplies the states by ten to forty (19,588 become 185,384 with no fault, 58,764 become 2,070,312 with a cut, on the same constants), so the other worlds leave it out.

The rule: a node leaves a request it is still to compute for one that comes first only once **for the timeout no node that counts was heard to hold that one whole**: since the request itself came to it, or since the last node that held it whole counted no more (it is taken as failed, or says otherwise now). With none in hand that is still to be computed it takes up the first at once.

- `heard_complete[n][m][q]`: what `n` heard `m` say it holds whole. It changes only as `n` hears `m` (`Hear`): a word carries a request's entry and how many tokens its sender has. The request itself is a value and may come later, of a node or of the requester.
- `declared_failed[n][m]`: `n` takes `m` as failed. It comes to be once the two do not hear one another (`DeclareFailed`), and ends with a word of `m` that echoes one of `n`'s; words without an echo may come before it.
- `awaits_timeout[n][q]`: the request is to be computed at `n`, and not for the timeout yet (`TimeoutBegins`, `TimeoutPasses`).
- `held_run[n]` follows after every act from what `n` holds and heard (`ChooseRuns`); a token is produced by one node (`NodesPerToken = 1`).
- **The timeout is not a number.** That it went by is an act, possible only once all that the nodes `n` hears say now came to `n` and none of them is taken as failed (`AllWordsArrived`): the premise is that it is longer than a word takes to come round. A word still on its way as it ends is not seen here; no rule helps against that one.

Not modelled there: a node taken as failed by mistake (that costs one switch, whatever the rule); a token that takes several nodes, whose waits end at different times.

### Not modelled

Shards, stages and where each node is; the logs, replay and the KV cache's content (`LogReplay`); that what was changed last is told first, which only makes it faster; that a node's word on its way is late; a requester whose own numbers go back; a stream of requests without end (`RequestKeepsItsPlace` is what such a stream leans on).

## Properties

| property | kind | what it says |
|---|---|---|
| `AcceptedIsCompleteOrEnded`, `AcceptedCompleteAtRest` | liveness, and its invariant at rest | an accepted request is computed to its last token, written in the storage of a node that is running, or its requester ends it: whether the requester speaks or not |
| `TalkersServedAtRest` | invariant | a requester that goes on talking is told, while there are `RequiredWriters` running nodes; and its request is computed, while there are `NodesPerToken` |
| `QueuesDrain`, `DrainedAtRest` | liveness, invariant | no lane is taken for ever |
| `RequestKeepsItsPlace` | invariant | once a number came to every node, any number a requester takes on hearing a node report is greater: before a request that came to all there is what was there, and of each requester at the most the one request it had taken a number for by then. The premise, where storages are wiped: the first word a node hears after it is not of another that was wiped and heard none since |
| `NoNeedlessSwitch` | action | a node is taken off a request it is still to compute only for another it is to compute |
| `EndedDroppedAtRest` | invariant | at rest no node has a request that some node knows to have ended. That it ended need not come to a node that has nothing of it |
| `NoSwitchToComplete` | action, with `HearsCompletionLater` | no node leaves a request it is to compute for one that a node within its hearing holds whole, before the act and after it: by what is so, not by what the node knows |
| `NoSwitchToSaidComplete` | action, with `HearsCompletionLater` | the narrow one: ... for one that it heard that node say it holds whole, while it takes it as failed |
| `AllAtRest` | invariant | `AcceptedCompleteAtRest`, `DrainedAtRest` and `TalkersServedAtRest` in one, so that whether a state is at rest is asked once |
| `WrittenGrows` | action | what a node has written only grows (unless its storage is wiped) |
| `EndedStays` | action | a requester's number never goes back in a node's storage (unless it is wiped) |
| `NoEndedRequestRevived` | invariant | a node has no request that it wrote had ended |
| `IdealSafe`, `IdealLive` | refinement | of each request, `../../observed/ideal/Ideal.tla`: its requester gets its tokens one after another and no other request's; and every one of them, if it goes on wanting it, says so until it is told, and takes the tokens there are |

## Worlds

"At rest" is the invariants with `WrittenGrows`, `EndedStays`, `NoNeedlessSwitch` and `IdealSafe`; "all" is those, `AcceptedIsCompleteOrEnded`, `QueuesDrain` and `IdealLive`. TLC, breadth first, on 2 threads of a busy machine.

| world | what it is | checks | distinct states | depth | time |
|---|---|---|---:|---:|---:|
| `3-nodes-2-requesters` | 3 nodes, 2 requesters that come at about the same time, each telling its number to a node of its own first; no fault; a name comes with its request itself | at rest | 1,621,521 | 26 | 10 min 29 s |
| `2-nodes-2-requesters-1-wipe` | 2 nodes, 2 requesters, each telling its number to a node of its own first; one storage wiped, so that its node knows no number and none of the requests | at rest | 1,092,809 | 27 | 3 min 4 s |
| `2-nodes-2-requesters-1-kill` | the same; one node is killed for good: the other may have left to it a request it computed | at rest | 1,179,163 | 31 | 3 min 24 s |
| `2-nodes-2-requesters-1-restart` | the same; a node is killed and restarts | at rest | 3,681,780 | 32 | 9 min 33 s |
| `2-nodes-2-requesters-1-cut` | the same; the nodes are parted, a request come in on each side, and joined again | at rest | 300,765 | 25 | 56 s |
| `3-nodes-1-requester-1-kill` | 3 nodes, 1 requester, telling its number to any node; one node is killed for good, it may be one of those that said they wrote it | at rest | 159,366 | 21 | 33 s |
| `3-nodes-1-requester-1-cut` | 3 nodes, 1 requester with a request of two tokens, telling its number to any node, on either side of a cut | all | 121,335 | 19 | 2 min 16 s |
| `3-nodes-1-requester-2-wipes-accepted-by-3` | 3 nodes, 1 requester, telling its number to any node; accepted once 3 nodes wrote it; two storages wiped | at rest but `RequestKeepsItsPlace` | 161,517 | 21 | 41 s |
| `3-nodes-1-requester-2-wipes-accepted-by-2` | the same, accepted once 2 nodes wrote it | at rest but `AcceptedCompleteAtRest`, `RequestKeepsItsPlace` | 121,398 | 19 | 32 s |
| `2-nodes-2-requesters-2-nodes-a-token-1-cut` | 2 nodes, 2 requesters, telling their numbers to either; a token takes both nodes; parted once | all | 344,190 | 29 | 8 min 11 s |
| `2-nodes-2-requesters-2-nodes-a-token-1-restart` | 2 nodes, 2 requesters, each telling its number to a node of its own first; a token takes both nodes; one of them is killed and restarts | at rest | 6,228,066 | 41 | 11 min 44 s |
| `2-nodes-1-requester-2-requests-2-restarts` | 2 nodes, 1 requester with two requests one after the other, telling its numbers to either node; both nodes are killed and restart | at rest | 185,607 | 29 | 19 s |
| `2-nodes-1-requester-2-tokens-2-restarts` | the same with one request of two tokens | all | 30,573 | 23 | 19 s |
| `2-nodes-1-requester-1-wipe` | 2 nodes, 1 requester telling its number to either; one storage wiped | all | 3,024 | 15 | 4 s |
| `2-nodes-1-requester-2-tokens-1-wipe` | the same with two tokens: the node wiped may have fewer of them than the requester took | all | 6,302 | 19 | 6 s |
| `2-nodes-1-requester-2-requests-1-wipe-1-restart` | 2 nodes, 1 requester with two requests, telling its numbers to either node; one storage wiped, and one kill and restart | at rest | 942,794 | 32 | 1 min 23 s |
| `2-nodes-2-requesters-2-nodes-a-token-accepted-by-1` | 2 nodes, 2 requesters, each telling its number to a node of its own first; a token takes both nodes, and a request is accepted once one node wrote it: the other comes to have it of that one | at rest | 13,456 | 26 | 4 s |
| `2-nodes-2-requesters-2-requests-each` | 2 nodes, 2 requesters with two requests each, each telling its numbers to a node of its own first: one may take a number and tell it long after; no requester takes its tokens, and it ends a request by its next | at rest | 489,272 | 23 | 1 min 55 s |

With `HearsCompletionLater`: two requesters of one request each, a request of one token, numbers up to 2, no requester taking its tokens. Where there are many states a world has two configurations: `<world>` checks the acts (`NoSwitchToComplete`, `NoSwitchToSaidComplete`, `NoNeedlessSwitch`), `<world>-at-rest` the states at rest (`AllAtRest`, `RequestKeepsItsPlace`). The wait costs none of the properties.

| world | what it is | distinct states | depth | |
|---|---|---:|---:|---|
| `2-nodes-2-requesters-delayed` | two nodes, no fault | 185,384 | 22 | whole |
| `2-nodes-2-requesters-delayed-1-cut`, `-at-rest` | the nodes are parted once and joined again | 2,070,312 | 26 | whole |
| `2-nodes-2-requesters-delayed-1-wipe`, `-at-rest` | one storage wiped | 1,831,264 | 27 | whole |
| `2-nodes-2-requesters-delayed-1-kill`, `-at-rest` | node 0 is killed for good | 1,557,120 | 27 | whole |
| `2-nodes-2-requesters-delayed-1-restart` | node 0 is killed and restarts: the acts | 1,646,747 | | **not whole**: stopped at ten minutes on two CPUs, none against a property (5,612,368 states, 19 deep, on more of them, when this was a model of its own) |
| `2-nodes-2-requesters-delayed-1-restart-at-rest` | the same: at rest | 1,453,902 | | **not whole**: the same (4,183,699, 18 deep) |

`3-nodes-2-requesters` takes a name with its request itself (`NameMayComeFirst = FALSE`): with a name apart from its request it was not checked whole in 20 minutes (2,856,589 distinct states, none against a property). A name heard apart from its request is the worlds' of two nodes.

Three nodes and two requesters with a fault were not checked whole even so, and with numbers up to 3 (each requester takes one and ends it), each stopped at 30 minutes, none against a property: `3-nodes-2-requesters-1-wipe`, one storage wiped, 3,938,872 distinct states; `3-nodes-2-requesters-1-kill`, node 2, which no requester tells its number to, killed for good, 6,327,340. Where what each brings is checked whole:

| not checked whole | what it brings | checked whole in |
|---|---|---|
| `3-nodes-2-requesters-1-wipe` | a node wiped, with two requesters: it knows no number and none of the requests, and reports once it heard another | `2-nodes-2-requesters-1-wipe` (two requesters), `3-nodes-1-requester-2-wipes-accepted-by-3`, `3-nodes-1-requester-2-wipes-accepted-by-2` (three nodes, two wiped); the broken variants `reports-before-hearing-a-node`, `reports-own-entries-only` are caught on it |
| `3-nodes-2-requesters-1-kill` | a node no requester tells its number to is killed for good, having computed a request it heard of from the others | `3-nodes-1-requester-1-kill`: its requester tells any node, so in some behaviors never node 0, the one that is killed, which computes the request it heard of from the others; with two requesters, `2-nodes-2-requesters-1-kill` |
| three nodes, two requesters: a restart, a cut, a cut with a token of two nodes (not run whole) | | `2-nodes-2-requesters-1-restart`, `2-nodes-2-requesters-2-nodes-a-token-1-restart`, `2-nodes-1-requester-2-requests-2-restarts`; `2-nodes-2-requesters-1-cut`, `3-nodes-1-requester-1-cut`; `2-nodes-2-requesters-2-nodes-a-token-1-cut` |

The broken variants on `3-nodes-2-requesters` take a name apart from its request; `3-nodes-2-requesters-1-wipe` in the table of broken variants is `3-nodes-2-requesters` so, with one storage wiped.

`premises/3-nodes-1-requester-2-wipes-accepted-by-2-too-few` is `3-nodes-1-requester-2-wipes-accepted-by-2` asked for `AcceptedCompleteAtRest`, which is to fail (and does, in 12 states): the two nodes that told the requester are wiped before the third heard of the request. `RequiredWriters` nodes stand for `RequiredWriters - 1` storages wiped, not more. The request is lost only until its requester says it again (`TalkersServedAtRest`, which holds there).

## Broken variants

In `broken/RequestQueueBroken.tla`, swapped in by a configuration of `broken/` named for it.

| configuration | on | swapped in | fails |
|---|---|---|---|
| `computes-latest-request-first` | `3-nodes-2-requesters` | `RequestToCompute <- LatestRequestFirst`: the greatest request a node has takes the lane | `AcceptedCompleteAtRest`, 16 states |
| `computes-latest-request-first-for-requester` | `2-nodes-2-requesters-2-nodes-a-token-1-cut` | `RequestToCompute <- LatestRequestFirst`: the same, as its requester sees it | `IdealLive`, 20 states |
| `skips-requests-before-a-complete-one` | `3-nodes-2-requesters` | `HeadersAfterChange <- DropBeforeComplete`: a node takes every request before one it has computed as passed | `AcceptedCompleteAtRest`, 15 states |
| `finishes-held-run-first` | `2-nodes-2-requesters-2-nodes-a-token-1-cut` | `RequestToCompute <- HeldRunFirst`: the run a node holds is computed to its last token before it takes up another | `AcceptedCompleteAtRest`, 13 states |
| `computes-first-though-complete-elsewhere` | `3-nodes-2-requesters` | `RequestToCompute <- FirstQueuedThoughCompleteElsewhere`: a node computes the first of its queue, whoever says it holds every token of it | `NoNeedlessSwitch`, 8 states |
| `ties-broken-by-node` | `2-nodes-2-requesters-2-nodes-a-token-1-cut` | `RequestToCompute <- TiesBrokenByNodeId`: of the same number, a node of an odd id takes the greater requester first | `AcceptedCompleteAtRest`, 13 states |
| `switching-drops-header` | `2-nodes-2-requesters-2-nodes-a-token-1-cut` | `HeadersAfterDisplacing <- DisplacedIsDropped`: a node that takes up another request drops the header of the one it computed | `AcceptedCompleteAtRest`, 16 states |
| `skips-silent-requesters` | `3-nodes-2-requesters` | `RequestToCompute <- FirstOfTalkingRequesters`: a request is computed only while its requester talks | `AcceptedCompleteAtRest`, 8 states |
| `queues-name-without-request` | `3-nodes-2-requesters` | `Queued <- QueuedByNameAlone`: a name is queued without the request itself | `DrainedAtRest`, 7 states |
| `heard-entry-overwrites` | `3-nodes-2-requesters` | `JoinedEntry <- HeardEntryReplaces`: a node that hears another takes what that one says in the place of its own | `WrittenGrows`, 5 states |
| `header-in-memory-only` | `2-nodes-1-requester-2-requests-2-restarts` | `HeadersAfterRestart <- NothingAfterRestart`: the header is in memory alone | `AcceptedCompleteAtRest`, 15 states |
| `ended-numbers-in-memory-only` | `2-nodes-1-requester-2-requests-2-restarts` | `HeadersAfterRestart <- EndedNumbersLostOnRestart`: a number with no request behind it is in memory alone | `EndedStays`, 6 states |
| `forgets-ended-numbers` | `3-nodes-2-requesters` | `HeadersAfterChange <- ForgetsEndedNumbers`: a node keeps nothing of a requester whose request it has not | `NoEndedRequestRevived`, 10 states |
| `greater-number-not-answered` | `2-nodes-2-requesters-2-nodes-a-token-1-restart` | `AnsweredRequests <- AnswersNothing`: a node that knows a greater number does not say so to one that has a request of a smaller | `DrainedAtRest`, 19 states |
| `tells-of-queued-requests-only` | `3-nodes-2-requesters` | `TellableRequests <- TellsQueuedOnly`: a node does not tell of a request it has computed to its last token | `EndedDroppedAtRest`, 12 states |
| `tells-same-request-always` | `2-nodes-2-requesters-2-nodes-a-token-accepted-by-1` | `TellableRequests <- TellsFirstOnly`: a node tells of the first request it has, always the same one | `AcceptedCompleteAtRest`, 12 states |
| `counts-unwritten` | `2-nodes-1-requester-2-requests-2-restarts` | `SaidHeaders <- SaysUnwritten`: a node says and is counted for what it put, written or not | `AcceptedCompleteAtRest`, 13 states |
| `tells-number-to-one-node` | `2-nodes-1-requester-1-wipe` | `TalksTo <- TalksToOneNode`: a requester tells its number to the first node that answers, and to no other | `TalkersServedAtRest`, 10 states |
| `accepted-by-one-node` | `2-nodes-1-requester-1-wipe` | `EnoughWriters <- OneWriterIsEnough`: one node that wrote a request is enough | `AcceptedCompleteAtRest`, 7 states |
| `accepted-by-one-node-1-kill` | `3-nodes-1-requester-1-kill` | `EnoughWriters <- OneWriterIsEnough`: the same, with a node that is killed for good | `AcceptedCompleteAtRest`, 8 states |
| `accepted-by-one-fewer` | `3-nodes-1-requester-2-wipes-accepted-by-3` | `EnoughWriters <- OneWriterFewerIsEnough`: one fewer than RequiredWriters is enough | `AcceptedCompleteAtRest`, 11 states |
| `accepted-request-never-taken-again` | `3-nodes-1-requester-2-wipes-accepted-by-2` | `Admits <- AdmitsUnlessAccepted`: a request once accepted is not taken again | `TalkersServedAtRest`, 12 states |
| `number-not-raised` | `3-nodes-2-requesters` | `ChosenNumber <- ChosenNumberNotRaised`: a request takes the greatest number reported, not one more | `RequestKeepsItsPlace`, 6 states |
| `number-ignores-reports` | `3-nodes-2-requesters` | `ChosenNumber <- ChosenNumberByOwnAlone`: a requester takes one more than the numbers it used, whatever is reported | `RequestKeepsItsPlace`, 6 states |
| `number-ignores-used-ones` | `2-nodes-1-requester-2-requests-2-restarts` | `ChosenNumber <- ChosenNumberByReportAlone`: a requester takes one more than what is reported, whatever it used | `IdealSafe`, 8 states |
| `reports-before-hearing-a-node` | `3-nodes-2-requesters-1-wipe` | `MayReport <- AlwaysReports`: a node reports a number with no other node heard | `RequestKeepsItsPlace`, 7 states |
| `reports-own-entries-only` | `3-nodes-2-requesters-1-wipe` | `GreatestKnownNumber <- KnownNumberOfOwnEntries`: a node reports the greatest number of its entries, not what others reported to it | `RequestKeepsItsPlace`, 8 states |
| `switches-at-once` | `2-nodes-2-requesters-delayed` | `TimeoutBegins <- TimeoutNeverBegins`: a node takes up the first at once | `NoSwitchToComplete`, 9 states: node 0 computed the request; the requester gives it to node 1, which computes another and did not hear node 0 say so yet |
| `switches-at-once-1-cut` | `2-nodes-2-requesters-delayed-1-cut` | the same | `NoSwitchToSaidComplete`, 13 states: joined again, node 1 hears node 0 say so and takes it as failed still, and then the request itself comes |
| `counts-words-of-failed-nodes` | `2-nodes-2-requesters-delayed` | in the place of the wait: what a node said since it is taken as failed counts, and who tells of a request tells whom it knows to hold it whole | `NoSwitchToComplete`, 9 states: it is the requester that gives the request itself, and it knows of no such node |
| `timeout-not-begun-again` | three nodes, from `InitBeforeLoss` | `TimeoutBegins <- TimeoutBeginsOnlyAsItCame`: the timeout begins as the request comes, and not again when the last node that held it whole counts no more | `NoSwitchToComplete`, 4 states: that node was wiped and says so, another holds it whole and was not heard yet |
| `premises/timeout-shorter-than-a-word` | `2-nodes-2-requesters-delayed` | `TimeoutElapsed <- TimeoutElapsedAtOnce`: the timeout is shorter than a word takes | `NoSwitchToComplete`, 9 states |

`timeout-not-begun-again` takes three nodes and a storage wiped, and starts from `InitBeforeLoss` (nodes 0 and 1 hold a request whole, node 2 has it since long, heard so of node 0 alone and computes another). Two configurations break no rule and go with it: `apart/comes-to-state-before-loss` shows that the model comes to that state (`NotBeforeLoss` violated, 15 states); `apart/from-state-before-loss` checks the rule itself from there: **not whole**, stopped at ten minutes on two CPUs with 1,545,877 distinct states, none against `NoSwitchToComplete` (3,251,976, 12 deep, on more of them, when this was a model of its own).

## Running

```
docker exec -w $PWD oldnet spec/run.sh decisions/request-queue/worlds/2-nodes-1-requester-1-wipe -lncheck final
docker exec -w $PWD oldnet spec/run.sh decisions/request-queue/broken/greater-number-not-answered
```
