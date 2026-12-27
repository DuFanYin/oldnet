# spec/evidence/node-liveness/

`NodeLiveness.tla` checks how every node comes to take a node that stopped as failed, without each asking it, and never one that is up. How long ago a node was last known to be alive is passed on from node to node. `../peer-records` checks what a node may believe of one it talks to itself.

## The model

One node is looked at (node 0, the subject); the others keep its age: how long ago they know it was alive. Time is in ticks.

- **A meeting** of two nodes is three datagrams: an ask; an answer, which echoes the ask's stamp and carries the age the asked one keeps; a reply, which echoes the answer's stamp and carries the age the asker keeps. So both come to have what the other keeps, each with an echo of its own stamp. What the subject says of itself is 0.
- **What is heard is dated by the hearer's own clock.** An age `a` in a datagram that echoes the hearer's stamp of `t` ticks ago was so no earlier than then, and is kept as `t + a`, or what the node keeps if that is less. However long the datagram was on its way, that is not too young.
- **An age goes into a datagram in whole units** of `AgeUnit` ticks, rounded up.
- **A node that started again** knows no age and says so, and that is not compared.
- **A node judges only while it hears somebody, and not before it did so for `FailureTimeout`** (`hearing_since`): counted from the first word that echoes a stamp of its own since it started, or since more than `MaxSilence` ticks went by without one. A node that hears nobody has every age grow old together: it is the one cut off, not the others that are gone, and once it hears again it hears of some later than of others. Whose word it is does not matter; the requester's counts, who may be the only one left to hear, and has a word with a node every `RequesterTalkTicks` ticks at least (`RequesterTalksTo`). This is asked when a node judges alone: it changes no age, and no other node is told.
- A node takes the subject as failed once it judges and the subject's age is `FailureTimeout`, or it knows of no age.

Two kinds of world. Without the premise a datagram takes any time, any number are lost, and at most `MaxMeetings` meetings go on at once; the subject stops and starts, the others start again. With the premise (`NetworkIsTimely`) each node meets the next in a fixed order each tick, a datagram takes at most `MaxTransit` ticks, and at most `MaxLosses` are lost; the subject begins no meeting, so that what it says comes to the others the later. With it, too, nobody may hear anybody for a while, from the start on or later, for however long (`MaxPartitions`); what was on its way then is lost.

## Properties

| property | what it says |
|---|---|
| `AgeNeverTooYoung` | no node keeps an age less than how long ago the subject last ran |
| `StoppedIsFailed` | once the subject has been stopped for `FailureTimeout`, every node that has heard others for `FailureTimeout` takes it as failed; and, with the premise, every node that could hear somebody, the requester if nobody else, for `FailureTimeout` and the `HearsWithin` ticks until it does: that a node hears nobody is no way out of judging |
| `RunningIsNotFailed` | with the premise, a subject that is up is taken as failed by none |

`AgeNeverTooYoung` needs nothing of the network, and the first half of `StoppedIsFailed` nothing either. `RunningIsNotFailed` stands on the premise and on `FailureTimeout`, which covers how old an age comes to be while a word goes round to all; and, where the nodes may be parted, beside it a time apart of up to `MaxSilence` ticks, too short for a node to take itself as hearing nobody, and the way round once more after it. With a longer one a node counts anew, and `FailureTimeout` need not cover it, however long. How much that is was looked at apart, on three nodes with a datagram that comes within its tick, no stop and no restart (the least `FailureTimeout` with which nothing fails):

| | never parted | parted once, `MaxSilence` 1, 2, 3 |
|---|---:|---:|
| both hear the subject itself | 3 | 5, 6, 7 |
| node 2 hears of it from node 1 alone | 4 | 6, 8, 8 |

So `FailureTimeout` is more than the oldest age there is while nothing happens, `MaxSilence`, and what a word takes to come once the nodes are joined again, together; the last is a tick or two here, more the longer the word's way.

The other half of `StoppedIsFailed` stands on `MaxSilence`: it is no less than the longest time between two words a node hears of those left, the requester alone if it comes to that; else each word is the first again, and the node never judges.

## Results

TLC with 8 workers on 4 cores; every world checked whole, none of its properties violated.

| world | what it is | distinct states | time |
|---|---|---|---|
| `worlds/3-nodes-2-stops-untimely` | three nodes; the subject stops twice, another starts again once; one meeting at a time | 2,762,364 | 19 s |
| `worlds/3-nodes-1-stop-2-meetings-untimely` | the subject stops once; two meetings at a time | 13,906,158 | 3 min 1 s |
| `worlds/3-nodes-none-stops` | the premise, a datagram takes a tick at most; `FailureTimeout = 5` | 2,287,119 | 15 s |
| `worlds/3-nodes-none-stops-1-lost` | the same with a datagram lost; `FailureTimeout = 7` | 15,499,395 | 3 min 30 s |
| `worlds/3-nodes-none-stops-1-pair-blocked` | the same with no path between the subject and node 2, which hears of it from node 1 alone; `FailureTimeout = 9` | 2,147,802 | 14 s |
| `worlds/3-nodes-1-partition` | the premise, a datagram comes within the tick; once nobody hears anybody, for however long; the subject stops, and another starts again; `FailureTimeout = 7`; all three | 1,668,002 | 8 s |
| `worlds/2-nodes-and-requester-1-stop` | two nodes and the requester, who talks to node 1; the subject stops, so that node 1 hears the requester alone; node 1 starts again, and once nobody hears anybody; `FailureTimeout = 7`; all three | 61,875 | 1 s |

Each broken variant, in `broken/NodeLivenessBroken.tla`, swapped in by a configuration of `broken/`, fails the property named:

| configuration | swapped in | result |
|---|---|---|
| `age-rounded-down` | `CarriedAge <- CarriedAgeRoundedDown`: an age goes into a datagram rounded down | `StoppedIsFailed` violated: each meeting of two nodes makes the age younger again, and the stopped one is up for ever |
| `unknown-said-as-now` | `CarriedUnknown <- UnknownCarriedAsNow`: a node that heard nothing since it started says 0 | `StoppedIsFailed` violated: a node that starts again tells the others that the stopped one runs |
| `ages-not-dated` | `DatedBack <- DatedAsNow`: what a datagram says is taken as of now, with no echo | `StoppedIsFailed` violated: an answer the subject gave before it stopped comes late |
| `judges-from-its-start` | `HearingAtStart <- HearingFromItsStart`, `HearingAfterSilence <- HearingStillFromThen`, on `3-nodes-1-partition`: a node judges from its own start on, whether it hears anybody or not | `RunningIsNotFailed` violated: a node that hears nobody takes the others as failed, and they run |
| `judges-from-first-word` | `HearingAfterSilence <- HearingStillFromThen` alone: from the first word it heard on, however long it heard none since | `RunningIsNotFailed` violated: the same |
| `requester-words-do-not-count` | `RequesterCounts <- RequesterDoesNotCount`, on `2-nodes-and-requester-1-stop`: only a node's word is one | `StoppedIsFailed` violated: the one node left never judges, and the stopped one is up for ever |
| `premises/timeout-too-short` | nothing: `3-nodes-none-stops` with `FailureTimeout = 4`. Not a rule but the premise broken | `RunningIsNotFailed` violated: a word goes round no faster |
| `premises/silence-limit-too-short` | nothing: `2-nodes-and-requester-1-stop` with `MaxSilence = 1`, less than the time between two of the requester's words. The premise again | `StoppedIsFailed` violated: each word is the first the node hears, it counts anew, and never judges |
| `premises/silence-limit-too-short-two-left` | the same on `3-nodes-1-partition`: the two nodes left hear one another every other tick | `StoppedIsFailed` violated: the same |
| `premises/timeout-leaves-out-silence-limit` | nothing: `3-nodes-1-partition` with `FailureTimeout = 6`. The premise again | `RunningIsNotFailed` violated: apart for no more than `MaxSilence` ticks, a node goes on counting, and the subject's age comes to `FailureTimeout` before a word of it does |

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh evidence/node-liveness/worlds/3-nodes-2-stops-untimely
```
