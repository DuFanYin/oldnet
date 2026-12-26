# spec/5-evidence/hearsay/

`Hearsay.tla` checks how every node comes to take a node that stopped as absent, without each asking it, and never one that is up: how long ago a node was last known to be alive, passed on from node to node. `../evidence` checks what a node may believe of one it talks to itself.

## The model

One node is looked at (node 0, the subject); the others keep its age: how long ago they know it was alive. Time is in ticks.

- **A meeting** of two nodes is three datagrams: an ask; an answer, which echoes the ask's stamp and carries the age the asked one keeps; a reply, which echoes the answer's stamp and carries the age the asker keeps. So both come to have what the other keeps, each with an echo of its own stamp. What the subject says of itself is 0.
- **What is heard is dated by the hearer's own clock.** An age `a` in a datagram that echoes the hearer's stamp of `t` ticks ago was so no earlier than then, and is kept as `t + a`, or what the node keeps if that is less. However long the datagram was on its way, that is not too young.
- **An age goes into a datagram in whole units** of `UNIT` ticks, rounded up.
- **A node that started again** knows no age and says so, and that is not compared.
- **A node judges only while it hears somebody, and not before it did so for `F`** (`since`): counted from the first word that echoes a stamp of its own since it started, or since more than `SILENCE` ticks went by without one. A node that hears nobody has every age grow old together: it is the one cut off, not the others that are gone, and once it hears again it hears of some later than of others. Whose word it is does not matter; the requester's counts, who may be the only one left to hear, and has a word with a node every `TALK` ticks at least (`TALKED`). This is asked when a node judges alone: it changes no age, and no other node is told.
- A node takes the subject as absent once it judges and the subject's age is `F`, or it knows of no age.

Two kinds of world. Without the premise a datagram takes any time, any number are lost, and at most `MSGS` meetings go on at once; the subject stops and starts, the others start again. With the premise (`TIMELY`) each node meets the next in a fixed order each tick, a datagram takes at most `D` ticks, and at most `LOSSES` are lost; the subject begins no meeting, so that what it says comes to the others the later. With it, too, nobody may hear anybody for a while, from the start on or later, for however long (`PARTS`); what was on its way then is lost.

## Properties

| property | what it says |
|---|---|
| `NeverYounger` | no node keeps an age less than how long ago the subject last ran |
| `StoppedIsAbsent` | once the subject has been stopped for `F`, every node that has heard others for `F` takes it as absent; and, with the premise, every node that could hear somebody, the requester if nobody else, for `F` and the `W` ticks until it does: that a node hears nobody is no way out of judging |
| `UpIsNotAbsent` | with the premise, a subject that is up is taken as absent by none |

`NeverYounger` needs nothing of the network, and the first half of `StoppedIsAbsent` nothing either. `UpIsNotAbsent` stands on the premise and on `F`, which covers how old an age comes to be while a word goes round to all; and, where the nodes may be parted, beside it a time apart of up to `SILENCE` ticks, too short for a node to take itself as hearing nobody, and the way round once more after it. With a longer one a node counts anew, and `F` need not cover it, however long. How much that is was looked at apart, on three nodes with a datagram that comes within its tick, no stop and no restart (the least `F` with which nothing fails):

| | never parted | parted once, `SILENCE` 1, 2, 3 |
|---|---:|---:|
| both hear the subject itself | 3 | 5, 6, 7 |
| node 2 hears of it from node 1 alone | 4 | 6, 8, 8 |

So `F` is more than the oldest age there is while nothing happens, `SILENCE`, and what a word takes to come once the nodes are joined again, together; the last is a tick or two here, more the longer the word's way.

The other half of `StoppedIsAbsent` stands on `SILENCE`: it is no less than the longest time between two words a node hears of those left, the requester alone if it comes to that; else each word is the first again, and the node never judges.

## Results

TLC with 8 workers on 4 cores; every world checked whole, none of its properties violated.

| world | what it is | distinct states | time |
|---|---|---|---|
| `worlds/n3-stops` | three nodes; the subject stops twice, another starts again once; one meeting at a time | 2,762,364 | 19 s |
| `worlds/n3-stops-two` | the subject stops once; two meetings at a time | 13,906,158 | 3 min 1 s |
| `worlds/n3-up` | the premise, a datagram takes a tick at most; `F = 5` | 2,287,119 | 15 s |
| `worlds/n3-up-loss` | the same with a datagram lost; `F = 7` | 15,499,395 | 3 min 30 s |
| `worlds/n3-up-relay` | the same with no path between the subject and node 2, which hears of it from node 1 alone; `F = 9` | 2,147,802 | 14 s |
| `worlds/n3-parted` | the premise, a datagram comes within the tick; once nobody hears anybody, for however long; the subject stops, and another starts again; `F = 7`; all three | 1,668,002 | 8 s |
| `worlds/n2-requester` | two nodes and the requester, who talks to node 1; the subject stops, so that node 1 hears the requester alone; node 1 starts again, and once nobody hears anybody; `F = 7`; all three | 61,875 | 1 s |

Each broken variant, in `broken/HearsayBroken.tla`, swapped in by a configuration of `broken/`, fails the property named:

| configuration | swapped in | result |
|---|---|---|
| `rounds-down` | `Carried <- CarriedDown`: an age goes into a datagram rounded down | `StoppedIsAbsent` violated: each meeting of two nodes makes the age younger again, and the stopped one is up for ever |
| `unknown-is-now` | `CarriedUnknown <- UnknownIsNow`: a node that heard nothing since it started says 0 | `StoppedIsAbsent` violated: a node that starts again tells the others that the stopped one runs |
| `undated` | `Dated <- DatedNow`: what a datagram says is taken as of now, with no echo | `StoppedIsAbsent` violated: an answer the subject gave before it stopped comes late |
| `from-its-start` | `AtStart <- FromItsStart`, `AfterQuiet <- StillFromThen`, on `n3-parted`: a node judges from its own start on, whether it hears anybody or not | `UpIsNotAbsent` violated: a node that hears nobody takes the others as absent, and they run |
| `from-the-first-word` | `AfterQuiet <- StillFromThen` alone: from the first word it heard on, however long it heard none since | `UpIsNotAbsent` violated: the same |
| `requester-not-heard` | `RequesterHeard <- RequesterNotHeard`, on `n2-requester`: only a node's word is one | `StoppedIsAbsent` violated: the one node left never judges, and the stopped one is up for ever |
| `timeout-too-short` | nothing: `n3-up` with `F = 4`. Not a rule but the premise broken | `UpIsNotAbsent` violated: a word goes round no faster |
| `quiet-too-short` | nothing: `n2-requester` with `SILENCE = 1`, less than the time between two of the requester's words. The premise again | `StoppedIsAbsent` violated: each word is the first the node hears, it counts anew, and never judges |
| `quiet-too-short-two-left` | the same on `n3-parted`: the two nodes left hear one another every other tick | `StoppedIsAbsent` violated: the same |
| `timeout-less-the-quiet` | nothing: `n3-parted` with `F = 6`. The premise again | `UpIsNotAbsent` violated: apart for no more than `SILENCE` ticks, a node goes on counting, and the subject's age comes to `F` before a word of it does |

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 5-evidence/hearsay/worlds/n3-stops
```
