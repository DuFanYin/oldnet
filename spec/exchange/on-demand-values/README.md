# spec/exchange/on-demand-values/

`OnDemandValues.tla` checks how a node takes a value that is made only when it is asked for: the head's partial sum, which a node of another stage makes from what the last stage hands on. `../fetch` has a value in the memory of the node that gives it, `../storage-reads` one in its storage. Here the producer needs something first, and who asks for the value is who has it: the fetcher waits at the producer, and the producer waits for the fetcher. The rules are told at the head of the module.

## Properties

| property | what it says |
|---|---|
| `Fetched` | a fetcher that stays at the step has the value in the end, while a producer goes on that can make it and gives it |
| `MadeOnce` | the value is made once for each fetcher at most, and once more for each fault: a fetcher told that a producer is making it asks no other. Not claimed where a producer withholds the value |
| `NoNeedlessMove` | no fetcher moves on from a producer that would give it the value, but where two datagrams were lost |
| `NoNeedlessAsk` | no producer asks for the input a node that lacks it, while the one that asked it last for the value has the input and answers |

## Worlds

TLC with 8 workers on 4 cores. Every world checks `TypeOK` and `Fetched`, and all but `asks-early` the three others. Over the worlds every action is taken. In each, any of the producers may be one that cannot make the value yet, or ever, and a fetcher may ask before it has the input.

| world | what it is | distinct states | depth | time |
|---|---|---:|---:|---:|
| `2-producers-1-fetcher` | no fault | 885 | 26 | 1 s |
| `2-producers-1-fetcher-1-stop-1-lost` | one node stops, one datagram is lost | 260,330 | 51 | 24 s |
| `2-producers-1-fetcher-1-restart-1-lost` | one node starts again (or goes to another shard, or takes up another request), one datagram is lost | 1,199,736 | 53 | 1 min 36 s |
| `2-producers-1-fetcher-1-withholds-1-lost` | one producer comes to withhold the value: it says that it sends it and nothing gets through; one datagram is lost | 372,461 | 67 | 26 s |
| `2-producers-1-fetcher-2-lost` | two datagrams are lost | 1,036,226 | 54 | 1 min 15 s |
| `2-producers-1-fetcher-1-lost-asks-early` | the fetcher asks again whether an answer had the time to come or not; one datagram is lost | 2,742,015 | 45 | 12 min 6 s, beside another run |
| `1-producer-2-fetchers-1-stop-1-lost` | two fetchers, one node stops, one datagram is lost | 1,414,173 | 41 | 3 min 44 s |
| `1-producer-2-fetchers-1-restart` | two fetchers, one node starts again | 1,239,963 | 42 | 6 min 8 s, beside another run |
| `2-producers-2-fetchers` | two producers and two fetchers, no fault | 488,335 | 47 | 2 min 24 s, beside another run |

## Broken variants

In `broken/OnDemandValuesBroken.tla`, each swapped in by a configuration of `broken/`, or of `premises/` where it is a premise that does not hold.

| configuration | what is changed | fails |
|---|---|---|
| `says-it-lacks-and-begins` | a producer that begins to make the value says that it lacks it. The fetcher goes on to the next, and what was made is let go before the turn comes round | `Fetched` |
| `says-making-unable` | a producer whose weights are not loaded says that it is making the value | `Fetched` |
| `drops-value-once-sent` | what is made is let go once it is sent | `MadeOnce` |
| `drops-value-once-sent-1-withholds` | the same, where one producer withholds the value: each ask finds it making the value once more, which is compared with nothing, and the fetcher never moves on | `Fetched` |
| `input-of-the-first-asker` | the input is asked of who asked first for the value. That one started again, answers, and has it no more | `Fetched` |
| `input-looked-for-in-turn` | the input is looked for by name, in turn | `NoNeedlessAsk` |
| `says-sending-while-making` | a producer says that it sends the value while it is still making it | `NoNeedlessMove` |
| `says-sending-while-making-never-fetched` | the same: each producer is moved on from while it makes the value, and lets go of it | `Fetched` |
| `begins-unable` | a producer that cannot make the value says that it lacks it, and begins all the same. The fetcher goes on to the next, and both make it | `MadeOnce` |
| `premises/never-computes` | the premise on the input: who asks for the value never comes to have the input | `Fetched` |
| `premises/one-never-ends` | the premise on the making: one producer never comes to the end of it. The fetcher stays with it, though the other would make the value | `Fetched` |
| `apart/comes-to-wait-for-each-other` | nothing: it shows that a fetcher does come to wait at a producer that waits for the fetcher | `NeverWaitForEachOther` |

Three of these rules save time or work alone, and `Fetched` holds without them (checked apart): `begins-unable` and `drops-value-once-sent` with two producers and a fetcher, one node that stops and one datagram lost; `input-looked-for-in-turn` with one producer and two fetchers, one node that starts again. What is let go at once is made again for the next ask, and goes to it. Only with a producer that withholds the value does `drops-value-once-sent` keep it from being taken.

## What it stands on

- A producer that has the input comes to the end of making the value (`premises/one-never-ends`), and a fetcher that asks comes to have the input (`premises/never-computes`). An answer that says "making" is compared with nothing, so a fetcher stays for ever with a producer for which either fails. The first is the device's. The second holds because what the last stage hands on is made before the head's all-reduce, and waits for nothing of it.
- What is made is kept until its fetcher's next ask would have come, and no longer: the model lets it go as soon as that ask is lost. How long that is in seconds is no matter here.

## Not here

- How long a turn is. It grows with the nodes of a shard, and is why a producer says that it is making the value; the model tells only that the rule without it may never end.
- That the asks kept are bounded (`../ask-places`), what else waits on an uplink before the value (`../storage-reads`, `../fetch`), asks left with a node that is to make the value (`../kept-asks`), and that a node that said it holds the input is asked before the one that asked for the value.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/on-demand-values/worlds/2-producers-1-fetcher-1-stop-1-lost
```
