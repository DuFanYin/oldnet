# spec/exchange/on-demand-values/

`OnDemandValues.tla` checks how a node takes a value that is produced only when it is asked for: the head's partial sum, which a node of another stage produces from the last stage's output. `../fetch` has a value in the memory of the node that provides it, `../storage-reads` one in its storage. Here the producer needs something first, and who asks for the value is who has it: the fetcher waits at the producer, and the producer waits for the fetcher. The rules are told at the head of the module.

## Properties

| property | what it says |
|---|---|
| `Fetched` | a fetcher that stays at the step has the value in the end, while a producer goes on that can produce it and provides it |
| `ProducedOnce` | the value is produced once for each fetcher at most, and once more for each fault: a fetcher told that a producer is producing it asks no other. Not claimed where a producer withholds the value |
| `NoNeedlessSwitch` | no fetcher switches from a producer that would provide it the value, but where two datagrams were lost |
| `NoNeedlessAsk` | no producer asks for the input a node that lacks it, while the one that asked it last for the value has the input and answers |

## Worlds

TLC with 8 workers on 4 cores. Every world checks `TypeOK` and `Fetched`, and all but `asks-early` the three others. Over the worlds every action is taken. In each, any of the producers may be one that cannot produce the value yet, or ever, and a fetcher may ask before it has the input.

| world | what it is | distinct states | depth | time |
|---|---|---:|---:|---:|
| `2-producers-1-fetcher` | no fault | 885 | 26 | 1 s |
| `2-producers-1-fetcher-1-kill-1-lost` | one node is killed, one datagram is lost | 260,330 | 51 | 24 s |
| `2-producers-1-fetcher-1-restart-1-lost` | one node restarts (or goes to another shard, or takes up another request), one datagram is lost | 1,199,736 | 53 | 1 min 36 s |
| `2-producers-1-fetcher-1-withholds-1-lost` | one producer comes to withhold the value: it says that it sends it and nothing gets through; one datagram is lost | 372,461 | 67 | 26 s |
| `2-producers-1-fetcher-2-lost` | two datagrams are lost | 1,036,226 | 54 | 1 min 15 s |
| `2-producers-1-fetcher-1-lost-asks-early` | the fetcher asks again whether an answer had the time to come or not; one datagram is lost | 2,742,015 | 45 | 12 min 6 s, beside another run |
| `1-producer-2-fetchers-1-kill-1-lost` | two fetchers, one node is killed, one datagram is lost | 1,414,173 | 41 | 3 min 44 s |
| `1-producer-2-fetchers-1-restart` | two fetchers, one node restarts | 1,239,963 | 42 | 6 min 8 s, beside another run |
| `2-producers-2-fetchers` | two producers and two fetchers, no fault | 488,335 | 47 | 2 min 24 s, beside another run |

## Broken variants

In `broken/OnDemandValuesBroken.tla`, each swapped in by a configuration of `broken/`, or of `premises/` where it is a premise that does not hold.

| configuration | what is changed | fails |
|---|---|---|
| `says-not-held-and-begins` | a producer that begins to produce the value says that it does not hold it. The fetcher goes on to the next, and what was produced is dropped before the round comes back | `Fetched` |
| `says-producing-unable` | a producer whose weights are not loaded says that it is producing the value | `Fetched` |
| `drops-value-once-sent` | what is produced is dropped once it is sent | `ProducedOnce` |
| `drops-value-once-sent-1-withholds` | the same, where one producer withholds the value: each ask finds it producing the value once more, which is compared with nothing, and the fetcher never switches | `Fetched` |
| `input-of-the-first-asker` | the input is asked of who asked first for the value. That one restarted, answers, and has it no more | `Fetched` |
| `input-looked-for-in-round` | the input is looked for by name, in turn | `NoNeedlessAsk` |
| `says-sending-while-producing` | a producer says that it sends the value while it is still producing it | `NoNeedlessSwitch` |
| `says-sending-while-producing-never-fetched` | the same: each producer is switched from while it produces the value, and drops it | `Fetched` |
| `begins-unable` | a producer that cannot produce the value says that it does not hold it, and begins all the same. The fetcher goes on to the next, and both produce it | `ProducedOnce` |
| `premises/never-computes` | the premise on the input: who asks for the value never comes to have the input | `Fetched` |
| `premises/one-never-ends` | the premise on the producing: one producer never comes to the end of it. The fetcher stays with it, though the other would produce the value | `Fetched` |
| `apart/comes-to-wait-for-each-other` | nothing: it shows that a fetcher does come to wait at a producer that waits for the fetcher | `NeverWaitForEachOther` |

Three of these rules save time or work alone, and `Fetched` holds without them (checked apart): `begins-unable` and `drops-value-once-sent` with two producers and a fetcher, one node that is killed and one datagram lost; `input-looked-for-in-round` with one producer and two fetchers, one node that restarts. What is dropped at once is produced again for the next ask, and goes to it. Only with a producer that withholds the value does `drops-value-once-sent` keep it from being taken.

## What it stands on

- A producer that has the input comes to the end of producing the value (`premises/one-never-ends`), and a fetcher that asks comes to have the input (`premises/never-computes`). An answer that says "producing" is compared with nothing, so a fetcher stays for ever with a producer for which either fails. The first is the device's. The second holds because the last stage's output is produced before the head's all-reduce, and waits for nothing of it.
- What is produced is kept until its fetcher's next ask would have come, and no longer: the model drops it as soon as that ask is lost. How long that is in seconds is no matter here.

## Not here

- How long a round is. It grows with the nodes of a shard, and is why a producer says that it is producing the value; the model tells only that the rule without it may never end.
- That the asks kept are bounded (`../ask-places`), what else waits on an uplink before the value (`../storage-reads`, `../fetch`), asks left with a node that is to produce the value (`../kept-asks`), and that a node that said it holds the input is asked before the one that asked for the value.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/on-demand-values/worlds/2-producers-1-fetcher-1-kill-1-lost
```
