# spec/4-exchange/places/

`Places.tla` checks where a node keeps the asks it cannot give for at once. It keeps a bounded number, whoever asks and however many they are. `../taking` and `../reading` take it that the asker's ask is kept; this module checks what comes of the bound, for one node, one asker and one value (of one piece).

## The model

- Asks of two kinds are kept, each in places of its own. An ask for what is in the node's storage (`STORED` places) waits for the read: the core, without which nothing in a storage is given. An ask for what is not made yet (`AWAITED` places) waits for it to be made: an optimization, which spares a trip.
- Others ask too: for what is in the storage `OTHERS` times in all, for what is not made yet for ever, each step bringing the next.
- An ask that finds no place of its kind is not kept, and the asker asks again.
- The asker says its ask again, over and over, unless the node says that it keeps it. The node says so in its datagrams, as its state is when a datagram is made, and the asker goes by the latest word of it. Once the node gave the value, or started again, it keeps the ask no more and says so; an asker that lacks the value still asks again.
- At most `LOSSES` datagrams are lost, of any kind, and the node starts again at most `RESTARTS` times, its storage as it was.

**The premise** (`OthersLeft`): whoever has an ask for what is in a storage kept is done some day (a shard's weights, a log).

## Properties

| property | what it says |
|---|---|
| `Taken` | a value the node holds, or comes to make, is taken, whoever else asks |
| `Bounded` | the node keeps no more asks than it has places, of all who ask |

## Results

TLC with 8 workers on 4 cores; every world checks `TypeOK`, `Bounded` and `Taken`.

| world | what it is | distinct states | time |
|---|---|---|---|
| `worlds/p1` | a place of each kind, two asks of others for what is in the storage, one datagram lost | 1,470 | 1 s |
| `worlds/p2-restart` | two places of each kind, three asks of others for what is in the storage, two datagrams lost, the node starts again once | 17,745 | 1 s |

Each broken variant, in `broken/PlacesBroken.tla`, swapped in by a configuration of `broken/`, fails `Taken`:

| configuration | swapped in | what happens |
|---|---|---|
| `one-lot` | `StoredFree <- OneLotFree`, `AwaitedFree <- OneLotFree`: one lot of places for the asks of both kinds | the asks for what is not made yet take every place as it comes free, and the ask for what is in the storage never finds one: the optimization shuts the core out |
| `heard-is-kept` | `SaysKept <- SaysHeard`: the node says that it heard the ask, and the asker takes that for kept | the ask found no place, the asker says nothing more, the value is made, and the node has nobody to give it to |
| `kept-for-good` | `Believes <- BelievesForGood`: told once that its ask is kept, the asker never asks again | the node gives the value, the datagram is lost, and the asker waits for ever |
| `stored-without-end` | `OthersLeft <- OthersForEver`: not a rule but the premise broken, the asks others have for what is in the storage have no end | they take every place as it comes free, and the asker's never finds one |

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/places/worlds/p1
```
