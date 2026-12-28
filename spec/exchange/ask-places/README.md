# spec/exchange/ask-places/

`AskPlaces.tla` checks where a node keeps the asks it cannot provide for at once. It keeps a bounded number, whoever asks and however many they are. `../fetch` and `../storage-reads` take it that the fetcher's ask is kept; this module checks what comes of the bound, for one node, one fetcher and one value (of one piece).

## The model

- Asks of two kinds are kept, each in places of its own. An ask for what is in the node's storage (`StoredPlaces` places) waits for the read: the core, without which nothing in a storage is provided. An ask for what is not produced yet (`UnproducedPlaces` places) waits for it to be produced: an optimization, which spares a one-way delay.
- Others ask too: for what is in the storage `MaxOtherAsks` times in all, for what is not produced yet for ever, each step bringing the next.
- An ask that finds no place of its kind is not kept, and the fetcher asks again.
- The fetcher says its ask again, over and over, unless the node says that it keeps it. The node says so in its datagrams, as its state is when a datagram is made, and the fetcher goes by the latest word of it. Once the node provided the value, or restarted, it keeps the ask no more and says so; a fetcher that lacks the value still asks again.
- At most `MaxLosses` datagrams are lost, of any kind, and the node restarts at most `MaxRestarts` times, its storage as it was.

**The premise** (`OthersMayAsk`): whoever has an ask for what is in a storage kept is done some day (a shard's weights, a log).

## Properties

| property | what it says |
|---|---|
| `Fetched` | a value the node holds, or comes to produce, is taken, whoever else asks |
| `KeptAsksBounded` | the node keeps no more asks than it has places, of all who ask |

## Results

TLC with 8 workers on 4 cores; every world checks `TypeOK`, `KeptAsksBounded` and `Fetched`.

| world | what it is | distinct states | time |
|---|---|---|---|
| `worlds/1-place-of-each-kind` | a place of each kind, two asks of others for what is in the storage, one datagram lost | 1,470 | 1 s |
| `worlds/2-places-of-each-kind-1-restart` | two places of each kind, three asks of others for what is in the storage, two datagrams lost, the node restarts once | 17,745 | 1 s |

Each broken variant, in `broken/AskPlacesBroken.tla`, swapped in by a configuration of `broken/`, fails `Fetched`:

| configuration | swapped in | what happens |
|---|---|---|
| `one-lot-of-places` | `StoredPlaceFree <- AnyPlaceFree`, `UnproducedPlaceFree <- AnyPlaceFree`: one lot of places for the asks of both kinds | the asks for what is not produced yet take every place as it comes free, and the ask for what is in the storage never finds one: the optimization shuts the core out |
| `heard-taken-for-kept` | `SaysItKeepsAsk <- SaysItHeardAsk`: the node says that it heard the ask, and the fetcher takes that for kept | the ask found no place, the fetcher says nothing more, the value is produced, and the node has nobody to provide it to |
| `believes-kept-for-good` | `BelievesKept <- BelievesKeptForGood`: told once that its ask is kept, the fetcher never asks again | the node provides the value, the datagram is lost, and the fetcher waits for ever |
| `premises/asks-for-stored-never-end` | `OthersMayAsk <- OthersAskForEver`: not a rule but the premise broken, the asks others have for what is in the storage have no end | they take every place as it comes free, and the fetcher's never finds one |

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/ask-places/worlds/1-place-of-each-kind
```
