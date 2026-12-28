# spec/exchange/many-fetchers/

`ManyFetchers.tla` checks what comes of many nodes that ask the same one at once, each for a value of its own. `../fetch` checks one fetcher, to which what others asked for is a count that only goes down; `../ask-places` checks the asks a node keeps, for a fetcher that goes on asking that node. Here the fetchers are many, each goes by `Fetch`'s rule and may switch, and the asks a node keeps are theirs.

## The model

- Nodes `0 .. N - 1`, of which `HolderNodes` hold every value; `FetcherCount` fetchers, each lacking a value of `PieceCount` pieces. All of them ask node 0 first.
- A node keeps at most `PlacesPerNode` asks, in the order they came (`kept_asks`), and provides for the first of them (`ProvideFirst`). An ask is for the next piece its fetcher lacks. Said again, it stays at its place. Given for, it has none any more, and the fetcher's next stands behind those that came meanwhile.
- A node says how much is before the fetcher's value (`AheadOf`): what is before its ask, or, where that finds no place, all the asks it keeps.
- A fetcher compares that with what the node told it before, once the node sent something in between (`Fetch`'s premise). With nothing provided and no less before it, it switches to the next node, and round to the first again; what was said before it switched is not compared.
- No ask is left behind at a node: a fetcher switches only from one that did not keep its ask (`KeptAskNeverSwitched`), and has its value by its ask alone.

An ask and its answer are one act: datagrams lost and late are `Fetch`'s. That the asks of others come to an end is `AskPlaces`' premise, and here it is so because each fetcher wants one value.

## Properties

| property | what it says |
|---|---|
| `Fetched` | every fetcher has its value in the end, however many ask |
| `KeptAskNeverSwitched` | a fetcher whose ask the node keeps is never switched from it |

So what a crowd costs is time: a fetcher whose ask finds no place goes round the nodes while others are provided for.

## Results

TLC with 8 workers on 4 cores; every world checks `TypeOK`, `KeptAskNeverSwitched` and `Fetched`.

| world | what it is | distinct states | depth | time |
|---|---|---:|---:|---:|
| `worlds/3-fetchers-2-nodes` | three fetchers, two nodes that hold the values, one place each | 1,269 | 17 | 1 s |
| `worlds/3-fetchers-2-nodes-1-holder` | three fetchers, two nodes of which one holds the values, one place | 699 | 15 | 1 s |
| `worlds/4-fetchers-2-nodes-2-places` | four fetchers, two nodes that hold the values, two places each | 50,132 | 22 | 7 s |

Each broken variant, in `broken/ManyFetchersBroken.tla`, swapped in by a configuration of `broken/`, fails the property named:

| configuration | swapped in | result |
|---|---|---|
| `repeated-ask-goes-behind` | `AskSaidAgain <- AskSaidAgainGoesBehind`: an ask said again goes behind those that came meanwhile | `KeptAskNeverSwitched` violated, 6 states: a fetcher that says its ask again falls behind the one after it, is told no less than before, and switches |
| `says-all-kept-are-ahead` | `AheadOf <- AheadIsAllKept`: a node says how many asks it keeps, not how many are before the fetcher's | `KeptAskNeverSwitched` violated, 5 states: the one ask before the fetcher's is provided for, and the count, the fetcher's own ask now in it, is no less |
| `goes-round-once` | `NextNode <- NextNodeOnlyOnce`: a fetcher that went through all the nodes asks none any more | `Fetched` violated, with no fault at all: every place was taken as it came by |

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/many-fetchers/worlds/3-fetchers-2-nodes
```
