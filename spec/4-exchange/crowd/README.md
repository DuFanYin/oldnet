# spec/4-exchange/crowd/

`Crowd.tla` checks what comes of many nodes that ask the same one at once, each for a value of its own. `../taking` checks one asker, to which what others asked for is a count that only goes down; `../places` checks the asks a node keeps, for an asker that goes on asking that node. Here the askers are many, each goes by `Taking`'s rule and may move on, and the asks a node keeps are theirs.

## The model

- Nodes `0 .. N - 1`, of which `HOLD` hold every value; `ASKERS` askers, each lacking a value of `PIECES` pieces. All of them ask node 0 first.
- A node keeps at most `PLACES` asks, in the order they came (`line`), and gives for the first of them (`Give`). An ask is for the next piece its asker lacks. Said again, it stays at its place. Given for, it has none any more, and the asker's next stands behind those that came meanwhile.
- A node says how much is before the asker's value (`Before`): what is before its ask, or, where that finds no place, all the asks it keeps.
- An asker compares that with what the node told it before, once the node sent something in between (`Taking`'s premise). With nothing given and no less before it, it moves on to the next node, and round to the first again; what was said before it left is not compared.
- A node may let go of the ask of an asker that says it no more (`Forget`); if it does not, it gives for it all the same.

An ask and its answer are one act: datagrams lost and late are `Taking`'s. That the asks of others come to an end is `Places`' premise, and here it is so because each asker wants one value.

## Properties

| property | what it says |
|---|---|
| `Taken` | every asker has its value in the end, however many ask |
| `KeptStays` | an asker whose ask the node keeps is never moved on from it |

So what a crowd costs is time: an asker whose ask finds no place goes round the nodes while others are given for, and an ask it left behind may be given for as well, the same piece twice.

## Results

TLC with 8 workers on 4 cores; every world checks `TypeOK`, `KeptStays` and `Taken`.

| world | what it is | distinct states | depth | time |
|---|---|---:|---:|---:|
| `worlds/a3n2` | three askers, two nodes that hold the values, one place each | 1,269 | 17 | 1 s |
| `worlds/a3n2-one` | three askers, two nodes of which one holds the values, one place | 699 | 15 | 1 s |
| `worlds/a4n2-p2` | four askers, two nodes that hold the values, two places each | 50,132 | 22 | 7 s |

Each broken variant, in `broken/CrowdBroken.tla`, swapped in by a configuration of `broken/`, fails the property named:

| configuration | swapped in | result |
|---|---|---|
| `again-behind` | `Again <- AgainBehind`: an ask said again goes behind those that came meanwhile | `KeptStays` violated, 6 states: an asker that says its ask again falls behind the one after it, is told no less than before, and leaves |
| `says-all-it-keeps` | `Before <- BeforeAll`: a node says how many asks it keeps, not how many are before the asker's | `KeptStays` violated, 5 states: the one ask before the asker's is given for, and the count, the asker's own ask now in it, is no less |
| `goes-round-once` | `After <- AfterOnce`: an asker that went through all the nodes asks none any more | `Taken` violated, with no fault at all: every place was taken as it came by |

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/crowd/worlds/a3n2
```
