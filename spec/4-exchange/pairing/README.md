# spec/4-exchange/pairing/

`Pairing.tla` checks whom a node asks first for a value that the nodes of another shard hold: its **partner**. `../taking/` checks how a node takes a value of whomever it asks; there the partner only orders the asks, and no property of `Taking`'s tells one pairing from another (whoever is asked first, a value an up node holds is taken, and a node that gives is not left). What the pairing is for is the givers' uplinks: every node of a shard asks the nodes of the shard before it for the same values at once, and if several of them ask the same node first while another node of that shard is asked by none, the one sends the values several times over and the other idles, for as long as the nodes stay where they are.

## The rule

A node that is the k-th of the nodes now on its shard asks first the (k mod m)-th of the m nodes now on the shard it asks, both by id, as its roster says who is on which shard (taking out those it takes as absent). Every asker works it out alone, and alike as long as their rosters agree; with every node at home it is the layout's pairing.

## The model

Two shards, the asking one and the asked one, of `K` nodes each by the layout (`0 .. K - 1` and `K .. 2K - 1`), and `SPARES` nodes of no shard (`2K ..`), any of which may be sent to either. One state is one placement: which nodes are now on each shard (some of the layout's gone, some spares sent; neither shard empty), and each asker's partner by the rule (`Pairings`, an operator a broken variant swaps out). Nothing changes after; there is no time and there are no datagrams. The askers' rosters are taken to agree: where they do not, the pairings differ, which costs time and nothing else, and that is not modelled.

## Properties

| property | what it says |
|---|---|
| `TypeOK` | every asker's partner is on the asked shard |
| `Balanced` | no node of the asked shard is the partner of more askers than its share: the askers over the nodes asked, rounded up |

## Results

TLC, every placement (the initial states).

| configuration | what it is | result | distinct states |
|---|---|---|---:|
| `worlds/k3s2` | two shards of 3 nodes each by the layout, 2 spares | `TypeOK`, `Balanced` hold | 513 |
| `broken/by-layout` | `Pairings <- PairingsByLayout`: the partner by the layout alone, any node there where the layout's is gone or the asker is a spare | `Balanced` violated by a placement: nodes 0 and 1 ask, 3 and 5 are asked (4 is gone); 0 asks 3, its partner by the layout, and 1, whose partner 4 is gone, picks 3 too; 5 is asked by none | |

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/pairing/worlds/k3s2
```
