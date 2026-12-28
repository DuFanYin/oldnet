# spec/exchange/counterpart/

`Counterpart.tla` checks whom a node asks first for a value that the nodes of another shard hold: its counterpart. `../fetch/` checks how a node takes a value of whomever it asks; there the counterpart only orders the asks, and no property of `Fetch`'s tells one pairing from another. What the pairing is for is the uplinks of the nodes asked: every node of a shard asks the nodes of the shard before it for the same values at once, and if several of them ask the same node first while another node of that shard is asked by none, the one sends the values several times over and the other idles, for as long as the nodes stay where they are.

## The rule

A node that is the k-th of the nodes now on its shard asks first the (k mod m)-th of the m nodes now on the shard it asks, both by id, as its roster says who is on which shard (taking out those it takes as failed). Every asker works it out alone, and alike as long as their rosters agree; with every node at home it is the layout's pairing.

## The model

`AskingShardCount` shards that ask and one that is asked, of `NodesPerShard` nodes each by the layout, and `SpareNodeCount` nodes of no shard, any of which may be sent to any. One state is one placement: which nodes are now on each shard (some of the layout's gone, some spares sent; no shard vacant), and each asker's counterpart by the rule (`Counterparts`, an operator a broken variant swaps out). Nothing changes after; there is no time and there are no datagrams. The askers' rosters are taken to agree: where they do not, the pairings differ, which costs time and nothing else, and that is not modelled.

## Properties

| property | what it says |
|---|---|
| `TypeOK` | every asker's counterpart is on the asked shard |
| `Balanced` | no node of the asked shard is the counterpart of more nodes of an asking shard than its share: the askers over the nodes asked, rounded up |
| `BalancedOverShards` | the same of all the asking shards together. **It does not hold**, and is there to say so |

## Results

TLC, every placement (the initial states).

| configuration | what it is | result | distinct states |
|---|---|---|---:|
| `worlds/1-asking-shard-2-spares` | one shard that asks another, of 3 nodes each by the layout, 2 spares | `TypeOK`, `Balanced` hold | 513 |
| `worlds/3-asking-shards-1-spare` | three shards that ask a fourth, of 3 nodes each by the layout, 1 spare | `TypeOK`, `Balanced` hold | 13,377 |
| `apart/3-asking-shards-1-spare-unbalanced` | the same, asked for `BalancedOverShards` | `BalancedOverShards` violated: three shards of one node each ask a shard of more, and all three ask its first | |
| `broken/counterpart-by-layout` | `Counterparts <- CounterpartsByLayout`: the counterpart by the layout alone, any node there where the layout's is gone or the asker is a spare | `Balanced` violated by a placement: nodes 0 and 1 ask, 3 and 5 are asked (4 is gone); 0 asks 3, its counterpart by the layout, and 1, whose counterpart 4 is gone, picks 3 too; 5 is asked by none | |

## What the rule does not share out

A value that several shards ask one for (its partial sum of an all-reduce, its partial sum of a handoff) is asked first of that shard's first node by the first node of each. While every shard has as many nodes, each asked node has one asker a shard. Where the asking shards are down to one node each and the asked one is not, its first node is asked by all of them and the others by none.

That costs time alone: the counterpart is no more than the first one asked, and whoever is asked provides. How much:

- **within a stage, nothing.** Every shard there asks every other. The node that is alone on its shard is asked by every node of the other shards, whatever the pairing, and no node anywhere can be asked by more: the step waits for that one.
- **from one stage to the next**, when the shards of the next are down to one node each and those of this one are not: the first node of a shard sends its partial sum of the handoff once for every shard of the next stage, where shared out it would be once for every shard over the nodes there are. With 16 shards that ask one of 5 nodes, 16 times and not 4.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/counterpart/worlds/1-asking-shard-2-spares
```
