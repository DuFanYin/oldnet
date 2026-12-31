# Who is there, and who goes where

No node keeps the list of the others for everyone. Each has its own view, made of what it heard, and acts on that. Views may differ for a while. The rules are such that a difference costs time, or a move that was not needed, and never a wrong value.

A node's view has three parts, and they are kept apart because they are true in different ways.

## What a node said: records

Every datagram but a piece carries the sender's **record**: the shard it is on and whether its weights are loaded, how its storage differs from what the layout assigns it, which request it computes and how far it is (`NodeRecord`, `LaneRecord`, `protocol/base/names.h`). To a node of another stage it also says how far it has that stage's log. The receiver keeps the latest record of each node (`protocol/membership/peer_records.h`).

A record says what its sender *has*: logs, weights, tokens written. What a node has it goes on having until it fails, drops a further copy or the request ends, so a record is a good reason to ask for as long as its sender may be taken for alive. If it is no longer true, the ask brings nothing, and the asker turns elsewhere. Once a record is older than the failure timeout, it no longer shows a holder, and its sender is only one of the candidates.

Datagrams arrive late and in any order, so each carries a **stamp**, the sender's incarnation and a reading of its clock, and an **echo**, the last stamp the sender heard from the receiver. An incarnation is one process of a node, a number that grows at each start and a random one beside it. An echo proves that what comes with it was said after the receiver sent that stamp, by the receiver's own clock. No clock is compared with another node's. Of two records of a node, the one of the later incarnation counts, then the one with the later echo, then the one with the later stamp.

What has not been heard is not taken to be so. A node that has just started, or has just moved, knows nothing of the others on its shard. It takes them to be where the layout and the roster have them, not the shard to be empty (`Node::start`, `Node::move_to_shard`). Otherwise it would pull the weights as the copy that the whole request waits for, ahead of other work on the uplinks, when others already serve the shard.

## Who is alive: liveness

A node counts as **failed** when nobody has known it alive for the **failure timeout** (`protocol/membership/liveness.h`).

- Only a datagram that echoes the receiver's stamp counts, and it is dated by that stamp, the earliest moment at which its sender can have sent it. So a node is never recorded as alive later than it was.
- To hear from every node directly would cost each node work that grows with their number. Instead, once per gossip interval, a node exchanges its liveness ages with one other, going round all of them in an order of its own. An age is rounded up when it is passed on. The news of a node that is alive reaches all in a number of rounds that grows with the logarithm of the number of nodes, and the failure timeout must be longer than that. `planning/numbers.h` works out how long it must be, and `planning::run_settings` sets it.
- If the partner of an exchange is silent for a retry interval, the next in the order is taken. So one that is gone does not cost a whole interval.
- A node that hears nobody takes itself as cut off, and judges no one. When it hears others again, their timeouts begin anew. Without this a node that was cut off would find everyone failed on its return. The same holds for a cut of a part of the network: if a node that had timed out answers the very ask that it had left unanswered, and is still the same process, then the path was cut and not the node, and what else timed out since is taken back (`PeerRecords::find_connected_until`).

Failure is a guess: a slow node may be judged failed. The guess decides which shards have no node, who is left out when counterparts are numbered and values are asked for, and whether a node's word that a request is complete still counts. A wrong guess costs time in each of these, and no more.

## Where everyone is: the roster

The **roster** has an entry for each node: its shard, what its storage holds, and which shards it left and still holds values of (`protocol/membership/roster.h`). Only the node itself writes its entry. Of two entries for a node, the one with the later incarnation and version wins. Datagrams carry a digest of the sender's roster and entries that the receiver may lack, so rosters that differ become equal again whatever was lost.

An entry names at most `max_former_shards` shards that the node left. In a group that takes snapshots, it leaves out those that the layout has the node store, but for its home shard, and logs that came only along with snapshots. Whoever needs those asks the nodes that store the shard (`shards_with_logged_values`, `Holders::nodes_to_ask_for_log`).

The roster decides whom to ask when no record tells more, and it is what the next section is worked out from.

## A shard with no node

A shard is **vacant** when no node that is present is on it. A node is **spare** when another present node with a lower number is on its shard. If there are as many nodes as shards, there are at least as many spare nodes as vacant shards.

Every node matches the spare nodes to the vacant shards by itself, by one rule on its own roster and liveness (`match_spare_nodes`, `protocol/membership/vacant_shards.h`). It ranks all pairs and takes the first, then the first of those left, and so on:

1. nodes whose storage already holds the vacant shard's weights;
2. then nodes that leave behind, on their own shard, another node that stores that shard's weights;
3. then by a hash of the pair.

Nodes with equal views find the same matching, with no word exchanged. Nothing that changes as the request goes on, such as how far a node has computed, has a part in the ranking: two nodes could then each take the other to be the one to go.

A node that finds itself matched does not go at once. The danger is that it leaves a shard where it was the only one left, because the lower node that made it a spare was destroyed in the same blow and does not count as failed yet. So it first asks that node, and goes only on a word that was said **after the match**: that a lower node is on the shard. It looks at the matching once per gossip interval, and at once when that word comes. The lowest node on a shard never leaves. So no move leaves a shard vacant, unless the node that gave its word fails after it.

If two views differ, two nodes may go to one shard. Then one of them is a spare there, and can be matched again. Moves come to an end, because each fills a vacant shard and none makes one.

A move drops the KV cache and nothing else (`Node::move_to_shard`). The logs of the shard that was left stay in the storage, and the roster says so (`former_shards`), so their values are still found. If the shard that was left was still being loaded and the new one must be pulled first, the load is dropped. The node then loads the new shard's weights, pulling them first if its storage lacks them, and gets the KV cache as [`recovery.md`](recovery.md) says.
