# The large choices

Between the thesis ([`thesis.md`](thesis.md)) and the rules ([`rules.md`](rules.md)) lie nine choices. Each answers a question the facts force, each had more than one possible answer, and the answer taken decides what the rules look like.

The facts are these. The computation can be made deterministic. A node cannot hold one layer of the model, so a token needs many nodes in sequence. The computation is a chain with state: a shard's KV cache exists only on a node that computed its way there. Nodes disappear at any time, many at once, and may return with empty memory or empty storage. A node learns of others only through messages that are late and can be lost. Nodes are small and their uplinks narrow, and most of a token's time is spent in the network.

| | question | answer taken |
|---|---|---|
| 1 | What guarantees correctness? | A deterministic computation: one copy of a value is enough and nobody has to agree |
| 2 | How is the model cut? | Into stages, each stage into shards, with all-reduces between the shards |
| 3 | Do all nodes of a shard compute, or one? | All |
| 4 | How does a request continue when a whole shard is lost? | Values are never lost; the new node catches up alone and nobody else goes back |
| 5 | Who decides what needs a view of all nodes? | No role: every node solves the same problem from its own roster |
| 6 | How does a node know about the others? | Every node keeps a roster of all nodes and exchanges it pairwise |
| 7 | What is essential and what is only faster? | A line is drawn: the core is correct and complete with every optimization off |
| 8 | How does a value reach the node that needs it? | The node that needs it pulls it by name |
| 9 | How are weights kept and an empty shard refilled? | Whole copies; any node may move to any shard |

## 1. What guarantees correctness

Nodes disappear, so values are recomputed, and what is recomputed has to agree with what was already delivered. One answer is to pay for determinism: fix the order of additions, use the same operators everywhere, break ties between tokens by the lower number. Then a value is determined by its name and any copy is valid. The other is to accept non-determinism, treat the computed copy as authoritative and replicate state instead of recomputing.

The first was taken. The second needs a way to establish which copy is authoritative, which means a majority or a lease, and such a system stops when half the nodes are gone. The cost is that all nodes must produce identical floating-point results and run the same program. Identical bits also require each step to compute the same rows as the reference: tokens generated one at a time and recomputed as a block come out different, so the protocol recomputes with the original cut.

## 2. How the model is cut

A layer does not fit a node. It can be cut into shards that perform several all-reduces in each step, or its experts can be given to single nodes that a token visits one after another. The first was taken for the time of a single request, since in an all-reduce several shards take one hop at the same moment. The cost is that the shards of a stage depend on each other, and one stalled shard stalls the stage.

How many shards there are, and how many shards' weights a node stores, are parameters and change no rule. They decide how much destruction is survivable, and [`formulas.md`](formulas.md) gives the count. Weights are placed in blocks, so that two nodes store either the same shards or none in common, which loses data far less often under independent failures than a staggered placement.

## 3. Whether every node of a shard computes

A node's state disappears with it, so a shard needs several nodes. They can all compute, or one can compute while the others wait to take over, or one can compute and copy its state to the others.

All compute. The state needed to take over is then already present, and losing one node of a shard causes no pause. Total traffic is multiplied by the number of nodes in a shard, while each node's own uplink carries the same. With a single computing node a failure stops the request for the time it takes to notice and to load weights, and far fewer copies of each stage's log exist.

## 4. How a request continues when a whole shard is lost

When every node of a shard is gone, the state they computed is gone too, and rebuilding it needs values that earlier stages delivered long ago. Three answers were considered. Values could be kept for a few steps, with everyone returning to a common checkpoint after a loss. Every value a step used or produced could be written to storage and kept until the request ends, so that an arriving node rebuilds its own state and nobody else does anything. Or only tokens could be kept, with everyone starting over.

The second was taken, and it shapes the rest of the design more than any other choice. Under the first answer completion depends on a dozen judgements about other nodes each being right: that a value is gone, that a node is stuck, that the world is infeasible. These are negative statements a node can only guess from silence, and one missed case stalls the request for good. When values cannot be lost none of them has to be made. A node that cannot get a value from one node asks another, and if no node has it, the stage that produces it computes it again as an ordinary step. The third answer fails because replaying tokens in blocks changes the bits, and replaying them one by one is a restart of everyone, which never ends while nodes keep dropping out.

The cost is storage for the log, and a pause after losing a whole shard that grows with how far the request has come, because the arriving node replays from the start. Snapshots, an optimization, bound that pause.

## 5. Who decides what needs a view of all nodes

"No node serves this shard any more" can only be said with an account of every node. It could be said by a role that any node can take over, by the requester, by a leader elected by a majority, or by nobody in particular: every node solves the same problem from its own roster and acts when the answer is itself.

The last was taken. Once values cannot be lost, each such decision can be redone when wrong and costs only work, so nothing is gained by making it in one place. The requester may be silent, and a majority needs a majority alive. A takeover role was built and worked, but it is itself something that can disappear, and it makes feasibility need one node more than there are shards. The cost is that every node must know who is still there, and that nodes hearing news in different orders make a few more moves than necessary.

## 6. How a node knows about the others

Everything a node knows about another arrived in a message and is already old. A node could ask when it needs to know, all nodes could ask one role, or every node could keep a roster of all nodes and exchange it.

The roster was taken. Once values cannot be lost, a node that does not know whom to ask waits for ever, so knowing whom to ask is a precondition of completion. With separate sources, the node that counts nodes and the node that asks them look at different lists, which produced several distinct deadlocks; a single roster removes the class. The roster says where each node is and what it stores, which only that node may write, and how long ago each node was last known alive, which every node keeps for itself and which only ages.

## 7. What is essential and what is only faster

The protocol has to complete and should also be fast. If both are written into the same rules, a failure cannot be attributed. So a line is drawn: with every optimization off, the protocol is still correct and still completes, and each optimization can be switched off alone and tested. The cost is that the path normally run has optimizations on, while the path that was proved is the one nobody runs, so every optimization has to state which premise of the core it touches.

The core guarantees three things: correct, complete and thrifty. Thrifty has a narrow sense and names three events that must not happen: a node's progress going back because of another node, a move that empties a shard, and anything being kept once a request is over. Being somewhat slower is a cost and belongs to the mathematical model.

## 8. How a value reaches the node that needs it

Both the node that produces a value and the node that needs it can change at any time. The one that needs it can pull it by name and ask again while it is missing. The producer can push it to the next node and keep it until acknowledged. Or a reliable stream can be opened between each pair.

Pulling was taken. Only the node that needs something knows that it needs it and what exactly it lacks, and when a node is replaced nothing has to be handed over. Pulling waits one round trip, and the largest optimization, asking for a value before it exists and having the ask kept, removes that wait. Pushing could not replace pulling anyway: weights, snapshots and newcomers all need a question and an answer.

## 9. How weights are kept and empty shards refilled

Weights cannot be recomputed, and many nodes can disappear at once. Weights can be whole copies or erasure-coded pieces, and an empty shard can be refilled by any node or only by one that already stores its weights.

Whole copies and refilling by any node were taken. Letting any node move gives most of the survival curve: without moves, the chance that every shard keeps one of its own nodes after a large loss is small. With a node storing several shards, whole copies already reach the bound at which the survivors are just enough for one per shard, and coding cannot improve on a bound. The cost is that a node moving to a shard it does not store must pull the weights, which is the longest part of a recovery.

## How the choices depend on each other

Choice 1 is the foundation, and without determinism none of the others holds. Choice 4 affects the most: with values never lost, choice 5 loses its reason for a single deciding place and choice 6 becomes a precondition of completion. Choices 5 and 6 are one decision seen twice, since without a role every node needs a roster, and once rosters exist a role has nothing left to do. Choice 3 governs choice 4, because with one computing node to a shard losing that node would be losing the shard. Choice 9 governs choice 5: the question of who should go arises only because any node may go anywhere.
