# The model of the protocol

## What is computed

The model's layers are cut into `G` **stages**, and each stage across into `P` **shards**. That makes `S = G * P` shards, and shard `q = g * P + r` has rank `r` in stage `g`. Each of the `N` nodes is on one shard at a time. It starts on its **home shard**, `n mod S`, and its storage holds the weights of a whole block of shards around it, so it can serve any of those (`protocol/base/layout.h`).

A request is computed in **steps**. The prompt is cut into chunks, a step each, and after it every token but the last is a step of its own (`protocol/base/request_steps.h`). In a step, each stage takes the output of the stage before it and gives its own to the stage after it. Within a stage, the shards compute their parts and add them up in an **all-reduce**: each shard produces a partial sum, and each needs the sum of them all to go on. Two all-reduces are special. The **handoff** ends a stage's step: this stage produces the partial sums, and the next stage adds them up. The **head** is an argmax over the shards of every stage, and yields the token.

A node keeps the **KV cache** of its shard for the request it computes. The KV cache after a step follows from the KV cache before it and from what the step took. So a node that has every input of steps 0 to `i` has, by computing them in order, the KV cache after step `i`.

## Values and their names

Whatever one node may need from another is a **value** with a name (`protocol/base/names.h`):

| value | what it is |
|---|---|
| request | the prompt and the parameters |
| token | the token that a step yields |
| stage output | what one stage gives the next in a step |
| partial sum, sum | of one all-reduce of one step; whole, or a slice of it |
| weights | a range of a shard's weights |
| tables, table rows | a range of the tables that some stages read by token; the rows that one step reads |
| snapshot | a range of a shard's KV cache as it is after a step |

**A name determines every bit.** That is a premise about the computation, and the code keeps it in three places. Steps are cut the same way whoever computes them, because which tokens are computed together changes the bits. An all-reduce adds in the order of the ranks (`protocol/base/reduce.h`), because floating-point addition is not associative. And everything that nodes must have alike to compute the same bits and to ask for values that exist (the layout, the model's shape, the number of threads, the group's times and settings) goes into the group's identity, a digest that every datagram begins with. A node drops a datagram of another group (`make_group_id`, `protocol/transport/datagram.h`).

From this one premise follows most of what the protocol does not have:

- no agreement on a value, because two copies cannot differ;
- no owner of a value, because it may be taken from whoever holds it;
- no session, sequence number or acknowledgement, because a value that arrives late, twice or from someone else is the same value;
- no harm in computing a value again, only its cost.

## A node moves forward on what it holds

A node starts a step when it has the KV cache after the step before and all the step's inputs. Nothing else is asked: not whether the other nodes of its shard are alive, not whether anyone waits for the result. It never concludes that a value does not exist from not having heard of it.

It does not go back either. The inputs of its steps and what they gave are written in its **log**, one for each request and stage, and stay there until the request ends (`protocol/serving/log.h`). So while a node computes a request, its KV cache goes back in two cases only: the node's own process or storage failed, or the node moved to another shard. (It also drops the KV cache when it turns to another request.) To have it again, the node starts from a snapshot or from nothing and computes the steps after it from logged values, its own or another node's. No other node repeats anything for it.

What a node may do that cannot be taken back is a short list: leave its shard, turn to another request, drop its KV cache, drop a request's logs, header or snapshots, begin again with an empty storage. Each has one function that decides it and one place where it is done (`protocol/README.md`, "Decisions").

## Why it survives

Suppose any set of nodes is destroyed at one moment, and the survivors are at least as many as the shards, and the storage of some survivor holds each shard's weights, and the tables of each stage that reads any. With `k` nodes for a shard that allows every spare to be lost, `(k - 1) / k` of the nodes, if those that remain hold all the shards between them.

1. **Every shard gets a node.** Each survivor notices the failures by itself. If a shard has no node, then some other shard has two, because there are at least as many nodes as shards. One of the two goes to the empty shard ([`membership.md`](membership.md)). It pulls the weights if its own storage lacks them.
2. **Every node gets the KV cache of its shard.** The values that the lost nodes took are in the logs of the others on their stage, in those of the stages beside it, and in those of nodes that left the stage or keep its log along with their snapshots. A node that comes asks for them and computes the missing steps. If nobody has a value any more, then the nodes of the stage that produces it are missing it too, and compute the step that gives it, from the earliest value that is still held. That is at worst the request itself.
3. **Then every step's inputs are held by someone or can be computed**, and a node that lacks one goes on asking until it has it ([`values.md`](values.md)). So the request goes on.

The argument uses no majority, no particular survivor and no order in which things are noticed. Destroying more nodes makes the way back longer, and nothing else, until some shard's weights or some stage's tables are in no storage, or fewer nodes are left than shards. Then no protocol could go on that keeps whole copies of the weights and puts one shard on a node.

How likely that is when nodes are destroyed at random is a question of counting, answered exactly by `survival-odds` (`formulas/`). The layout helps there: a node stores the whole block that its home shard is in, so two nodes store the same shards or none in common, and few combinations of losses take every copy of a shard (`make_block_layout`).

## What it takes for granted

- Every node computes the same bits: one kind of processor, one program.
- Nodes fail by stopping, being cut off, or losing their whole storage. They do not lie. A value that a storage can no longer read counts as the loss of the whole storage: the node starts again with an empty one (`NodeStorage::wipe_and_restart`).
- The network may lose, repeat, delay and reorder datagrams. Between two nodes that run and are not cut off, a datagram that is sent again and again arrives in the end.
- The set of nodes is fixed by the layout. Nodes may leave and come back. None joins, and lost copies of the weights are not made again, except by a node that lacks what the layout assigns it or needs the shard it is on.
- The requester outlives its request.
- A node computes one request at a time. The design is for how fast one request is computed from start to end. Others wait their turn.
