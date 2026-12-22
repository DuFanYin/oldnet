# The protocol

This page explains how the nodes keep their requests going while nodes die, pause, come back, or are cut off from the network, the coordinator among them: the coordinator is a role that a node takes on. The protocol is the integrated model, `spec/integrated/Integrated.tla` ([its README](../spec/integrated/README.md)), one for each request computed at once ([Requests at once](#requests-at-once)), written as one loop a node; every rule is in `protocol/` ([The code](#the-code)). The same code runs in the simulator ([simulation/](simulation/README.md)) and in the real processes ([system.md](system.md#code)).

The whole protocol rests on five things:

- **One data rule:** every value has a name, its request's in it, that fixes its bits, and a node takes a value it lacks, by name, of anyone that has it.
- **One state that only grows:** what every node is told of each lane (the request in it, its attempt, the low watermark, the completed checkpoint, the tokens collected, whether it is done) is joined, never overwritten, so it comes the same whatever order it comes in.
- **Two decisions:** *assign* a node to a shard that has none, and *recompute* a request when no node of some shard can progress.
- **One decision maker:** the coordinator makes both, and admits the requests. It is a role a node takes on, not a machine of its own; everything it keeps is in what every node is told, so the next node in the order takes it over with no handover ([The coordinator's role](#the-coordinators-role)).
- **One timeout:** a node asked and not heard of within `failure_timeout_ms` is absent.

Everything else on this page makes it fast. None of it is needed for the tokens to be right.

## What keeps tokens right

Three facts make a wrong token impossible, whatever else goes wrong:

1. **A value's name fixes its bits.** The name says whose request it is of, what the value is, where it is made and at which step. A step computed on the same KV cache with the same input gives the same bits on any node, in any attempt. So a value can be taken from anyone who has it, and two copies of a value are the same.
2. **A step runs only on the KV cache right after the step before.** A KV cache that missed anything cannot progress. It is replaced, never patched.
3. **How a request is cut into steps is part of the request.** The KV cache depends on which tokens were computed together, so a recomputation cuts the request the same way: the prompt in ubatches of 512 tokens (llama.cpp's), each in chunks of at most `chunk_len`, then one step per generated token (`protocol/request_steps.h`).

So a mistake in any other rule costs time, never a wrong token. Every run of the simulator and of the real system is checked bit for bit against the same request computed in one place.

A checkpoint and a KV cache taken of another node are the KV cache alone: no tokens, no values ride with them. How a KV cache is packed is the compute side's and may differ from node to node, so its name carries the node that packed it, and a taker puts one together from that node's pieces only.

## The parties

**A node** is on one shard: its home shard (its id modulo the shards) when its memory is empty, another only when a coordinator wishes it there; on none while it holds the coordinator's role. It holds:

- the shard's weights, loaded from its storage, which first pulls a shard it does not hold of the nodes that do ([Shards](#shards));
- its **storage**, which outlives the process: a few shards, and checkpoints;
- of each request it computes: the request itself, its tokens, its KV cache and the values it made or took;
- what it is told, and what it heard of the others (its **evidence**).

**A requester**, outside the nodes, names its request (its own endpoint, and a number it has not used before: `RequestId`), gives the request and the tokens it collected to whoever asks for them, takes the tokens by name, and tells the coordinator how many it has. It decides nothing.

A node's state is nested by how long it lives: the process (its shard, what it loaded, what its storage holds, what it heard, the coordinator's role), its lanes (what it is told of each), a request's **run** in a lane (the request, its tokens, what the node asks and gives of it), from its admission until it is over, and the attempt (the KV cache, the step being computed, the values). When an outer one changes, the inner is made anew, not emptied piece by piece.

## Requests at once

The nodes compute as many requests at once as they have **lanes** (`requests_at_once`; 1 by default), one request in each. Every node is told of the same lanes, one `Told` each, for good: so what is told of requests never grows, and the last request of a lane, done, stays known as done until the lane's next.

**Admission** (`Node::admit`). The coordinator puts a request into a lane; no node decides it for itself, so no two nodes compute different requests in one lane and wait for each other. A requester tells the coordinator each poll period that its request waits. The coordinator takes the request itself in, and then writes it into a free lane under a new **epoch**, one more than any it was told of. Of two admissions of a lane the greater, by epoch and then by the request's name, is the later, and is taken whole. It admits only once it has heard every node of every lane, or takes it as absent, so it never writes an epoch below one a node it believes holds. A lane is free when no request was in it or its request is done; with none free, one whose request's requester is absent: that request goes on until another needs its lane. Of several requesters that wait, each is taken in its turn; the coordinator keeps no queue.

Two coordinators at once may admit two requests into one lane: the greater stays, and the other's requester sees another in its lane and tells of its request again. One request in two lanes is computed twice, with the same tokens. Either costs time only.

**What the lanes share** is the process: its shard, its weights, the coordinator's role, the link up, the core. What would move the node (to another shard, or off its shard for the role) waits until every lane lets it: `spare` and `leave_ok` are the conjunction of each lane's. A node the coordinator would have on another shard begins no step meanwhile, so that the nodes of its shard come as far as it in every lane and every lane lets it go at once. Everything else is each lane's own: a recomputation is of one request, and every lane has memory of its own (`protocol/memory.h`), so no request drops a value or waits for another's. On the core a step of fewer tokens goes first, then the request admitted first (`step_claim`), so the nodes of a stage compute the same request's step at once.

Each request, from its admission until it is done, is a run of the integrated model; what the lanes share is a model of its own ([spec/lanes/](../spec/lanes/README.md)).

## One datagram

The nodes and the requester send one kind of datagram (`protocol/datagram.h`), at most the least MTU every path carries, IPv6's 1280 bytes, less the IP and UDP headers: 1232 bytes. Every one carries the sender's evidence:

- its **stamp**, and the latest stamp of the receiver's it heard (its **echo**): the receiver knows how old what follows is. A stamp is the sender's **life** and its clock in it. A node's life is its incarnation, one more each time its process starts, which its storage keeps, and a draw of the process's own, so that no two processes have the same one even when a wiped storage gives an incarnation again. A device's clock goes back as the device restarts; a node's stamps, ordered by incarnation first, never do;
- what it says of **itself** (`Self`), and a **section** for each lane: what it is told of the lane, and its **record** in it. A datagram carries as many sections as fit, those of what it carries besides first, so what a node says of each lane has an age of its own.

A coordinator's adds what it would have the receiver do (its **wish**: a shard) and the nodes it hears on shards not their home that the receiver works with. Besides, a datagram may **ask**: a list of names, each with an offset and a length (an ask with none: tell me of yourself); or carry **one piece** of a value: its name, the offset, the value's whole length and up to 896 bytes. Nothing is a session: no sequence numbers, no acknowledgements, no message of its own for anything. What would elsewhere be a message is a field:

| no message for | in its place |
|---|---|
| an acknowledgement | a value no longer missing is no longer asked for |
| "I do not have it" | a datagram with no piece: the record in its head is the answer |
| a heartbeat | an ask with nothing asked, and the answer's echo |
| an assignment | the coordinator's wish, in each of its datagrams to that node |
| a request's admission and end, a new attempt, the completed checkpoint, the low watermark | fields of what every node is told of a lane |
| a take-over, a step down | `role`, in what a node says of itself |

**What a node says of itself** (`Self`, `protocol/names.h`): its shard and whether its weights are loaded there, whether it holds the coordinator's role, whether it can be spared, the coordinator it hears and how long ago. **A node's record** in a lane (`LaneRecord`) says, of the request it is told is in it: the attempt it follows, its KV cache (after which step, and since which step it made the values: it took the KV cache there), the step it computes and the last all-reduce of it whose part it made, how many of the tokens it has, whether it has the request, and the request's checkpoints its storage holds. The record of a node not told of the lane's admission yet stands for one at the request's start. What a node holds follows from its record (`Graph::holds`, `protocol/graph.h`): a node holds the values of the steps after `since` up to its KV cache's that retention keeps, the parts and sums of the step it computes up to its round, and the checkpoints it lists. So no node lists the values it holds.

**What every node is told** of a lane (`Told`) has one writer a field: how many tokens the requester has and whether it has them all are the requester's; the admission (its epoch and the request), the completed checkpoint, the attempt and its low watermark are the coordinator's. Each node joins what it hears: the later admission whole; of the same one the greater count, the later checkpoint, the greater attempt with its low watermark, or of the same attempt the greater low watermark; done once done. Two coordinators at once both write it, and their writes converge.

## Evidence

A node is heard only through its echo of this node's stamp (`protocol/evidence.h`): what it said is as old as the echo at most, a bound the hearer knows. An echo counts only if it is of the hearer's own life, so its clock: an echo of an earlier life was on its way since the process began, and is none. An echo of another process with the hearer's incarnation or a later one means the hearer's storage was wiped and the others heard a process before it; the node takes the incarnation after that one, and its storage keeps it (`Node::message`). Of each endpoint it heard, a node keeps the newest it said, of itself and of each lane, by its echo and then its own stamp; of the requesters, at most `requesters_heard`, each until it is absent and its request in no lane.

- **Fresh** (believed): its echo is within `failure_timeout_ms`. What it says stands for it; its record in a lane, while the echo that came with it is.
- **Absent**: asked, and not heard since, for longer than `failure_timeout_ms`. The protocol's one timeout; its only use is to take a node as absent.
- **Neither**: it says nothing either way. A value it may hold is not counted on, nor counted lost.

What a node says before it echoes anything is kept as it said it, of an age not known, until a datagram with an echo comes: a hint of whom to ask, never evidence. Silence alone is no evidence: what is given is not answered, so a node relies on asking. A node asks, each poll period, a node of its shard in turn, a coordinator it has not heard lately, and with no coordinator believed the nodes just before it in the order (`Node::probe`); a coordinator asks every node each half timeout, and one that is not fresh again as a value is asked for again (`Node::coordinate`).

## Values

Everything the nodes take of each other is a value with a name (`Name`, `protocol/names.h`). A request runs on G stages of P shards; shard q is rank q mod P of stage q / P.

| value | made by | taken by | bits fixed by its name |
|---|---|---|---|
| the request, its prompt and what it asks for | the requester | every node | yes |
| `Y(i)`, the token of step i | the last stage | stage 0 for the next step, the requester | yes |
| `H(g, i)`, what stage g hands on after step i, the step's tokens first | every node of stage g | stage g + 1; of the last stage, the head's input, every shard before it | yes |
| `A(q, j, i)`, shard q's part of all-reduce j of step i, its own bytes first | every node of shard q | its stage's other shards; the handoff's, stage g + 1 | yes |
| `S(g, j, i)`, the sum of all-reduce j of stage g's step i (the handoff's: added by stage g + 1) | every node that adds the parts | its stage's nodes | yes |
| `A(q, j, i)/r`, `S(g, j, i)/r`, slice r of a part, of a sum ([Slices](#slices)) | as the part, the sum | the nodes of rank r; the sum's slices, every node of the stage | yes |
| `X(q, i, by)`, shard q's KV cache after step i as node `by` packed it | a node of shard q | a node of shard q starting from it or catching up | as the node packed it |
| `W(q, r)`, range r of shard q's weights | the model | a node pulling shard q into its storage | yes |
| `R(g, i)`, step i's rows of the tables stage g reads | the storages that hold the tables | a node of stage g that holds none | yes |

A node on shard q of stage g makes step i from the KV cache after step i − 1 and the step's input: at stage 0 its tokens (the prompt's chunk, or the token of the step before), else `H(g − 1, i)` and, with several shards a stage, the handoff's sum `S(g − 1, handoff, i)`, or every shard's part of it, which this node's compute side adds. At each of its stage's all-reduces j it makes its part `A(q, j, i)` and takes the sum, or every other shard's part. A stage before the last ends its step with its part of **the handoff**, which the next stage adds as the first thing of its step. The last stage, at a step that gives a token, ends it with the head's all-reduce: each of its shards' part is its own best token of its rows of the head and the bests of the shards before it whose **partner** it is (`Layout::head_served`); those make theirs of the head's input `H(G − 1, i)` at any time, with no KV cache. The sum of bests is the best of them all (`protocol/reduce.h`), which is the token.

A shard's **progress** is the farthest step any of its nodes works from in the attempt (a node with no KV cache works from the attempt's start); a shard with no node is at the attempt's start. The **lowest progress** is the least of the shards'. The coordinator tells the greatest lowest progress of the attempt as the **low watermark**, so it never goes back within an attempt; a new attempt starts it again at the attempt's start. A value of step i is kept while i is more than the low watermark less `retention_steps` (**retention**), on every node, whichever shard it is on now: a value is the request's, not a shard's. A part goes once its node holds the sum (and, its own, once its KV cache is past the step); a slice of a sum once the node holds the sum, of which it cuts the slice. The tokens are kept for the request.

## A node: one loop

A node is one loop that reconciles (`Node`, `protocol/node.h`). What comes in goes to one place: what it is told is joined, what a node says of itself replaces what it said before (by its echo), a piece is put where a value is missing. Then, from its state, the node does what it can now (`Node::settle`: one action at a time, the spec's, in order) and asks for what it lacks (`Node::ask`). The compute side's answers carry the load epoch, the run and the KV cache's version they were asked in; one of an earlier one is not taken, so a new attempt or a new KV cache may cut a step short at any time.

A request's run in a lane begins and ends in one place (`Node::tell`), as the node is told: with the lane's admission; with its request done, or the lane's next admission, its KV cache, values and tokens and what the node asked and gave of it going at once.

What it does, in order, the first it can (`Node::next`):

1. **Follow** a greater attempt, in any lane (`Follow`): it drops the lane's KV cache and the values made since the start (each is made again in the new attempt, by its own shard); it keeps the tokens.
2. **Holding the coordinator's role**: it steps down for a coordinator before it in the order (`StepDown`); drops the KV caches it kept once it may leave its shard (`LeaveKept`); admits a request ([Requests at once](#requests-at-once)); nothing on a shard.
3. **Take the role over** when it may (`TakeOver`, below).
4. **Go where the coordinator wishes** (`Assign`'s node half): the wish of the first coordinator in the order, once it may leave its shard (`LeaveOK`: in every lane, it holds no KV cache, or a node of its shard is farther on, or as far and of a lower id).
5. **Load** its shard, its weights pulled into its storage first if the storage does not hold them.

Then in each lane whose request it has (`Node::next_in`):

6. **Take a KV cache** (`TakeStart`, `CatchUp`): with none, the attempt's start (the empty KV cache, or the checkpoint it starts from); with one more than a step behind a node of its shard, a checkpoint of the shard nearer that node, a step under way left (its values may be gone with the steps the low watermark is past). A checkpoint is read of its own storage, or of a node whose storage holds it.
7. **Give the all-reduce the step waits at** its sum, or the parts it adds.
8. **Save** a checkpoint (`Save`): at the prompt's last step and every `checkpoint_every` steps after, once it is no earlier than the completed checkpoint, one at a time, to its own storage.
9. **Compute** the next step (`MakePart`, `Finish`): from the KV cache after the step before, with the step's input held, while the step is no more than `steps_in_flight` past the low watermark ([In flight](#in-flight)), and the coordinator would not have the node on another shard.

After every event it keeps retention (`Node::retain`), answers the asks it kept that it now can, and makes for others what was asked of it and it can make: the head's part of a stage before the last, the tables' rows, a checkpoint read of its storage, a range of a shard's weights.

### Asking for what it lacks

Each tick a node works out what it lacks: the weights of a shard it pulls, two ranges at a time; and in each lane (`Node::wants`) the request; the tokens up to the requester's count; the checkpoint it takes; of the step it computes, each all-reduce's sum or the parts it adds; and of its next two steps their inputs and rows. What it no longer lacks it no longer asks for: no acknowledgement, no cancel. A piece that comes goes, by the request in its name, to the lane that asked for its value; one of a request in no lane here, or not asked for, goes nowhere (`Node::take`).

**Whom to ask** (`Evidence::whom_to_ask`): of the value's candidates (the nodes that make it, and those that may hold it), one that holds it by its record; else one that makes it; else one not heard lately, which may hold it; else one taken as absent, since asking it is how it is heard again; else one whose record says it neither holds nor makes it. Each kind before the next, so that a node that says it cannot never keeps one that may from being asked; of several alike, by the asker's place among its stage's nodes, turning with each try, so that the nodes of a stage ask different holders (`Node::place`). A node asks the requester for the request and for tokens only once it heard it.

**Asked again**: a value still missing is asked of the same node every `ask_again_ms`, a round trip and a tick, while that node heard the ask (it echoed a stamp of the ask or later) and holds the value or makes it and no other node is known to hold it: that node answers once it has it, so the ask **sticks**. Otherwise the next node is asked, each ask waiting twice as long as the one before while none answers, up to 32 times `ask_again_ms`.

**A window at a time.** Of a value larger than `window_kb` (what the link up sends in two round trips, in whole 64 KiB), a node asks for that much from the first piece it lacks, and once half of it came, the rest and as much again; after a piece is lost it asks for the pieces it lacks within the window only.

**Answering.** A node asked for a value it holds (or a slice it can cut of what it holds) gives the pieces asked; one it lacks it answers once it holds it, for a timeout (`Node::Give`); asked with nothing asked, it answers at once with its record. The pieces it gives wait in its **outbox** and leave no faster than its link up takes them (`up_mbit`), so that they wait at the node and not on the link; a piece given again while it waits keeps its place. A value of one piece goes twice, the second after what waits when the first leaves: a loss costs the wait, not an ask again. A piece asked again whose ask echoes a stamp before the piece left, less than two trips after it left the link up, crossed the ask on the way and is not given again; asked again after that, or by an ask that heard it, it was lost.

### In flight

A node computes step i only while i is no more than the low watermark and `steps_in_flight`: the steps under way are at most that many past the slowest shard, and so are the values each node keeps. Within that a node computes as soon as it has the input; a deep pipeline keeps every stage busy with a step each. The budget takes the most steps in flight that fit a node's memory ([compute.md](compute.md#a-nodes-memory)).

### Slices

An all-reduce goes in **slices** where they end it sooner on a node's link up than the parts whole, by more than the trip they add (`device::allreduce_in_slices`, `device/network.h`): whole, a node gives its part to each of the stage's other P − 1 shards (the handoff's: to the next stage's P); in slices, slice r of its part to the nodes of rank r, which add slice r of the sum, and each its slice of the sum to the others. Only what is added goes in slices, a word a slice at least; never the head's. Every node judges it alike, of the settings, the layout and the request (`Node::sliced`). A node that holds a sum or a part whole gives any slice of it, cut from it: bit for bit the slice (`protocol/reduce.h`).

### The handoff

With several shards a stage, a stage before the last ends its step with its part of the handoff, which the next stage's nodes add as the first thing of their step: a step of stage g + 1 waits for it as it would for an all-reduce of its own (`handoff_round`). Each node of stage g keeps its part of the handoff, which the next stage may ask for again, until retention.

### The output head through partners

Every shard holds rows of the head (`model/shard.h`). At a step that gives a token, a node of a stage before the last makes its shard's best of the head's input, asked by its **partner** on the last stage (the shards of stage g have the last stage's shard of rank g mod P: `Layout::head_served`), at any time and with no KV cache: the head's part is a value it makes for others. Each shard of the last stage gives at the head's all-reduce its own best and its partners', and the best of them all is the token.

## Where a shard's KV cache comes from

A node starting an attempt takes its start: the empty KV cache, or the checkpoint the attempt starts from (`TakeStart`). A node more than a step behind a node of its shard in the attempt takes a checkpoint of the shard, the nearest to that node's KV cache, no farther than it came (`CatchUp`, `Node::catch_up_target`), even in a step under way. It hears its shard's nodes each poll period (`Node::probe`), so it learns how far they are.

### Checkpoints

A node saves a checkpoint of its KV cache to its own storage at the prompt's last step and every `checkpoint_every` steps after, once the step is no earlier than the completed checkpoint. The coordinator raises the **completed checkpoint** to a step every shard's checkpoint of which is in some believed node's storage, whose token is collected (`Advance`). A node keeps the request's checkpoints that are the completed one or later, and the attempt's start; the others go. A checkpoint is stored under its lane and admission, so a process that starts again drops those of a request over as soon as it is told of the lane, and keeps one until then. A checkpoint is the KV cache alone, packed by the node that saved it: a node takes one of a single node's pieces.

## A shard's weights and the tables

### Shards

Each node's storage holds the shards of its home's block: the shards are cut into blocks of consecutive shards, at most `--store` each and as even as they can be, and a node stores its home's block (`block_layout`, `Layout::stores`, `Layout::storers`). A node wished onto a shard its storage does not hold pulls the shard's weights into its storage first, range by range (`W(q, r)`, `range_kb` each, two at a time), of the nodes whose storage holds it or that have it loaded, then loads it.

### Tables

The stages whose layers read the tables (the token embeddings at layer 0, the PLE table at the PLE layer: `Layout::table_stages`) take a step's rows of them. A node that stores a shard of such a stage holds the tables and reads the rows itself (`Layout::holds_tables`); one that does not, a node moved there, asks for `R(g, i)` of a node that holds them, which reads them of its storage for it.

## The coordinator's role

The role is a device's, not a request's: one node holds it for every lane, and between the requests too. The nodes are in **one order**, the greatest id first (`order_of`, `protocol/names.h`): of a shard's nodes the one of the lowest id is never spared, so the first of the order is the likeliest to be. A node holding the role serves no shard: it asks every node in turn, every half timeout (`Node::coordinate`), and once a poll period decides on what it heard (`Node::decide`: of each lane's request, the spec's definitions in `protocol/rules.h`; of the nodes, `Node::assign`).

### Taking the role over

A node takes the role over (`TakeOver`, `Node::take_over_ok`) when no coordinator is believed, by it or by any node it hears; it has had a timeout since its process began to hear of one (unless a requester that hears of none takes it as the coordinator); it **can be spared** (`Spare`: its shard keeps a node with a lower id, and in every lane one such is in its attempt, a step behind it at most; a shard's node of the lowest id is never spared, so the nodes after it in the order judge it as it does); and each of the `order_asked` nodes just before it in the order was heard or is absent, and cannot be spared itself. It needs no request for it. Taking the role, it keeps its KV caches until it may leave its shard (`LeaveKept`), which the nodes that let it be spared soon let it. Two nodes may take the role at once (a silence misjudged, a cut): the later in the order steps down as it hears the other (`StepDown`), and has its shard again with the KV caches it kept, if any.

### Polling and the view

The coordinator's **view** is its evidence: of each lane, every fresh node's record stands for that node (`Node::believed`). It asks every node; a node that does not answer within a timeout is absent. "No believed node holds it" is said only once every node is fresh or absent. The decisions of each lane's request, each a field of what every node is told of the lane (`Node::decide_on`):

- **The completed checkpoint** (`Advance`): the latest step whose checkpoint every shard has in some believed node's storage, and whose token is collected.
- **The low watermark**: the greatest lowest progress of the attempt.
- **Recompute** (`Recompute`), once every node is heard or absent: a shard is **stalled** when its believed nodes all follow the attempt, it must make a step (its stage's output of it still to be used: on the last stage, a token not yet collected; else a step the next stage will make; and nobody holds it), and none of its nodes can progress (from where it works, the next step's input or a sum it needs is lost: its makers are past it and nobody holds it). Then the coordinator starts a new attempt: from the completed checkpoint if every shard's is in some believed node's storage, else from the empty KV cache; the low watermark starts there.

And one of the nodes, whatever the requests:

- **Assign** (`Assign`, `Node::assign`), once every node is heard or absent: a shard no believed node serves is wished a node that can be spared, of a shard two nodes serve, one whose storage holds it if there is one.

The spec's definitions behind these (`View`, `protocol/rules.h`) read a node's holding from its record, so they may take a value for lost that a node still holds (one recomputation more), never one held that is lost.

### The rest of a request's life

Once the requester has every token it says so; the coordinator's polls tell every node. A node told the request is done lets its run go: its KV cache, its values, its tokens and the request's checkpoints. The lane is free for the next.

## The requester

The requester (`Requester`, `protocol/requester.h`) tells the coordinator, each poll period, that its request waits, and once it is in a lane how many tokens it has. The coordinator is the one it hears, or that a node it hears follows; hearing of none, it tells the first `order_asked` nodes in the order that are not absent, and takes the first of them not heard to say it cannot be spared as the coordinator, which then takes the role. Finding another request in its lane before its own is done, it waits again, with the tokens it has. It takes the next token, and a few after it, by name: of a node whose record says it holds it, else, for the next, of the last stage's nodes ([whom to ask](#asking-for-what-it-lacks), as a node does). It gives the request and the tokens it has to whoever asks. Once it has them all it tells the coordinator so until the coordinator says it knows (`Requester::over`).

## The code

The protocol is one folder, `protocol/`, its files in layers, each including only those before it (`tests/layers.py` checks it):

| file | what it holds |
|---|---|
| `layout.h` | the layout: the shards, the nodes' homes, what each stores, the stages that read tables, the head's partners |
| `names.h` | a request's name, its values' names, an attempt, the request, an admission, `Told`, `Self` and `LaneRecord`, the nodes' order |
| `request_steps.h` | how a request is cut into steps |
| `bytes.h` | an int32 in a value's bytes |
| `reduce.h` | an all-reduce's arithmetic: parts, slices, the sum of bests |
| `settings.h` | the settings, and those derived from the network |
| `io.h` | what the protocol asks of its surroundings: the network, the compute side, the storage |
| `datagram.h` | the one datagram, its encoding, a value's pieces |
| `evidence.h` | what a node has heard of the others; whom to ask |
| `graph.h` | a request's values as a graph: who makes a value, who may hold it, what a node holds by its record |
| `rules.h` | the spec's definitions over what a coordinator believes: progress, lost, stalled, the new start |
| `memory.h` | what a node holds of the protocol's at most, item by item, for its budget |
| `requester.h` | the requester |
| `node.h` | a node, in a file for each part of its state: `node.cpp` the process (its loop, what it hears and says, what moves it), `node_run.cpp` a request's run in a lane (its values, its KV cache, its steps), `node_fetch.cpp` what it lacks and takes of others, `node_give.cpp` what others ask of it, `node_coordinator.cpp` the coordinator's role |

The same `Node` and `Requester` run in the simulator and in the real processes, which give them a network, a compute side and a storage (`protocol/io.h`; how another system embeds them: [embedding.md](embedding.md)).

### The spec's actions in the code

The spec (`spec/integrated/Integrated.tla`) is the protocol's core. Each of its actions is one function of each party that takes it; `spec/conformance/code.tsv` says where each name of the spec is, and `tests/spec_names.py` checks it, and that this table is the one it makes. The rest of the code is how the core is made to go fast and to survive: asking, the outbox, slices, the head through partners.

<!-- the spec's actions, made of spec/conformance/code.tsv: tests/spec_names.py --table -->
| action | what it does | where |
|---|---|---|
| `MakePart` | a node makes its part of an all-reduce of a step: of its input and the sums before it | `Node::partial_out` (`protocol/node_run.cpp`) |
| `Finish` | a node finishes a step: its own parts and each all-reduce's sum (held, or added up of the other shards' parts) | `Node::done` (`protocol/node_run.cpp`) |
| `Follow` | a node hears of a greater attempt and follows it: it drops its KV cache and its values but the tokens | `Node::follow` (`protocol/node_run.cpp`) |
| `TakeStart` | a node of the attempt with no KV cache takes the attempt's start (from storage, another node, or the empty KV cache) | `Node::take_kv_cache` (`protocol/node_run.cpp`) |
| `CatchUp` | a node the low watermark left behind takes its shard's KV cache farther on: a checkpoint in its storage, else the KV cache of a node of its shard as that one has it | `Node::take_kv_cache` (`protocol/node_run.cpp`) |
| `Save` | a checkpoint is written to a node's storage | `Node::save` (`protocol/node_run.cpp`) |
| `CollectToken` | the requester collects a step's token, and every node is told how many it has | `Requester::collect` (`protocol/requester.cpp`) |
| `Advance` | the coordinator raises the completed checkpoint: every shard's is in storage, and its step's token collected | `Node::decide_on` (`protocol/node_coordinator.cpp`) |
| `Recompute` | a shard is stalled: the coordinator starts a new attempt, from the completed checkpoint or the empty KV cache | `Node::decide_on` (`protocol/node_coordinator.cpp`) |
| `Assign` | the coordinator wishes a node that can be spared onto a shard no node serves, and the node goes once it may leave | `Node::assign` (`protocol/node_coordinator.cpp`), `Node::next` (`protocol/node.cpp`) |
| `TakeOver` | a node takes the coordinator's role over, no coordinator heard of | `Node::take_over_ok` (`protocol/node.cpp`), `Node::next` (`protocol/node.cpp`) |
| `EarlyTakeOver` | a misjudged silence: a node takes the role over while a coordinator is up | `Node::take_over_ok` (`protocol/node.cpp`), `Node::next` (`protocol/node.cpp`) |
| `LeaveKept` | a coordinator drops the KV cache it kept as it took the role over, once it may leave its shard | `Node::next` (`protocol/node.cpp`) |
| `StepDown` | a coordinator steps down for one before it in the order | `Node::next` (`protocol/node.cpp`) |
| `PullRequest` | a node that lacks the request pulls it | `Node::wants` (`protocol/node_fetch.cpp`) |
<!-- end of the spec's actions -->

## Settings

The protocol's settings are `Settings` in `protocol/settings.h`, set by name: `set <name> <value>` in the plan file, or `--set name=value` to `experiments.run` and `simulate`. Each default says where it comes from: derived (from the network, as a run starts: `derive_times`; or from a node's memory, by the budget), or chosen (for the reason given).

| setting | default | what | where the default comes from |
|---|---|---|---|
| `tick_ms` | 25 | the protocol is ticked at least this often | chosen: what an event misses waits at most this |
| `poll_ms` | 1000 | the poll period: a node asks a node of its shard, a coordinator gone quiet, and with none the nodes before it in the order; a coordinator decides; a node takes what walks the nodes it heard | chosen: a decision waits at most a period |
| `failure_timeout_ms` | 4000 | asked and not heard of this long: absent. The one time that judges a fault; a coordinator asks every node each half of it | chosen: longer than any node alive takes to answer (a round trip, its core's queue, its longest compute or storage wait) |
| `ask_again_ms` | from the network (50) | a value still missing is asked again after this long | derived: twice the delay and the jitter's span, and a tick |
| `up_mbit` | the network's (20) | the node's link up: what it gives leaves no faster | derived: the network's |
| `window_kb` | from the network (64) | of a value larger than this, a node asks this much of one node at a time | derived: what the link up sends in two round trips, in whole 64 KiB |
| `retention_steps` | 16 | a value of step i is kept while i is more than the low watermark less this | chosen, within a node's memory: the budget takes the most that fit, up to this |
| `steps_in_flight` | 16 | a node computes step i only while i is no more than the low watermark and this | chosen, within a node's memory: the budget takes the most that fit, up to this |
| `chunk_len` | 8 | tokens in a chunk of a prompt | chosen, by a node's memory |
| `requests_at_once` | 1 | the lanes: how many requests the nodes compute at once, each with memory of its own | chosen, within a node's memory |
| `requesters_heard` | 16 | a node keeps what this many requesters said at most | chosen: more than wait at once for a lane; one more is heard again a poll period later |
| `n_ctx` | 2048 | positions a node's KV cache holds: a longer request is not taken | the requests': the longest a request may be (the budget holds its KV cache) |
| `checkpoint_every` | 16 | checkpoints at the prompt's last step and every this many steps after (0: none) | chosen: a checkpoint's cost against the steps computed again after a fault |
| `attempts_most` | -1 | a request is computed again this many times at most (below 0: as often as it takes) | chosen: a request goes on while it can; the simulator bounds it to see what a recomputation was for |
| `order_asked` | 4 | a node takes the coordinator's role over once it heard this many before it in the order | chosen: a few, so that a cut seldom makes two coordinators |
| `range_kb` | 1024 | a shard's weights go in ranges of this many KiB | chosen: a range a storage write |

The network's facts are not settings: a node's link up and down, the delay one way and the jitter, the loss (`device::NetworkSpec`, `device/network.h`); a run's plan says them. A datagram is the least MTU's and a piece 896 bytes, everywhere alike: what the least MTU leaves beside the headers and what every datagram tells.
