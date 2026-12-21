# The protocol

This page explains how the nodes keep a request going while nodes die, pause, come back, or are cut off from the network, the request's coordinator among them: the coordinator is a role that one node's device takes on. Every rule is in `protocol/`: a node's in `protocol/node/`, a coordinator's in `protocol/coordinator/`, a device's coordinators in `protocol/device/`, a requester's in `protocol/requester/` ([The code, layer by layer](#the-code-layer-by-layer)). The same code runs in the simulator ([simulation/](simulation/README.md)) and in the real processes ([system.md](system.md#code)). What failures cost on 240 nodes is in [results/runtime-240-nodes.md](results/runtime-240-nodes.md).

The whole protocol rests on four things:

- **One data rule:** every value has a name, and a value can be taken from anyone who has it.
- **Two decisions:** *assign* a node to a shard that has none, and *recompute* a request when no node of some shard can progress.
- **One decision maker:** the request's coordinator makes both decisions. It is a role, not a machine of its own: a node's device holds it, and when that device fails, another node takes it over ([The coordinator's role](#the-coordinators-role)).
- **One timeout:** a node asked and not heard of within `failure_timeout_ms` is declared failed; a request's coordinator not heard of, directly or through other nodes, for that long is taken over.

Everything else on this page makes recovery faster. None of it is needed for the tokens to be right.

The page is in four parts: what guarantees the tokens; the structure (what each party holds, the values, and the evidence a node or coordinator acts on); what nodes and coordinators do, and which node holds a request's coordinator; and the mechanisms that make it fast.

## What keeps tokens right

Three facts make a wrong token impossible, whatever else goes wrong:

1. **A value's name fixes its bits.** The name says what the value is, where it is made and at which step. A step computed on the same KV cache with the same input gives the same bits on any node, in any attempt. So a value can be taken from anyone who has it, and two copies of a value are the same.
2. **A step runs only on the KV cache right after the step before.** A KV cache that missed anything cannot progress. It is replaced, never patched.
3. **How a request is cut into steps is part of the request.** The KV cache depends on which tokens were computed together, so a recomputation cuts the request the same way: the prompt in ubatches of 512 tokens (llama.cpp's), each in chunks of at most `chunk_len`, then one step per generated token.

So a mistake in any other rule costs time, never a wrong token. Every run of the simulator and of the real system is checked bit for bit against the same request computed in one place.

A checkpoint and a KV cache given to another node are the KV cache alone: no tokens, no values ride with them. The tokens come with the coordinator's polls, and the values are pulled by name like any value. How a KV cache is packed is the compute side's and may differ from node to node, so a taker puts one together from one node's pieces only.

## What each party holds

**A node** is on one shard: its home shard when its memory is empty, another only when a coordinator assigns it; on none while its device holds a request's coordinator. It holds:

- the shard's weights, loaded from its storage, which first pulls a shard it does not hold of the nodes that do ([Shards](#shards));
- its **storage**, which outlives the process: a few shards, and checkpoints;
- for each request: the request itself, its KV cache, the values it made or took, the tokens it has, and the request's attempt number;
- its **record**, which tells the others what it is doing;
- its **directory**, what it knows of the others' records.

**A coordinator** holds the request, the tokens it has collected, and its **view** of the nodes: each node's newest record, when it last heard of it, and whether it has failed. Everything it needs to begin, every node has, so any node can become it.

**A requester**, outside the nodes, sends the request and takes the tokens. It decides nothing, and whether the request is answered does not depend on it.

## Records and the directory

**A node's record** is written by the node alone. It says which shard the node is on (none while its device holds a coordinator), whether it is ready, and, for each request, its attempt, its last step done, whether its KV cache can progress, whether it holds its next step's input, whether it is catching up ([Pushing](#pushing)), how many of the request's tokens it has, and the stages it made values on that it still keeps (of a shard it left too: [What a node does](#what-a-node-does)). A request that is over is listed as over and nothing else, so that the end of a request spreads with the records, also to nodes its coordinator does not reach. It carries a **version** that grows with every change and every restart: 64 bits, with the node's incarnation (kept in its storage) in the high half and the changes since in the low half. Every decision is made from records; there is nothing else to agree on.

**Neighbours.** A node tells its record to its **neighbours**, the nodes of the shards it exchanges values with: its own stage, the stages before and after (with several shards a stage, every shard of them, for [the handoff](#the-handoff); the last stage and stage 0, adjacent by the tokens, the same rank), and its partner for the output head. A node that keeps values it made on a stage it is no longer on also tells the nodes of that stage and of the next, which may pull them. It tells them on **news**, at the end of the event that made it: its shard, its readiness or its version changed, or, of a request, its attempt, whether its KV cache can progress, whether the request is over, the stages it keeps values of, or whether it is catching up; and once more a poll period later, in case the first was lost. Its last step done, whether it holds its next step's input and its tokens are no news: the other nodes read them only as hints of whom to ask first, and the coordinator, which decides by them, has them whole in every answer to its polls. A node also tells its record to anyone who asks. A node that becomes ready tells its neighbours at once (`rec_ready`), so the nodes that push to it learn of it within a trip; each answers with its record and its neighbours' at its turn among them, so that what comes to the new node in a tick is a few datagrams (`ready_answers_a_tick`), however many neighbours it has.

**The directory** is what a node knows of the others' records, with when it last heard from each, directly or through another node. It decides whom the node asks and whom it tells. To keep directories in step, every poll period a node sends one random node a short digest of the versions it has, one number per group of 32 nodes. For groups whose digests differ, the two exchange versions and then the records the other lacks. Every message of this exchange fits in one datagram.

**Restarts and wiped storage.** A node whose storage was wiped starts again from incarnation 1, so the others would take its new records for older than its old ones. Three rules sort this out:

- A node refuses a record older than the one it has of that node, or one with the same version but different contents, and tells the sender the record it has.
- A node that sees a record of itself newer than its own, or with its own version but different contents, moves to the next incarnation, saves it, and tells its neighbours.
- A record told twice, or late, within one life changes nothing.

## Values

Everything the nodes exchange is a value with a name. This table is the protocol's structure: what each value is, who makes it, who needs it, and what can stand in for it. The rules below apply to every row alike; the special cases (the output head, slices) are rows here, not exceptions in the rules.

| value | made by | needed by | what can stand in for it | kept until | bits fixed by its name |
|---|---|---|---|---|---|
| the request | the coordinator | stage 0 | — | the request expires | yes |
| the token of step i | the last stage | stage 0 (for the next step), the coordinators | — | the request expires | yes |
| what stage g hands on after step i | every node of stage g | the next stage's nodes of the same rank | — | the low watermark is `retention_steps` steps past step i | yes |
| shard q's partial sum at the handoff of step i (stage g's last all-reduce, before the last stage, with several shards a stage) | every node of shard q | every node of stage g + 1 | the handoff's sum | as what stage g hands on | yes |
| slice s of that partial sum | every node of shard q | the nodes of rank s of stage g + 1 | slice s of the handoff's sum | as above | yes |
| the handoff's sum of step i (or slice s of it) | every node of stage g + 1 (slice s: the nodes of rank s) | every node of stage g + 1 | slice s: the sum whole, cut from it | the low watermark is `retention_steps` steps past step i | yes |
| the head's input (what the last stage hands on in a step that needs the head) | the last stage | every stage, through its partner | — | on the last stage, as above; on the others, the last stage has done step i | yes |
| shard q's partial sum at all-reduce j of step i (of its stage's own) | every node of shard q | every node of its stage | the stage's sum | its maker has the sum of its next all-reduce | yes |
| slice s of that partial sum | every node of shard q | the nodes of rank s | slice s of the sum | as above | yes |
| the stage's sum at all-reduce j (or slice s of it) | every node of the stage (slice s: the nodes of rank s) | every node of the stage | slice s: the sum whole, cut from it | the low watermark is `retention_steps` steps past step i | yes |
| a shard's best word of its head rows | every node of a shard before the last stage | its partner on the last stage | the step's token | as a partial sum | yes |
| shard q's checkpoint after step i | the nodes of shard q | the nodes that store shard q; a node of shard q starting an attempt from step i | — | it is below the completed checkpoint and not the attempt's start | the KV cache's, yes; its packing is the compute side's |
| a KV cache of shard q | a node of shard q with a KV cache that can progress | a node of shard q behind it | — | its pieces have left the giver, and `ask_after_ms` more | as a checkpoint |

A shard's **progress** is the farthest step any of its nodes has done in the attempt; a shard with no node is at the attempt's start. The **lowest progress** is the least of the shards' progress: the coordinator works it out from its view and tells it in its polls. It can go back, when a fault takes a shard's progress back. A node's **low watermark** is the greatest lowest progress told in the attempt, so it never goes back within an attempt; a new attempt starts it again at the attempt's start. The values stay until the low watermark is past them by `retention_steps` (**retention**), on every node, whichever shard it is on now: a value is the request's, and does not depend on the shard or the KV cache it was made of. A node keeps to retention every tick: a value outside it goes at once, whether it was made or taken before or after the low watermark passed it. Within a prompt, "steps" in the kept-until column are chunks, and `retention_chunks` takes the place of `retention_steps`. A partial sum's sum is given in its place to anyone who asks for the partial sum after the all-reduce; a node that holds a sum whole gives any slice of it asked for, cut from it (rank s's own bytes, then slice s of what is added: bit for bit the slice), and so in place of a partial sum's slice, whose sum's slice stands for it; and the step's token stands in for the head's sum: a last-stage node that gets the token needs none of the head's partial sums.

## Evidence

Nodes and coordinators act on evidence. The principle: **a conclusion is drawn from what arrives, never from elapsed time alone.** A value whose bytes are still coming is late, not missing. The one exception is `failure_timeout_ms`, the protocol's only timeout.

| conclusion | evidence |
|---|---|
| a piece of a value is missing | a later piece of the same value arrived; or its parity piece arrived; or something its sender made later arrived from it directly; or nothing that the node waits for has arrived for `missing_timeout_ms` (the missing timeout). Never before the time the sender said the whole value would have left it. |
| a value of which nothing arrived is missing | every node that pushes it to this node has moved past it: something it made later arrived from it directly, or it said it has the value with none of it still in flight |
| a value is late, not missing | pieces of it are still arriving, or a node said it is in flight and for how long |
| a node has the value | it sent pieces of it, or said it has it; and it is not taken as failed (a node gone holds nothing, whatever it said) |
| a push did not arrive | a node pulls a whole value long after it was made (`trip_ms`, plus its bytes at `trip_mbit`), having waited for it all along |
| a node is behind | it is catching up after taking over a KV cache: it starts from a step its shard has passed, and its record says so until it has caught up. Taking the attempt's start from a checkpoint is no catching up: every node of the attempt starts there |
| a node owes an answer | asked (a question, a poll, an assignment) and not heard of since: whom to ask next reads it, as the coordinator does a shard's representative |
| a node is suspect (the coordinator's) | not heard of, directly or through its neighbours, for two poll periods: neither relied on nor taken as failed. The decisions that rest on how old a record is read it |
| a node has failed | asked (a pull, a question, a poll, an assignment, its record asked for) and not heard of within `failure_timeout_ms` of the first question since it was last heard of. Silence alone is no evidence: what is pushed or told is not answered. A node that relies on another without asking it (it sends to it, or they share a shard) asks for its record once it has been silent for two poll periods, and asks again of a node a question had no answer from for a poll period, so a node that stopped is found by those that rely on it. For the coordinator, a neighbour that says it heard the node counts as hearing it |
| a value is lost | every node there that can have it has said it does not: the nodes of the stage that makes it and of the stage that takes it, and every node whose record says it keeps values made on that stage; and a node of a shard that makes it is beyond it, so the shard's progress is past it and nobody computes it again in this attempt |
| a checkpoint is lost | every location known of has said it does not have it |

## What a node does

A node does seven things. Each is stated once, for every row of the value table.

- **Stay on one shard.** A node is on one shard: its home shard when its memory is empty, another only when assigned; on none while its device holds a coordinator.
- **Compute.** A ready node that holds a request's KV cache after step i − 1 and has step i's input computes step i. Every node of the shard does so; none waits for another. Stage 0's input is the step's tokens; every other stage's input is what the stage before hands on and, with several shards a stage, the stage before's handoff: its sum, or what the node adds of it (every shard's partial sum of it whole, or their slices of the node's rank, or its own rank's slice of the sum). Stage 0 starts step i only once the last stage has done step i − `steps_in_flight` (`chunks_in_flight` for a prompt's chunks).
- **Retain.** A node keeps what it made until the kept-until column says it may go, and what it took until it has used it, never outside retention. It keeps them when it leaves its shard, for an assignment or a coordinator's role: values go only with retention, with a new attempt, with the node's process, or with the request.
- **Tell.** A node tells its record to its neighbours on news of it, and to anyone who asks; it asks for the record of a node it relies on that has gone silent.
- **Pull.** A node missing a value it needs pulls it by name (below). A node asked for a value gives it, or what stands in for it; if it has neither, it answers with its record.
- **Follow the attempt.** A request has an **attempt** number, carried by every message about it. A node that sees a greater attempt drops its KV cache and its values, takes the attempt's start, and computes the request again from it: the empty KV cache, or the checkpoint the attempt starts from ([Where a shard's KV cache comes from](#where-a-shards-kv-cache-comes-from)). It keeps the tokens. In the new attempt every shard's progress is at the start, so each value after it is made again by its own shard and kept by its makers; no shard needs one before it (stage 0 takes the collected tokens).
- **Take the coordinator's role.** A node that has heard of no coordinator of a request for long enough, and can be spared from its shard, takes the request's coordinator role over; it steps down for a coordinator before it in the request's order ([The coordinator's role](#the-coordinators-role)).

A step waiting at an all-reduce does not hold up another request's step. That is what keeps several requests from waiting on each other in a circle.

### Pulling a missing value

The node pulls exactly the pieces the evidence says are missing (a bitmap), from one node that has the value. It pulls them as soon as the evidence is in hand, not at its next tick: when the evidence arrives (a piece, something the sender made later, an answer), and when a wait begins with the evidence already there (a node catching up waits for values their pushing nodes passed long ago). If none arrive within `missing_timeout_ms` plus as long as that node's answer takes (as long as its last took; before any, a round trip at the latest, twice `trip_ms`), it tries the next. A whole value is pulled from the same node once more first, since the pull itself may have been lost.

Of a value of which nothing has arrived, once it has waited long enough (`missing_timeout_ms` for a partial sum, `ask_after_ms` for an input, the handoff's partial sums included, or a token), the node asks; sooner, as soon as nothing of its all-reduce is arriving, once the value is known to have been made, since its push is then behind it (`PullTiming::made`: the last stage, or a node making it or of a later stage, has done its step; a node of the stage has its all-reduce's sum; its maker has sent something it made later). One node is asked to send the value (`PullMode::ask`) and the others only to say whether they have it (`PullMode::say`), so that one copy comes. A node asked about a value it will make but has not yet made gives a **promise**: one word when the value is made, so the asker does not ask again and again. Each node is asked again only when its answer is overdue (by the same time: an answer is not taken for lost before the network could have brought it), backing off up to once a poll period.

A value a node says it has is pulled from it, whatever the value's pushing node says: the pushing node's "not yet" shows only that the value is not missing. So a slow pushing node costs a copy, not the stage's pace. But a node that does not push the value here saying it has it (in answer, or keeping a promise) is acted on only `missing_timeout_ms` after it said so: the nodes of a shard make a value within that of each other (a node later than that is behind, and pushes nothing), so its word comes before the push of the node that does push it, and pulling then would bring the value twice. If pieces of it start to arrive meanwhile, nothing is pulled whole. Where nothing is pushed here (pushing off), it is acted on at once.

When none of the nodes that make a value gives hope (failed, twice silent in a row, or its record says the value will not come from it), the node pulls from the whole stage that makes the value and the whole stage that takes it, since a node that took the value earlier can give it, and from every node whose record says it keeps values made on that stage. If the value is lost, the node's record says its KV cache cannot progress, which lets the coordinator recompute.

Every wait is kept exactly: the node asks to be woken when the wait ends (`NodeNetwork::wake_at`), rather than at its next tick.

### The one order

Whom to pull pieces from, whom to ask for a checkpoint or a KV cache, and through whom to send a question all follow **one order** (`protocol/order.h`), the same for every node and coordinator:

1. a node heard from directly within two poll periods;
2. a node that has the thing, by the evidence;
3. a node that does not push that kind of value, whose link is less busy;
4. then round-robin from a starting point fixed by the asker and the thing, so that different askers spread their load.

Things that need one copy (a value's pieces, a checkpoint, a KV cache) are asked of one node at a time in this order.

## Attempts and the coordinator's two decisions

The requester sends the request to every node ([The requester](#the-requester)). The coordinator takes the tokens the last stage pushes it, pulls those it lacks by name, and hands them on to the requester. Everything else it does serves the two decisions.

### Polling and the view

Every poll period the coordinator polls each shard's **representative**: of the shard's nodes in its view that are ready, in the attempt, with a KV cache that can progress and not suspect, the farthest on (the farthest step done, then holding its next step's input, then the lowest number). The representative passes the poll on to the other nodes it knows on its shard (`poll_forwarded`): the coordinator's word on the request (the completed checkpoint, the progress, the tokens, whether it is over, where the shard's start is), not what was the representative's own (its place in the order of succession, the nodes asked about). They take it as the coordinator's and hear of the coordinator by it, but neither answer it nor step down for it. A shard without a representative (stalled, without a node, or its representative of the last period owing an answer: asked, and not heard of since) is polled whole: every node last known on it, and the nodes that store it. The coordinator also polls the nodes on no shard (each holds a coordinator: two coordinators of a request meet by each other's polls), a node an assignment was sent to until its answer shows it, and, while a shard has no node, the nodes that could go to it (those of a shard with more than one). At the start, and once it has every token, it polls every node. So a period's polls are one a shard while the shards are sure, whatever the number of nodes. From the answers it keeps its **view**: each node's newest record, when it last heard of the node, and whether it has failed. A poll or an assignment is a question: a node asked and not heard of within `failure_timeout_ms` of the first question since it was last heard of has failed; a node no poll goes to keeps its state, its record the last word on it. Every decision is made on the view, not on the answers to one poll: answers are lost now and then, and the chance that every shard answers the same poll falls exponentially with the number of shards.

- **Back-off.** A failed node is polled only every 2, 4, 8 … periods, up to `backoff_max`; every period again once anyone hears of it, or while a pending decision depends on it. At 16 a node that comes back is found within about as long as it takes to load its home shard, before which it can do nothing.
- **Suspect nodes.** A node not heard of, directly or through its neighbours, for two poll periods is **suspect**; so are a shard's nodes besides its representative, which no poll goes to, until the shard is polled whole. Whom to poll does not wait for it: the representative's silence shows one period after it was polled, and its shard is polled whole then. A decision that would undo something (an assignment, a recomputation) uses only recent evidence, so what depends on a suspect node waits until it is heard of again or is gone. Otherwise a recomputation could start from a checkpoint that only a suspect node holds, and that nobody can get once it is gone.
- **Only when something was heard.** The coordinator decides only in a period in which some node answered its latest poll. A coordinator that hears nobody is the one cut off.
- **What a poll carries.** Each poll tells the node its place in the request's order of succession ([The coordinator's role](#the-coordinators-role)), the completed checkpoint ([Checkpoints](#checkpoints)), the lowest progress (retention), and the last stage's step as the coordinator knows it; and it carries the tokens from the first that the node's record says it lacks. So every node has the request's tokens up to its last poll. To a node with no KV cache of the attempt, it names the nodes that hold its shard's checkpoint of the attempt's start.
- **Asking the neighbours** (`ask_neighbours`). Of a node it has not heard from for two poll periods, the coordinator asks the node's neighbours. A neighbour that heard from it within `failure_timeout_ms` keeps it there. So a cut between the coordinator and a few nodes costs neither an assignment nor a recomputation while those nodes keep working. The answers are dated from the poll they answer, not from when they arrive.

### Assign

A shard with no node on it (none ready, none loading it, every node last seen on it failed) is given a node. Which node:

- never the node **farthest on** for some request on its own shard: that node stays where it is, so the shard's progress is not lost;
- never a node whose device holds a coordinator: its record has it on no shard;
- preferably one whose storage holds the shard; then, on a stage that reads the tables (the token embeddings, the PLE table), one that holds them by the layout, which reads each step's rows from its own storage rather than asking another node a round trip a step ([Tables](#tables)); then the lowest-numbered;
- one whose storage does not hold the shard only while another node holds it, of which it pulls the weights ([Shards](#shards)).

The assignment names the shard alone: where its weights come from is the node's. The node checks before it leaves: it refuses if its record has changed since, or if it holds a KV cache that the node named to stay is not farther on than. Its refusal carries its current record, and the coordinator decides again with it. So the farthest node of a shard never leaves, whatever several coordinators believe at once. A lost assignment shows in the node's later answers, and the shard is decided again.

### Recompute

A shard is **stalled** when no node on it can progress: every node last seen on it that is not failed is heard (not suspect), is in this attempt, and says in its record that it cannot progress (its next step's value is lost; or, with no KV cache, while it loads the shard, a value the first step from the attempt's start needs is lost, and once ready, it cannot have the attempt's start); there is at least one such node; and a step still to be made needs the shard. A shard is no longer needed once a node of its stage has done the request's last step with a KV cache that can progress (it keeps the stage's sums and output, which stand in for the shard's), or once the next stage holds that step's input on every shard.

The coordinator recomputes when some shard is stalled, unless one of these holds it back:

- a failed node of a stalled shard was not asked in the latest poll, so it might still answer (it is asked in the next);
- a token came within a poll period: the request is going on;
- the completed checkpoint is written on every shard only once suspect locations count, so whether to start from it waits until they are heard or failed.

The attempt goes up by one, and every node that hears of it starts again from the attempt's start: the completed checkpoint, if every shard has it written on a location that is alive, else the empty KV cache. Each recomputation follows a fault (a node stopped or gone, a cut, a wrong judgement, a coordinator taking the role over), and after the last fault there is at most one: the simulator's oracle checks this.

### The rest of a request's life

- A coordinator that sees a greater attempt of its request than its own, because another coordinator took the request over, follows it.
- A request no coordinator asked about for `expire_s` is dropped. A requester's messages do not count.
- A coordinator that has every token says so in its polls (`poll_done`). The nodes then let the request's KV cache, values and checkpoints go, and keep only its tokens until it expires. A node's record lists the request as over, so the nodes the coordinator does not reach learn it from their neighbours. Once every node not gone has answered since, the coordinator is done, and its node goes back to its shard.

## The coordinator's role

A request's coordinator is a role, not a machine of its own. It holds nothing that the nodes lack: every node has the request and its tokens, its attempt, and the completed checkpoint as the coordinator told it; the view is made again every period; and what a coordinator remembers beyond that (the assignments under way) costs time when lost, never a wrong token. So any node can become a request's coordinator. It leaves its shard, keeping the shard's weights in memory, and its device holds the coordinator beside its node. Who holds the role is decided in `protocol/succession.h`; the node's side is in `protocol/node/` (`node_records.cpp`, `node.cpp`, `assignment/assignment.cpp`), the device's in `protocol/device/`.

### Endpoints

A device has two endpoints: its node, n, and the coordinator endpoint, N + n (`Layout::coordinator_of`). One device may hold the coordinators of several requests, all at its coordinator endpoint: every message to a coordinator endpoint names its request, and the device gives it to that request's coordinator alone. A requester is an endpoint from 2N on (`Layout::is_requester`). A coordinator endpoint's address is its device's; a requester's is learnt from what it sends.

### The order of succession

Each request puts the N nodes in one order, fixed by the request's number (`succession_before`), the same on every node and coordinator. Different requests have different orders, so their coordinators fall on different devices.

A node can be **spared** for the role when leaving its shard loses nothing (`Assignment::spare`): it is on no shard, or by the guard's own rule another node of its shard stays. Of the nodes its own records have on the shard and that it heard from within `failure_timeout_ms`, the one farthest on stays for each request (the lowest-numbered of those as far; with no request there, the lowest-numbered), and every other can be spared. Each node judges on its own records, so two nodes cannot each count on the other to stay.

A node's **place** is how many nodes that can be spared come before it in the order. The coordinator tells each node its place in every poll, as its view has the nodes (`succession_places`). A node told no place yet takes it from the layout (`layout_place`): every node on its home shard, none holding a KV cache, so the lowest-numbered node of each shard stays and the nodes from S on can be spared. At a request's start that is what its coordinator would tell.

### Taking the role over

A node that has a request whole and not over takes its coordinator role over once it has heard of no coordinator of the request (directly, or through other nodes) for `failure_timeout_ms`, can be spared, and has waited its place times a **poll round** since both held (`Policies::take_over_due`): nodes that come to it at once, as when the same fault frees them from their shards, keep their order. A request that came from its requester and of which no coordinator has been heard has no coordinator to be judged gone: its node at place 0 takes the role at once, and the others wait their places only.

A poll round (`poll_round_ns`) is how long a node waits for each node before it. The one before acts on its tick, and its first poll goes to the N nodes one after another through its device's core and up its link, then a link's delay on. So by a node's time, the first poll of any node before it that took the role has reached it. The round follows from the layout, the link and the settings; it is not set.

Taking the role over, the node leaves its shard as for an assignment: its KV caches go, and its storage and the shard's weights stay. Its record has it on no shard, so no coordinator assigns it. Its device makes the coordinator from what the node has (`CoordinatorStart`: the request and its tokens, the attempt, the completed checkpoint). The coordinator polls at once and decides as any coordinator does: on a view, and only in a period in which a node answered its latest poll.

When the coordinator's node and a shard's last node fail together, the role is taken over first (after about `failure_timeout_ms`), and the new coordinator then assigns the shard.

### Two coordinators: stepping down

A judgement by time can be wrong: a coordinator cut off or stopped for `failure_timeout_ms` is still alive when another takes over. Two coordinators of one request are safe: a node leaves its shard only for one farther on than itself, whatever several coordinators believe, and a coordinator that sees a greater attempt follows it. The two meet when one polls the other's node. A node whose device holds the coordinator and that hears a poll from a coordinator before it in the order **steps down**: its coordinator ends, and the node goes back to its shard. Its weights are still in memory, so it is ready at once, as when a load ends. A poll from a coordinator after it in the order changes nothing, so the role settles on one coordinator and never swings back.

A node whose device holds no coordinator any more, because its coordinators stepped down or were done, is back on the shard of its weights: ready if they are loaded, loading them if not.

### The requester

The requester (`protocol/requester/`) is the one who asks, outside the nodes. It sends the request to every node, in pieces as a value goes ([Pieces](#pieces)), which a node puts together as it does a value's: any node may become its coordinator, and stage 0 computes from it. A piece lost is made up as a request lost is (below). It takes the tokens the coordinator hands on, and pulls those it lacks by name from the coordinator it last heard from and from a few nodes, since every node has them. It decides nothing: its messages keep no request alive, and whether the request is answered does not depend on it.

A node that knows of a request but lacks the request itself (it restarted, or was cut off when the request came) pulls it at once of the node or coordinator that first tells it of the request, which is there and takes part in it (`Pulling::pull_request_of`), and every poll period after, of the coordinators it hears, else of the other nodes of its shard (`Pulling::pull_request`). If the request is lost in flight to every node, the requester's own pulls of the tokens bring it back: a node asked for the tokens of a request it does not know learns of it, not as the request's start, and pulls the request of the requester (`Pulling::pull_request_of`). Stage 0, which computes from the request, waits for it besides as for any input, and pulls it as it pulls any value. Whom to ask is delivery's choice, as for every value: the rules say only who can have it.

### What it takes

A request goes on while every shard can have a node and one more node can hold its coordinator: at least S + 1 nodes, with every shard stored by one of them. With S + 1 nodes some node can always be spared: the S shards need one node each, and the one more is on no shard, or on a shard with another node, one of which can be spared. Several requests at once take one more node for each device their coordinators are on, and their orders of succession put their coordinators on different devices: with S + 1 nodes, the second request's coordinator may take the node a lost shard needed.

## Where a shard's KV cache comes from

A node gets a KV cache of a request in one of two ways:

- **The attempt's start.** A node without a KV cache takes the attempt's start as soon as it is ready. In an attempt from the beginning that is the empty KV cache, which every node has. Otherwise it is the attempt's checkpoint of its shard: its own, read from its storage, or one it pulls from a location (the coordinator names its shard's locations in its polls). While it reads or pulls the start its record says it can progress, as it will once it has it; if every location there says it has none, its record says it cannot.
- **Catching up.** A node of the same shard farther on in the attempt gives its KV cache (`kv_cache_transfer`, below). A node asks for one when it has no KV cache, when its KV cache cannot progress, and when, waiting, its KV cache has gone on by no step for a poll period while a node of its shard is farther on (since its last step or since it took the KV cache: not since its wait began, which the head's input of each step begins again on a stage before the last).

Nothing else: a node never goes on from a checkpoint by itself. A node whose next step's value is lost says in its record that it cannot progress, and stays where it is: once every node of its shard is so, the shard is stalled, and the coordinator recomputes ([Recompute](#recompute)). A shard's new node, while it loads the shard, already asks for what the first step from the attempt's start needs: the step's input, and the other shards' partial sums of its first all-reduce (or their sum), and it takes what comes. Loading takes longest, so the decision is not left until the node is ready: if those values are gone, its record says it cannot progress, and the coordinator recomputes while the node loads. Once ready, it takes the attempt's start like any node.

### The KV cache from a node of the same shard

A node with a KV cache that can progress gives it, taken between two steps: the KV cache alone. So a node assigned to a shard, or restarted with empty memory, catches up without a recomputation as long as one node of its shard still has the request. The values the giver made stay with it, and are pulled from it by name like any value. A KV cache packed again by the same node at the same step is the same bytes, so its pieces make one with an earlier copy's.

### Checkpoints

Without checkpoints, a recomputed request starts again from the empty KV cache. With them, it starts from the completed checkpoint. The node's side is in `protocol/node/node_kv_cache.cpp` (with `kv_cache_chain.h`, `kv_cache_state.h`, `kv_cache_source.h`, `request_delivery.h` (`CheckpointReplication`) and `stored_checkpoints.h`), the coordinator's in `protocol/coordinator/` (`decisions.h`, `node_view.h` and `coordinator.cpp`).

- **When.** A checkpoint of a shard is its KV cache after a step; which steps get one is a policy (`Policies::checkpoint_due`). It is taken at the prompt's last step, then every `checkpoint_every` generated tokens, and within the prompt every `checkpoint_every` chunks (`prompt_checkpoints`), at the same steps on every shard.
- **Where.** A node of the shard takes a snapshot between two steps and keeps it, and sends copies to the nodes whose storage holds the shard, so that it leaves the shard. The shard's ready nodes that are alive share the copies: in their order by number, the i-th of n sends to the storage locations i, i + n, and so on, so that the copies leave over n links. A node's link serves its copies one after another in the order they began, behind everything else it sends, so that one whole copy is out of the shard as soon as the link allows: shared, a copy to each of s locations of each of k checkpoints would get 1/(s k) of what the link has left, and none would be whole until all are. A copy begins once none before it has pieces waiting, so one whose location asks nothing holds back none of the others. Its storage may refuse one when too many wait to be written (`checkpoints_unwritten_max`).
- **How many at once.** Checkpoints can come faster than a copy travels, so copies are bounded at both ends, by the bytes each end holds, and what a node holds of them does not grow with time or with the layout's size. A node holds the bytes of at most two checkpoints it gives (`checkpoints_given_most`), for its copies and for the nodes that pull them alike: the newest's, and the one before for a storage location still taking it. Pulled one more, it gives it in its turn ([Giving in turn](#giving-in-turn)), as a shard's holder does its ranges: the puller is told it is in flight till about then, and waits for it. It counts the bytes it holds (sent lately, or being read), not what the storage locations ask: a storage location that asks nothing may be taking the copy slowly, or may hold it already, or keep it not, and the node cannot tell which. A storage location takes a copy only if its storage has room for it after what waits to be written and the copies already coming in (`NodeStorage::checkpoint_room`). Otherwise it drops the copy's pieces and does not ask for the rest. So, as with a slow storage, a slow link keeps fewer copies, not more memory.
- **Locations.** Every node holding a checkpoint, written or not, is one of its **locations** and gives it to whoever asks. In answer to a poll, a node lists the checkpoints it holds and whether its storage has written each: only a written one outlives the node's restart. The coordinator tells a node with no KV cache of the attempt where the locations of its shard's start are, up to `locations_most` of them, those that answered its latest poll first.
- **The completed checkpoint.** The coordinator's completed checkpoint is the greatest step that every shard has a written checkpoint of, on a location that is alive and not suspect, and whose token the coordinator has (a step of the prompt gives none). It only rises, also across attempts. A recomputation starts from it when every shard has it written on a location that is alive; else from the empty KV cache.
- **Dropping.** A node keeps a request's checkpoints at the completed checkpoint and after it (one of them may become the completed one), and the attempt's start; the rest go. All go when the request is done or expires.

A checkpoint is read from storage off the node's main loop (`NodeStorage::checkpoint_read`), so a slow storage holds up no message and no step.

## A shard's weights and the tables

What a node's storage holds besides checkpoints, and gives other nodes: the weights of the shards it stores, and with a shard of a stage that reads tables, those tables. Both are the same bytes on every node that holds them, so a taker may have them of any of those nodes.

### Shards

A node assigned to a shard its storage does not hold pulls the shard's weights into its storage, then loads them from there, as any shard (`protocol/node/delivery/shard_pulling.h`). The weights go in **ranges** (`v_shard`, W(q, r)): as much as one holder has in flight to its taker over the longest round trip, in whole pieces, and 64 KiB at least (`Link::shard_range_bytes`). The taker pulls different ranges of several holders at once, as many as its link down takes at their links up's rate (`Link::bulk_holders`), each range of one holder, two in turn of each: as one comes whole, the next is begun. Its pieces are known before any comes, so they are asked from the first, at the taker's pace (the link down's window, shared with the checkpoints and KV caches it pulls). The holders are the nodes that store the shard by the layout and those ready on it. A holder that does not hold it says so and is passed for another; one that gives the range in its turn says about when, and is waited for till then ([Giving in turn](#giving-in-turn)); one silent since a range's pieces were asked, or since the time it said, has the range begun again of the next. A range whole goes to the storage, two at most waiting to be written; once every range is written, the storage holds the shard (past a restart) and the node loads it. With no holder alive for `failure_timeout_ms`, the node goes back to its home shard, as when a load fails. What a taker holds of a shard is so a few ranges, whatever the shard's size.

A holder reads a range of its storage when asked (off its loop, `NodeStorage::shard_read`) and gives the pieces asked, in the bulk lane of its link up. It gives at most two ranges at once, a range being given until each of its pieces has left its link up; another waits its turn, its taker told about how long ([Giving in turn](#giving-in-turn)). So what a holder holds for takers is the same however many ask, and its link up does not idle while one waits. A piece asked again after its range's bytes went is read again.

### Tables

A stage whose layers read the token embeddings or the PLE n-gram table reads a few rows of them a token (`model/tables.h`; `Layout::table_stages`). A node holds a stage's tables when its storage holds a shard of that stage by the layout. A node on such a stage that does not (it was moved there) has each step's rows of one that does (`protocol/node/delivery/table_rows.h`): a step begins with its rows (they go to the compute side with its job), and its input is not taken until they are here. They are asked of one holder at a time, in the one order, with the step's tokens and the tokens before them that its rows are of (the PLE table's n-grams), so the giver needs nothing of the request. Those generated tokens are the asking node's to hold: a token pushed may not come (a node loading its shard is pushed none), so the step waits for the ones it lacks, which the node asks as it asks the step's input (`Computing::input_here`). They are no input of the protocol's: a node's record says the input alone. The giver reads them of its storage (off its loop, `NodeStorage::rows_read`) and answers in pieces, in lane now: a step waits for them. What is missing of them is asked again of the same holder; a holder that gives none is passed for the next, and so is one silent for `ask_after_ms` since the ask, or since the time it said it gives them in its turn. With no holder alive for `failure_timeout_ms`, the shard cannot be computed here: back to the node's home shard, as when a load fails. A node reads at most two steps' rows for others at once (`rows_reads_most`), and reads one more in its turn, as soon as a read ends ([Giving in turn](#giving-in-turn)), its taker told about when (each read before it as long as its last). The rows are not values: no value is made of them, and nothing of them is kept past the step they are for.

## Making it fast

None of what follows is needed for correctness. Each part saves time, and most can be switched off to measure how much ([Settings](#settings)).

| part | switch | where in the code |
|---|---|---|
| [pieces](#pieces) | — | `pieces.h`; a node's `delivery/transport` sends them, `values/value_store` puts them together |
| [pushing](#pushing), and pushing to the late | `pushing` | who: `pushing/pushing_nodes.h` (`TensorParallelGroups`); sending, and the late: `pushing/pushing` (`LateReceivers`) |
| [parity](#parity), and a value of one datagram from two nodes | `parity`, `datagram_copies` | `pushing/pushing_nodes.h`, `pushing/pushing` (`send_in_turn`), `pieces.h` |
| [slices](#slices) | `slices`, `slices_save_ms` | the slices as values, and whether an all-reduce goes in them: `value_roles` (`ValueRoles`; `AllreduceForms`, by the compute side's sizes and `device::allreduce_in_slices`); its plan: `step/step_computation` |
| partial sums kept before their all-reduce | `early_partials_kb` | the loop's scheduling (`Policies::early_room`) |
| [the output head through partners](#the-output-head-through-partners) | — ([Settings](#settings)) | `model/shard` (the rows), `value_roles` and `protocol/layout.h` (`head_from`), `step/head` (`HeadRows`) |
| [in flight](#in-flight) | — | `link.h` (the link up), `delivery/transport`, `delivery/bulk_pulling` (a window at a time) |
| [asking through a third node](#asking-through-a-third-node) | `relay`, `relays` | `relay.h`, `delivery/transport`, the coordinator's `send` |
| [a KV cache from a node of the shard](#the-kv-cache-from-a-node-of-the-same-shard) | `kv_cache_transfer`, `catch_up_hint` | `delivery/request_delivery` (`KvCacheTransfer`), `delivery/bulk_pulling`, `delivery/pull_serving` |
| a silent node's neighbours asked | `ask_neighbours` | `coordinator/node_view` |
| [requests in their prompt at once](#requests-in-their-prompt-at-once) | `prompts_at_once` | `node/prompt_admission` |

Paths are under `protocol/`, and a node's under `protocol/node/`. By what each changes in the model, the parts are of three kinds, and each meets the protocol's core where said here:

- **The shape of a step's values** (slices, the output head through partners): which named values a step makes. The value graph (`value_roles`) says it; every rule speaks of values by name, and holds whatever the graph. Whether an all-reduce goes in slices reckons with how pushing sends them (`step/step_computation`), the one place outside pushing that reads its settings (`tests/layers.py`).
- **What comes unasked** (pushing, parity, pushing to the late): a mechanism the model does not have, with state, messages and a plan of its own. It is a layer over the core, `protocol/node/pushing/`, and the core neither includes it nor reads its settings (`tests/layers.py`). It knows it only as `Pushes` (`delivery/pushes.h`), which pushing implements with its conclusions: what should have come unasked and is missed (pulled at once), the parity that makes it up still to come (waited for), whose link up is busy with it (asked last), whether the sum whole comes in place of an all-reduce's partial sums (to a hot standby); the core tells it the evidence that a push misses a node. A node's record carries one number for pushing (`RequestStatus::for_pushing`: how late the node is, or that it is catching up), which pushing alone reads. With pushing off nothing comes unasked, and a value is pulled once it has been waited for long enough.
- **Choices the model leaves open** (when a value is asked for, whom first, when a node catches up, how fast it pulls in bulk, how many prompts at once, how many early partial sums it keeps, a silent node's neighbours asked, a promise to say when a value asked about is made, which node sends a checkpoint's copies to which storage location): each is made where its step is taken, those that say when a transition happens as policies the loop's scheduling asks by name, and every choice is right, since a value is lost only once everyone who can have it was asked. A checkpoint's copies themselves are the model's (`Save` to another node's storage). How a message gets there (pieces, through a third node) is the transport's, under the rules.

### Pieces

Every message is one datagram. Its data is at most `datagram_max`, 1104 bytes: the least MTU every path carries, IPv6's 1280, less the IP and UDP headers (48 bytes) and two message headers of 64 bytes, so that a message passed on through a third node ([below](#asking-through-a-third-node)), wrapped with a header of its own, still fits one datagram. A list that grows with the network (a record's names and its neighbours', a pull's items) goes in as many messages as it takes, each whole (`record_msgs`, `pull_msgs` in `msg.h`). A value larger than a piece (`piece_max`, 1102 bytes, so that its parity, a piece and two bytes more, is a message too) goes in **pieces**, each with the value's name, its number and the count; so does the request itself. A node puts them together in whatever order they come. A lost piece loses only that piece, which is pulled by itself.

### Pushing

Pulling every value would cost a round trip each time, so the nodes **push** each value they compute to the nodes that will need it (`pushing`). Each stage's nodes form **tensor-parallel groups**, one node of each rank, that do the stage's all-reduces among themselves; the nodes left over are **hot standbys**:

| value | pushed by | to |
|---|---|---|
| a partial sum whole, its slices, a slice of the sum | every node in a group | its group's nodes of the other ranks |
| a partial sum of the handoff, whole or its slices | every node in a group of the stage before | the same group's nodes of the next stage that take it (whole: one of each rank; slice s: the one of rank s) |
| the sum whole | the shard's nodes in groups | the shard's hot standbys, each from one of them |
| what a stage hands on, the head's input and partial sums, tokens | the giving shard's nodes in groups | each node of the taking shard (stage 0's, for a token), from one of them; a value of one datagram twice, from the next of them too, or from the same one at the end of its run |
| tokens | the first of the shard's nodes in groups | the coordinators |
| checkpoints | the shard's ready nodes, each to its share of the locations | the shard's storage locations |

Within a group each node sends what it makes for the stage to P − 1 nodes: one round of the all-reduce, and the least any node can send in it. There is no multicast ([The network](#the-network)): a node's pushes go one by one and cost its link up once each. A shard's nodes are put in an order: the **candidates** first, then the rest; each in the layout's order (the nodes whose home the shard is, by replica, then the nodes moved to it, by number). A stage has as many complete groups (m) as the fewest candidates any of its ranks has: the first m nodes of each rank, the i-th of each in group i. The rest are hot standbys. They compute as the others do, so their KV caches stay warm, push nothing for the stage, and are each handed the sum whole (which stands for the partial sums) by a node of their shard in a group, a trip after the group's nodes have it. A value one shard hands another goes to the taking shard's i-th node from the (i mod n)-th of the giving shard's n nodes in groups. A stage with no complete group gives from its candidates; a shard with no candidate, from any of its nodes (the head's partial sum of a stage before the last needs no KV cache).

Because the groups are formed again from the evidence, a stage keeps every group complete however many nodes are killed, as long as each rank has a candidate; and because they change only on evidence (a node failed, or its record says it cannot progress; one catching up only goes after the others of its shard), they stay as they are while nothing fails. Fixed groups would not: with five nodes a shard and half of them killed, every rank of a 16-rank stage keeps two nodes only 3.6% of the time ((26/32)^16), and the node left alone in its rank would send an all-reduce to about 39 nodes, 2.6 times a complete group's 15. Each node works the groups out of its own records; while two nodes' records differ, a value is pulled now and then.

The **candidates** are the shard's nodes that are there (not failed: [Evidence](#evidence)) and whose record of the attempt says their KV cache can progress (a node takes itself by what its record tells, as the others take it, so that the groups agree); a node with no record of the attempt yet counts, so the groups stay the layout's until the evidence says otherwise. A node catching up (it took the KV cache of a node farther on) starts from a step its shard has passed, so its pushes would come late: it is put after the other candidates of its shard, a hot standby wherever its rank has more candidates than the stage has groups. Left out of the candidates, a shard whose nodes all catch up would leave its stage no complete group: nothing pushed within it, every step's input pulled whole, and so its nodes catching up for ever. Taking the attempt's start from a checkpoint is no catching up: every node of the attempt starts there. The compute nodes are all of one kind, so none is slow by its make; ranking the nodes by how late each is would take their records every poll period, and is left out: a value whose push is late is pulled. Values are pushed only to nodes that are there: ready on their shard by the directory, and not failed (`Contacts::alive`); a node not heard from pulls what it lacks.

Pushing is a hint, not a decision: if two nodes push, the same bits arrive twice; if none does, the value is pulled. A node also pushes where the evidence shows pushes are not arriving (**pushing to the late**): to a node that showed a push did not arrive, for the next two poll periods. When most of a value's takers show it, the node pushes to all of them.

### Parity

A value in pieces is followed by a parity datagram: the pieces' bytes XORed together (`parity`). It shows that every piece was sent, and rebuilds any one lost piece without a pull. A node sends a value's pieces **interleaved** across its takers: the first piece to each of them, then the second, and the parities last. A round ends with its last datagram, so the order does not change when it ends, but a burst of losses on the sender's link takes one piece from each taker rather than several from one, and the parity makes each up. Without parity, at 1% loss most steps of a 16-node stage would have some node waiting for its link to go suspect.

A value of one datagram has no parity: it comes twice instead (`datagram_copies`), from the first of the giving nodes and the next, and the sooner is taken. Where the giving shard has one node in groups (a stage left with one complete group, after many nodes are killed), that node sends it twice: the second at the end of its run, after its datagrams to every other taker and the parities. A copy sent at once would go with the first, since a wired network's losses come in bursts, when a queue overflows; sent a run later, a burst takes one of the two only, as with the pieces. From another node it takes another path, and survives its sender's failing too. Each copy costs the taker's core a datagram more ([compute.md](compute.md)), which the slicing reckons (below). The loss of both shows when something their senders made later arrives from them (for a slice of a partial sum, the sender's slice of the sum), and the value is pulled then: a node's datagrams to another keep their order, so what it sends after its run comes after the copy. In the simulator at 512 nodes (14 stages of 16 shards, 1% loss), a token took 36% longer with one copy (8.12 s against 5.98); with the second copy only from another group, a quarter of the nodes killed left most stages one group and no second copy, and a token took 8.58 s; with it sent again by the one node, 6.34 s.

### Slices

At an all-reduce, a partial sum has two parts: the node's **own** bytes, its share of a value being put together, which the others take as they are; and the part to be **added**. Where it saves time, the added part goes in P slices: slice s goes to the nodes of rank s, which add slice s of every partial sum and give the stage that slice of the sum (a reduce-scatter, then an all-gather). The slices of the sum are bit for bit the slices of the whole sum. Slicing costs one more trip, and every slice is a datagram the node's core takes in and sends however small, so it is used only where it ends the all-reduce sooner on its busiest node (a node in a group, with the copies and parities it sends): the longer of its link's busier way and its core's datagrams, at what the device's core spends on each (the plan's `core` line), plus a trip a round (`Link::delay_ms`, the plan's `link_delay_ms`: 20 ms one way on the study's network), by more than `slices_save_ms` (0). Every node reckons alike: of a step's tokens and the bytes a token of the stage's partial sums, which the compute side tells once, before any shard loads (`ComputeSide::allreduce_bytes`). So a node still loading its shard asks of a partial sum in the one form its all-reduce goes in. On the study's network (20 ms one way), at 16 shards a stage: a decode step's all-reduces in slices (a node's partial sum 8 KB: 15 slices of 512 bytes out and 15 of the sum, each a datagram sent twice, 60 datagrams each way and a trip more, against 135 datagrams each way and 59 ms of its link up whole), but the PLE layer's whole (544 bytes, one datagram, its 32 bytes to add too few to slice); a prompt's chunk's in slices (64 KB a node), its handoff's too (`tests/protocol/node/step/step_computation_test.cpp` works them out). At 2 shards a stage, none (a node's links would carry as much, and a trip more). The handoff ([below](#the-handoff)) gains more by slices: its adders, on the next stage, have none of its bytes of their own, so whole each takes every shard's partial sum, P of them, against about two in slices; at 3 shards a stage a chunk's handoff goes in slices where the stage's own all-reduces do not.

### The handoff

A stage before the last ends its step with an all-reduce (its last layer's experts), and the next stage needs that sum before anything else. Adding it on the stage and then handing the stage's output on would cost a round within the stage and a trip more to the next. Instead the stage **hands its last all-reduce off** (`handoff_allreduce`), with several shards a stage: each node hands on what every node of the stage has at that point (the layer's residual and its weights for the combine, 16 bytes a token more than the output), as soon as it has it, then gives its shard's partial sum of the all-reduce, and ends its step without waiting. The next stage adds the partial sums, whole or in slices as any all-reduce, as the first all-reduce of its step, and combines the sum with what was handed on before its first layer. The bits are those of the all-reduce on the stage before: the same partial sums, added in the order of their shards, combined the same way, on another node. A step's input on the next stage is so what the stage before hands on and its handoff ([Compute](#what-a-node-does)). A node keeps its partial sum of the handoff as long as what it hands on: no node of its stage ever holds the handoff's sum, which stands for it on the next stage only. With one shard a stage there is no all-reduce, and the stage hands its output on at the step's end.

### The output head through partners

Every shard holds rows of the output head, so a step that needs the head has one more all-reduce, across every shard. Each stage g before the last has a **partner**, the last stage's shard of rank g mod P (`head_from`). The partner passes the head's input to its stages, each node scores its rows between its own steps (`ComputeSide::head`) and sends its best word and score (8 bytes) to the partner, and the last stage's all-reduce picks the best of all: the highest score, and on a tie the lowest word. This keeps every shard's neighbours few, however large the network. The rows need the shard's weights, not a KV cache of the request: a ready node that holds no KV cache, a lost shard's new node with none to take say, still waits for and pulls the head's input of a step whose best word it promised, so the step's token does not wait for the shard's KV cache.

### In flight

Everything a device sends, its node's and its coordinators' alike, waits in one queue, its **link up** (`Uplink`, `protocol/link.h`), and leaves at the link's rate. The queue lets go what the link takes within one **segment** (1 ms) and asks to be woken half a segment before the link is free, so the kernel holds about a segment: a node's send buffer is two segments (46 datagrams at 20 Mbit/s, as many of the smallest as two segments carry and two more), whatever the network's size or how much is sent at once, and what waits beyond that waits in the protocol's order. An endpoint's event lets its link up go at its start (what earlier events left, the link having freed some meanwhile) and at its end (what the event sent), never in between, so that what an event sends goes in that order: first what a step waits on and what is small (values, records, questions, answers, polls, assignments, tokens), as sent; then the pieces of checkpoints and KV caches, those asked for ahead of a node's pushed copies, and the copies by the order they were begun. The link never idles while something waits as long as each event that lets it go comes less than half a segment late; the link up counts the times it found itself idle so, and for how long (`UplinkCounts`, in a node's counts).

Large transfers (checkpoints and KV caches) must not slow down the values a step is waiting for. So they go **behind everything else** their sender sends, as above, and **at the pace of the node that takes them**:

- Unasked, a sender sends only the first pieces, a millisecond of its link. The taker asks for the rest, a window at a time, sized to what its own link can take in a round trip. Otherwise a node that stores several shards would receive every shard's copy at once, and the values it needs would wait behind them. Pieces asked are taken for missing and asked again only once nothing has arrived for `missing_timeout_ms` plus as long as the giver's answer takes (its last trip; before one is timed, a round trip at the latest): pieces still crossing the network are not asked twice.
- While a transfer is in flight, a question about it is answered "coming, for this much longer", so the asker does not take the sender as failed.

The protocol paces both ends itself, rather than relying on the network, so that the simulator and the real system behave alike; the runtime keeps no model of the link and sends what the protocol lets go. What it reckons of its link up holds only if the link takes what it sends no faster than its rate: so it does on the device, in the simulator and in the emulator; on the host, where the loopback would take anything at once, the protocol's own pace is the link's ([experiments.md](experiments.md#on-the-host-or-emulated)).

### Giving in turn

What a node gives of its storage (a shard's ranges, checkpoints, a step's rows of the tables) it holds while it gives it: read, then on its link up until each piece has left. So it gives a few at once (two ranges of shards, `shard_ranges_in_turn`; the bytes of two checkpoints, `checkpoints_given_most`; two steps' rows being read, `rows_reads_most`), and what it holds for takers is the same however many ask. One more asked **waits its turn** (`GiveQueue`, `protocol/node/delivery/give_queue.h`): first come, first served, each ask once (asked again, it keeps its place), and the next goes as soon as one given ends: at the start of each event of the node's, once what its link up let go makes room. One asked of what the node gives already (its bytes still on the link up, or being read) is given with it at once, since it costs nothing more held. The taker is told about how long it waits, by what waits before it: of a range or rows (`NotGiven`, `queued`), the milliseconds till its turn; of a checkpoint, that it is in flight till then, as one being read is. Meanwhile the taker neither asks again nor asks another giver, and its timeouts count from the time told, so the giver is not taken for failed.

So a holder's link up never idles while someone waits for what it holds, and what only one node holds reaches its takers in the time that node's link takes to send it to them all, which no rule can beat. Refusing instead, the taker asking again a while later, leaves the link idle between one taker's ranges and the next's ask, and the takers of that one holder wait for each other in turns of that while: in a run of 961 nodes with three copies of each shard, a node fetched a shard of four or five holders in 18 to 27 s, and of the one holder left in 503 to 555 s.

### Asking through a third node

Two endpoints that cannot reach each other may both reach a third. So a node or coordinator that has evidence the one it asks does not hear it also sends its question through a few nodes (`relays`), and the answer comes back the same way (`relay`). The evidence (`Contact::unheard_long`), for two poll periods since it first sent the other something not heard: a question unanswered directly all that time, or the other's direct word that it has not heard this endpoint though what was sent should have arrived (sent two trips, and at most two poll periods, before). Silence alone is none: what is pushed or told is not answered. A question goes through others at most once a `failure_timeout_ms`, unless a message from the other came through them within it (`Contact::relay_due`): many endpoints silent at once have failed, not been cut one way, and relaying each question would cost as much more as they are many. An answer goes back through others on the evidence alone. Only questions and their answers go this way: pulls, state requests, polls, assignments. Pushes and records go directly or not at all.

A node sends directly only to endpoints it has heard directly, and only while the other says it hears it (`Contact::hears_back`): across a one-way fault, the side whose messages are lost still hears the other perfectly. The relays are chosen in the one order among the nodes heard lately that may hear the endpoint: the node that last passed on a message from it, and the nodes on the shards next to its (k·P of them, whatever the number of nodes); those known to hear it first, then its neighbours.

### The network

The nodes are spread over a wide-area network (`Link`, `protocol/link.h`). Each reaches every other directly, through its own access link, whose way up is slower than its way down (20 and 100 Mbit/s by default), 20 ms one way between any two, with some jitter. There is no multicast, and no node is nearer than another: a value that goes to several nodes leaves its sender's link up once for each, one after another, and what a node can push in a step is bounded by its link up. Nodes fail one by one: no group of them shares a switch whose loss takes them all.

Every message is one datagram ([Pieces](#pieces)), lost, duplicated or late as the network has it. No transport under the protocol resends or orders anything: what is lost is asked again by name, as the model's network loses messages anyway. A node sends at its access link's rate ([In flight](#in-flight)) and does no congestion control: the premise, the study's network's, is that the bottleneck is each node's own access link, and that the wide-area network between the nodes is not congested.

A node's storage holds the shards of its home's block: the S homes go in blocks of at most `store` consecutive homes, as even as can be, and every node of a block stores all of its shards (`block_layout`, `protocol/layout.h`). Blocks do not overlap, so when many nodes fail at once fewer kill sets take every storer of a shard than with each node storing its home and the shards after it. Checkpoints follow the stored shards, and so do the tables (kept by the stage that reads them, `Layout::table_stages`). `survival-odds` computes the odds that a layout survives losing some of its nodes for good ([simulation/scenarios.md](simulation/scenarios.md#the-odds-a-layout-survives)).

### Requests in their prompt at once

A prompt's chunk is the most a node holds for a request. Stage 0 starts a request's first step only while fewer than `prompts_at_once` earlier requests are in their prompt, in an order every node shares: when the requester sent the request, then the request's number. A node that started a later request and then finds an earlier one waiting gives the later one back, if no node has started it yet. A request recomputed from a checkpoint within its prompt has no first step to start in its new attempt and goes on, so a node may then have one more in its prompt than `prompts_at_once`.

## The code, layer by layer

The code is a tree whose folders are the protocol's layers. `protocol/` holds the parties: a node (`node/`), a request's coordinator (`coordinator/`), the coordinators a device holds beside its node (`device/`), a requester (`requester/`); its root holds what they share. A node is in layers by the concepts of this page, a folder each, from the lowest; a file includes only the files of its own layer and of the layers below it, and `tests/layers.py` checks that it does. Reading `protocol/node/` from the bottom up is reading this page: the evidence, the shard a node serves, a value's life, the KV cache's state, the step being computed, a request on a node (its state, the specification's transitions of it, the coordinator's role a node takes over), getting values there, and the loop that hands each event to them.

The specification (`spec/integrated/`) names the same things. `spec/conformance/code.tsv` gives the place in this tree of each of its actions and definitions, one for each party that draws it, and `tests/spec_names.py` checks that each place is there, and that the trace's line of each action is written in the functions the table gives for it and nowhere else; the trace names each transition by the specification's action ([simulation/running.md](simulation/running.md#the-trace)).

A few rules keep the layers so:

- A unit holds its own state, which only its own methods change, and draws its conclusions from it. A request's units read only what they are given, and send, log and count nothing.
- A request on a node (`NodeRequest`, `request/node_request.h`) is its core, the specification's state of it at the node (the attempt, its prompt's steps, its values, its KV cache, what it waits for, the step being computed), and the evidence it heard. Only the three classes of `request/` write the core (the request's life, `RequestActions`; computing a step, `Computing`; the KV cache chain, `KvCacheChain`), and the type lets nothing else write it: their functions named as the specification's actions are its transitions, and the rest prepare them (a step's input handed to the compute side, partial sums handed on before they are added).
- A conclusion that reads several of a request's units is a function of the request whole, in `request/`: where it works from and whether it can progress (`works_from`, `can_progress_from`, `node_can_progress`), the checkpoints it keeps (`checkpoint_retention`), where its KV cache comes from (`start_source`, `fetching`, `takes_kv_cache`), what it waits for and whether it takes a value that came (`wanted`, `takes`), where a value can be and which one it waits for is lost (`locations`, `lost_value`: DeclareLost's guard, which the loop takes once the scheduling's policy has it look). Beside the request is what delivery keeps of it, with the request inside (`RequestDelivery`, `request_delivery.h`): a rule of delivery is bound to one request at a time, reads the request and writes only its own parts of that.
- A layer's rules are classes of their own that hold no KV cache. What one layer concludes that another acts on goes back to the loop, which acts on it in its order: each event is a transition, the reactions that follow it (what delivery and pushing do of a change), then the scheduling, which asks its policies by name. A reaction schedules nothing, so the scheduling, which may give the compute side work, comes last: an event on a request's data path (a value, a token or the request itself that came, a part, a sum or a step made, a KV cache or a checkpoint taken, a snapshot in) schedules that request at once, and every tick schedules each request on the node's shard besides. A policy says when, never what is right: when to ask for a KV cache, when to look for a lost value, when to take a coordinator over, how many requests are in their prompt at once, how far the steps in flight go ahead.
- What a request's units and the rules read of the node they read through one `NodeContext`, made once with the node, whose fields follow it.
- A fact that follows from one unit's state as it changes is kept by that unit's transitions (how far the last stage is, kept by `PeerRecords` as the records come, never lower in an attempt when one goes, since every event asks it several times and a walk over every node's record would grow with the network; the bytes a request's values hold, the least step of one and the stages of those the node made, kept by `ValueStore` as values come and go, since every event measures them and a walk would grow with what a node keeps; the plan of the all-reduce being computed, made by `StepComputation` where the all-reduce's shape is set, and which of the values it gathers are kept and their bytes, kept by `ValueStore` as values come and go for the names the plan gives it when it is made (`StepComputation`'s transitions are given the values kept), since every value that comes reads them; how far each sender of a value coming in pieces has passed, kept by `IncomingValue` as its pieces come); a fact that takes work across units is worked out where a conclusion uses it, not ahead for every caller.
- A unit or a rule holds only the references it uses, and a function makes one decision.

### The spec's actions in the code

The spec (`spec/integrated/Integrated.tla`) is the protocol's core. Each of its actions is one function of each participant that takes it, a node's or a coordinator's, and that function writes the action's line in the transition log; `spec/conformance/code.tsv` says where each name of the spec is, and `tests/spec_names.py` checks it, and that this table is the one it makes. The rest of the code is how the core is made to go fast and to survive: delivery, pushing, the transport.

<!-- the spec's actions, made of spec/conformance/code.tsv: tests/spec_names.py --table -->
| action | what it does | where |
|---|---|---|
| `MakePart` | a node makes its part of a step from the step before's sum and its input, when it cannot finish the step at once | `Computing::make_part` (`protocol/node/request/computing.cpp`), `Computing::make_head_part` (`protocol/node/request/computing.cpp`) |
| `Finish` | a node finishes a step: its own part and the sum (held, or added up of the other shards' parts) | `Computing::finish` (`protocol/node/request/computing.cpp`) |
| `Follow` | a node hears of a greater attempt and follows it: it drops its KV cache and its values but the tokens | `RequestActions::follow` (`protocol/node/request/actions.cpp`) |
| `TakeStart` | a node of the attempt with no KV cache takes the attempt's start (from storage, another node, or the empty KV cache) | `KvCacheChain::take_start` (`protocol/node/request/kv_cache_chain.cpp`), `KvCacheChain::take_start_from` (`protocol/node/request/kv_cache_chain.cpp`) |
| `CatchUp` | a node with no KV cache, or more than a step behind a node of its shard, takes that node's KV cache | `KvCacheChain::catch_up` (`protocol/node/request/kv_cache_chain.cpp`) |
| `Save` | a checkpoint is written to a node's storage | `KvCacheChain::save` (`protocol/node/request/kv_cache_chain.cpp`) |
| `CollectToken` | the coordinator collects a step's token | `Coordinator::collect_token` (`protocol/coordinator/coordinator.cpp`) |
| `Advance` | the coordinator raises the completed checkpoint: every shard's is in storage, and its step's token collected | `Coordinator::advance` (`protocol/coordinator/coordinator.cpp`) |
| `Recompute` | a shard is stalled: the coordinator starts a new attempt, from the completed checkpoint or the empty KV cache | `Coordinator::recompute` (`protocol/coordinator/coordinator.cpp`) |
| `Assign` | the coordinator puts a node on a shard no node serves, and the node takes it | `Coordinator::assign` (`protocol/coordinator/coordinator.cpp`), `Node::assign` (`protocol/node/node_records.cpp`) |
| `TakeOver` | a node takes the coordinator's role over, no coordinator heard of | `Node::take_over` (`protocol/node/node_records.cpp`) |
| `EarlyTakeOver` | a misjudged silence: a node takes the role over while a coordinator is up | `Node::take_over` (`protocol/node/node_records.cpp`) |
| `StepDown` | a coordinator steps down for one before it in the order of succession | `Node::step_down` (`protocol/node/node_records.cpp`) |
| `PullRequest` | a node that lacks the request pulls it | `RequestActions::pull_request` (`protocol/node/request/actions.cpp`) |
<!-- end of the spec's actions -->

### `protocol/`: what the parties share

The values' graph (`value_roles.h`, `ValueRoles`): who makes each value, who takes it, which values go together on the link, what stands for it, and who pushes it to whom; the variants that make a step faster (slices, the output head through partners) are known here only. How a request is cut into steps (`request_steps.h`); the messages, one type for each kind (`msg.h`); the settings, with a switch for each part that only saves time (`settings.h`); who holds a request's coordinator (`succession.h`); the tokens collected, the coordinator's and the requester's (`collected_tokens.h`); the checkpoints a recomputation may start from (`completed_checkpoint.h`); the one order (`order.h`); pieces, a link and asking through a third node, a node's and a coordinator's alike (`pieces.h`, `link.h`, `relay.h`); what the protocol asks of its surroundings (`io.h`); and the trace's lines (`trace.h`). Every file is listed in [system.md](system.md#protocol-what-the-actors-share).

### `protocol/node/`: a node, from the lowest layer

A unit is the node's (one on the node), a request's (one for each request the node knows), or a rule (no KV cache of its own).

**`base/`: its clock and log.**

| unit | kind | what it is |
|---|---|---|
| `NodeClock` | the node's | now, and the earliest time something is due |
| `NodeLog`, `NodeCounts` | the node's | what the node writes, its lines of the trace, and what it counts |

**`membership/`: the evidence** ([Records and the directory](#records-and-the-directory), [Evidence](#evidence)).

| unit | kind | what it is |
|---|---|---|
| `Directory` | the node's | the others' records it has, and the exchange that keeps every node's directory alike |
| `Contacts` | the node's | when each node and coordinator was last heard from, and sent to; whether each is there (heard from) or has failed (asked and not heard of within `failure_timeout_ms`), the state changed by events and logged at each flip; whose record to ask for |
| `NodeContext` | the node's | what a request's units and the rules read of the node: its number, shard and whether it is ready, the layout and settings, the clock, the directory and contacts; the one order in which nodes are asked. `Assignment` makes it |
| `PeerRecords` | a request's | the others' records of the request, how far the last stage is, and the lowest progress as the coordinator's polls tell it |
| `RequestCoordinators` | a request's | when a coordinator of the request was last heard of, here or through other nodes (the age a node's messages pass on, and the request's expiry), and the coordinators heard here; the node's place in the order of succession, and whether the request is at its start (when the node takes the role over is a policy's: `Policies`) |

**`assignment/`: the shard it serves** ([What each party holds](#what-each-party-holds), [Assign](#assign)).

| unit | kind | what it is |
|---|---|---|
| `StoredShards` | the node's | the shards its storage holds; of the one it pulls, which ranges are written or wait to be; the ranges read for others and who waits for each ([Shards](#shards)) |
| `Assignment` | the node's | where the node is: its shard (none while its device holds a coordinator) and whether it is ready; the shard whose weights it has and their phase (loading, loaded, or a home shard that failed to load waiting to load again); the coordinators its device holds; its incarnation; loading a shard; an assignment's checks; whether it can be spared for a coordinator's role. It reads no request: the loop hands it the KV caches that can progress its checks need |

**`values/`: a value's life** ([Values](#values)).

| unit | kind | what it is |
|---|---|---|
| `ValueStore` | a request's | its values, from a value's coming or making here to its going: the values and tokens it made or took, and how long each stays (retention); the bytes they hold, and the stages of those it made; which copy of a value each is |
| `ValueAnswers` | a request's | what the nodes asked about the values it waits for answered in this wait (`MissingValue`): the evidence a value is judged lost by |
| `ValueWait` | a request's | what the request waits for and since when, and whether a value it waits for is lost |
| `lost.h` | rule | whether a value waited for is lost: every node that can have it has answered, none with it, and its shard is past it ([Pulling a missing value](#pulling-a-missing-value)); and whether the checkpoint pulled to start from is |

**`kv_cache/`: the KV cache's state** ([Where a shard's KV cache comes from](#where-a-shards-kv-cache-comes-from)).

| unit | kind | what it is |
|---|---|---|
| `StoredCheckpoints` | the node's | the checkpoints its storage holds, and those being read |
| `KvCacheState` | a request's | the KV cache the compute side holds, after which step, and the snapshot of it being taken (one at a time, for a checkpoint or for a KV cache); which step's checkpoint the snapshot being taken is for (which steps get one: `Policies::checkpoint_due`) |
| `KvCacheSource` | a request's | where its KV cache comes from: the attempt's start, its own checkpoint or one it pulls, and whom it pulls it from (the locations it was told of) |

**`step/`: the step being computed.**

| unit | kind | what it is |
|---|---|---|
| `StepComputation` | a request's | the step on the compute side and its all-reduces (`AllreducePlan`) |
| `HeadRows` | a request's | on a stage before the last, the head's rows it computes for the last stage |
| `HeadDemands` | a request's | the steps whose head's input the stage's partner asked this node's partial sum of the head for |

**`request/`: a request on the node** ([What a node does](#what-a-node-does), [The coordinator's role](#the-coordinators-role)).

| unit | kind | what it is |
|---|---|---|
| `NodeRequest` | a request's | the request's core, which only the transitions below write, and its evidence (`RequestEvidence`: its coordinators, the others' records, the answers to its pulls, the head's inputs asked for, the completed checkpoint, where its start is) |
| `RequestActions` | rule | the transitions of a request's life: learned, its prompt pulled, a value or a token taken, Follow, a lost value declared (its guard its own), its KV cache lost, given back for room, its values dropped, its end |
| `KvCacheChain` | rule | where the KV cache comes from and the transitions of the chain: the attempt's start taken (TakeStart), a KV cache taken from a node of the shard (CatchUp), a checkpoint saved (Save) and kept, the completed checkpoint heard, a snapshot taken |
| `Computing` | rule | what a request waits for, whether it takes a value that came, a step begun on its KV cache and input, its all-reduces gathered and summed (MakePart, MakeSum), the head's rows, a step done (Finish) |
| `locations`, `lost_value` | definition | where a request's values can be (its locations: first, the makers on the shard it comes from and this node's shard; wide, everyone who can have it), and the first value it waits for that is lost by their answers |
| `CoordinatorRole` | rule | whether the node can take its request's coordinator's role over (TakeOver's guard; when, once it can, is a policy's), what its coordinator starts from, whether its coordinator steps down |

**`delivery/`: delivery, getting values and KV caches to where they are taken** ([Pulling a missing value](#pulling-a-missing-value), [Making it fast](#making-it-fast)). A push is a hint: what is right depends on none of it, only on what gets there.

| unit | kind | what it is |
|---|---|---|
| `Transport` | the node's | a message in flight: whole, in pieces, through a third node, at the pace of the node's link; an answer back the way its question came |
| `Receiving` | a request's | what of its values is coming in pieces and what is missing; the pull of each one's pieces node by node (`PiecePull`); the node asked for each; when each last came |
| `Promises`, `Sent` | a request's | the nodes promised each value, told when it is made; where each value it keeps went from this node (`ValueDestinations`), of the copy kept |
| `AskedPeers` | a request's | whom it asked in this wait and how they answered, whether everyone who can have it was asked and has had the time to answer |
| `PeerArrivals` | a request's | what came straight from the others: how far each has made, this stage's all-reduces told |
| `KvCacheTransfer` | a request's | a KV cache given to a node of its shard, both sides: who asked it of this node, what it gave, and when each node asked (which pushing reads: a node that asks is catching up); when this node asked for one, whom, and the one said to be in flight |
| `CatchingUp` | a request's | whether the node, having taken a KV cache, is still catching up, and whether its record has said it caught up |
| `RequestDelivery` | a request's | the request as the node has it, and beside it what delivery keeps of it: what of its values is coming, the promises, where each value went, whom the wait asked, the KV cache given and asked for, catching up, the checkpoints' copies, what it last said for pushing |
| `value_msgs.h` | rule | the message a value goes in from this node, pushed or given, and where this node's sending of it went |
| `CheckpointReplication` | a request's | a checkpoint's copies to its storage locations off the shard: which goes now, to which locations still, those in flight |
| `Pushes` | pushing's | pushing as the core sees it, in its conclusions: what should have come unasked and is missed, the parity that makes it up still to come, whose link up is busy with it, who sends a checkpoint's copies; and the evidence that a push misses a node. Pushing implements it; the loop hands it to the rules that pull, answer pulls and send copies |
| `OwnRecord` | the node's | what the node says of itself, from where it is and from each request, and to whom: its neighbours on news of it, and once more a poll period later (and, of the values it made on a stage it left, that stage's nodes and the next's), a node that became ready, a coordinator whose poll it answers; a "no" to a pull carries it too. It sends nothing: the telling is the records exchanged (`RecordExchange`). Above a request's units (it reads each request), below the rules (which say "no" with it) |
| `CheckpointCopies` | rule | sends a checkpoint's copies to the storage locations off its shard, as pushing says which node and to which (the model's `Save` to another node's storage) |
| `PullServing` | rule | answers a pull: the value or its pieces, a checkpoint the storage holds (read for it, then given: `BulkGiving`, which gives a shard's ranges too), the node's record, a promise, kept once the value is made; gives a KV cache |
| `BulkPulling` | rule | asks for a checkpoint's or a KV cache's pieces a window at a time, at the node's pace; whom a checkpoint is asked of; asks the nodes of its shard for a KV cache |
| `ShardPulling` | the node's | a shard it is to load, pulled into its storage of the nodes that hold it, in ranges, several holders at once ([Shards](#shards)); its pieces asked by `BulkPacing` with the requests' |
| `TableRowsPulling`, `TableRowsGiving` | the node's | on a stage that reads tables it does not hold, a step's rows of them asked of a node that holds them; on a node that holds them, those read for others ([Tables](#tables)) |
| `PullTiming` | rule | by the evidence of where a value waited for is (made, missing, still coming), whether it is pulled now |
| `Pulling` | rule | asks for the values a request waits for, in the one order, of their locations, first or everyone; pulls the request itself, which every node needs |
| `RecordExchange` | rule | this node's record told (to its neighbours on news, in answer to a poll, to an assignment it refuses), a silent node's record asked for, the directory's anti-entropy, the records a node that became ready is told (at this node's turn among its neighbours), a record learned into the directory |

**`pushing/`: pushing** ([Pushing](#pushing), [Parity](#parity)), what comes unasked ([Making it fast](#making-it-fast)): a layer over the core, which knows it only as `Pushes`. The loop hands it what the node made, and tells it of a request's end.

| unit | kind | what it is |
|---|---|---|
| `LateReceivers` | a request's | the nodes a push did not reach, pushed to as late |
| `pushing_nodes.h` | rule | the tensor-parallel groups and who pushes what a shard makes to whom by them, where a value goes, whether a node is catching up (`TensorParallelGroups`, `route`, `catching_up`; the groups kept while what they are made of is unchanged, `GroupsMemo`): the nodes push by it and the takers wait by it, and only what is changed for speed changes it |
| `Pushing` | rule | sends what the node made to those who will need it, unasked, with parity, in slices and interleaved; holds each request's late receivers; implements `Pushes`, from what came and from the groups |

**The root: the loop.**

| unit | kind | what it is |
|---|---|---|
| `Policies` | the node's | the choices the model leaves open, each a named question with its setting, asked by the scheduling alone: when (catching up, looking for a lost value, taking a coordinator over, and the wait for that, by request; taking a checkpoint) and how much (requests in their prompt at once, the steps in flight, early partial sums, a checkpoint copy's room). Speed meets the core here; the core reads none of it |
| `Node` | the node's | the loop (`node.h`): each event's transition, the reactions that follow it, and the scheduling with its policies; the node's own transitions (Assign, TakeOver, StepDown), which change where the node is and so every request on it; its files go by the kind of event: `node.cpp` (events in, the tick, a request's life), `node_records.cpp` (records, assignments, loading, the coordinator's role), `node_values.cpp`, `node_compute.cpp`, `node_kv_cache.cpp` |
| `NodeChecks` | rule | what must hold of a node after every event, checked by whoever drives it (the simulation, the tests); it reads the node and decides nothing |

### `protocol/coordinator/`: a request's coordinator

In layers too: its view of the nodes, the two decisions, then the coordinator itself.

| unit | kind | what it is |
|---|---|---|
| `NodeView` | the coordinator's | each node's newest record (`ViewEntry`), when it was last heard of (and the latest neighbour that said it heard it), and whether it has failed: asked and not heard of within `failure_timeout_ms`, the state changed by events and logged at each flip; the nodes by the shard they are on |
| `View` | the coordinator's | a period's view: the newest records of the nodes that are alive, and when it was taken, as of which a node has failed or is suspect |
| `PollSchedule` | the coordinator's | when each node is polled, and the locations of the attempt's start the polls tell |
| `decisions.h` | rule | of a period's view: the greatest attempt, the last stage's step, the lowest progress (`greatest_attempt`, `last_stage_progress`, `lowest_progress`) |
| `ShardSummary` | the coordinator's | each period's summary of the shards from its view, on which Recompute decides: which are stalled and still needed, what is written where, and the completed checkpoint |
| `Assignments` | the coordinator's | the assignments sent, and whom to send where |
| `Coordinator` | the coordinator's | the loop: polls (each shard's representative, a shard in doubt whole), collects the tokens and hands them on to the requester, makes the two decisions, sends |

**A device** (`protocol/device/`): `Device`, the protocol of one device: its link up, which everything the device sends waits for, the coordinators it holds, its node, each made with the others it calls, in that order; the runtime and the simulation each make one for a device and give it its events. `CoordinatorRoles` is the coordinators a device holds beside its node. It makes one when its node takes a role over, gives each the messages to the coordinator endpoint of its request, and ends one when it is done or when its node steps down. The node asks it only through `CoordinatorRoleHost` (`protocol/io.h`), so a node's code and a coordinator's still include nothing of each other.

**A requester** (`protocol/requester/`): `Requester`, which sends the request to every node, takes the tokens, and pulls those it lacks.

"In flight" is not a unit of its own: the sender's side is its link up (and a checkpoint being read), the taker's is where the taker waits for it (the missing value, the value coming, the KV cache it recovers).

## Settings

The protocol's settings are `Settings` in `protocol/settings.h`, set by name: `set <name> <value>` in the plan file, or `--set name=value` to `experiments.run` and `simulate`. Each default says where it comes from: derived (from the link, the layout or a node's memory, as a run starts: `derive_times`, the budget), chosen (an engineering choice, for the reason given), or not yet derived (the value the earlier runs on a rack network settled on, to be derived from the network's and the nodes' facts).

| setting | default | what | where the default comes from |
|---|---|---|---|
| `poll_ms` | 1000 | the poll period: a node tells its news once more, sends its digest, and asks for the records of silent nodes it relies on; a coordinator polls | chosen: a decision waits at most a period, and a period costs a poll a shard |
| `failure_timeout_ms` | 4000 | asked and not heard of this long: failed (a request's coordinator not heard of this long: taken over) | not yet derived: the longest a node alive takes to answer (a round trip, its core's queue, its longest compute or storage wait), and a margin |
| `missing_timeout_ms` | 20, or more from the link | nothing awaited arrived this long: pull what is missing, ask about what has not come. The nodes that make a value make it within this of each other (the one that pushes it sends more, and is later). Unless set, more where the network puts more between two pieces of one value to one taker: the jitter's span and the most datagrams a node's run puts between them (a partial sum's slices to the other ranks, each `datagram_copies` times), at the link's rate up | derived from the link: the jitter's span and the datagrams a run puts between two of a value's pieces |
| `trip_ms` | from the link (24) | a message from one node to another has arrived by then. A node none of whose answers has been timed yet is waited for twice this (a round trip); a value pulled whole this long after it was made (plus its bytes at `trip_mbit`) shows a push did not arrive. Unless set, one way and the jitter's span | derived from the link: one way and the jitter's span |
| `ask_after_ms` | 500 | an input or a token not known to be made is asked about after this long | chosen: asked sooner, the push answers most of the questions anyway |
| `retention_steps`, `steps_in_flight` | 16, 16 | decode steps: values kept until the low watermark is this many steps on (retention); stage 0 at most this many ahead of the last stage | chosen, within a node's memory (the budget checks it) |
| `retention_chunks`, `chunks_in_flight` | 16, one a stage | the same for a prompt's chunks; a node takes the most that fit its memory, up to these. One chunk in flight a stage keeps every stage busy, short only of a chunk's trips between stages when the stages are equally fast | derived by the budget: the most that fit, up to these |
| `chunk_len` | 8 | tokens in a prompt chunk | chosen with `chunks_in_flight`, by a node's memory |
| `early_partials_kb` | 1024 | partial sums that arrive before their all-reduce, kept up to this much | chosen, within a node's memory (in the budget) |
| `datagram_copies` | 2 | copies of a value of one datagram, from different nodes where the giving shard has them in groups (it has no parity: a lost one is pulled once its copies are missing too) | measured: with one copy a token took 36% longer, at 512 nodes and 1% loss ([Parity](#parity)) |
| `slices_save_ms` | 0 | slices are used only where they end an all-reduce this much sooner on its busiest node (negative: wherever they can, to test; one no saving reaches: every partial sum whole) | chosen: slices wherever they save anything |
| `trip_mbit` | from the link (20) | a value pulled whole `trip_ms` after it was made, plus its bytes at this rate, shows a push did not arrive. Unless set, the link's rate up | derived from the link: its rate up |
| `checkpoint_every` | 16 | generated tokens between checkpoints (0: none) | not yet derived: a checkpoint's cost (the snapshot, its write, its copies on the link up) against the steps computed again after a fault |
| `prompt_checkpoints` | on | checkpoints in the prompt too, every `checkpoint_every` chunks | kept to measure what it saves |
| `prompts_at_once` | 1 | requests stage 0 has in their prompt at once (0: no limit) | chosen: a request at a time is the study's case |
| `expire_s` | 600 | a request no coordinator asked about this long is dropped | chosen: far longer than any pause a fault makes |
| `backoff_max` | 16 | a failed node is polled every 2, 4, 8 … periods up to this many (0: every period) | chosen: a failed node costs little and is found again within this many periods |
| `relays` | 4 | nodes a question is also sent through (a large answer: one) | chosen: enough paths around a cut, few datagrams more |
| `tick_ms` | 25 | the protocol is ticked at least this often | chosen: what an event misses waits at most this |
| `load_retry_ms` | 5000 | a node whose home shard failed to load tries again after this long | chosen: a storage that failed is given time |
| `n_ctx` | 2048 | positions a node's KV cache holds, at least 1; a longer request is refused | the requests': the longest a request may be (the budget holds its KV cache) |

The features below are on by default. Each can be switched off to measure what it buys:

| feature | what it does |
|---|---|
| `kv_cache_transfer` | a node without a KV cache asks its shard's other nodes for theirs |
| `relay` | questions also go through third nodes |
| `ask_neighbours` | the coordinator asks a silent node's neighbours whether they hear it |
| `slices` | an all-reduce goes in slices where they save time (`slices_save_ms`) |
| `pushing` | each value is pushed to the nodes that will need it, by the tensor-parallel groups (off: every value pulled) |
| `parity` | a value in pieces is followed by its parity |
| `catch_up_hint` | a node whose KV cache has gone on by no step for a poll period, waiting, while another of its shard is farther on asks for that one's KV cache |

With all of them off (every value pulled) and `early_partials_kb` 0, every request still ends with the reference's tokens, bit for bit, only later: ctest's `simulation-all-off` runs a request so through faults. The output head through partners has no switch: every shard holds rows of the head (`model/shard.h`), so a step without partners would need either the rows on the last stage alone or an all-reduce across every shard at once, each a change of the compute side, not a part of the protocol left out.

Some numbers come from the network and the device, not from the settings (`Link` in `protocol/link.h`, from the plan): `link_up_mbit` and `link_down_mbit`, a node's link speed up and down (20 and 100 when not given); `datagram_max`, the most data bytes in one message (1104 when not given: the least MTU, IPv6's 1280, less the IP and UDP headers and two message headers, so that a message passed on through a third node fits one datagram; a value's pieces are two bytes fewer, so that their parity fits too); `link_delay_ms`, one way from one node to another (20 when not given); `link_jitter_ms` and `link_loss`, how much longer a message takes on average (from 0 to twice it) and the datagrams lost (2 and 0.001 when not given); and what the device's core spends taking in a datagram and sending one (the `core` line's first two; none when the core is not charged). `experiments.run` writes them from the emulated network (on the host, with no network between the nodes, the delay is 0); `simulate` takes them from `--up-mbit`, `--down-mbit` and `--delay-ms`, and its core's costs.
