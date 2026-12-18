# The protocol

This page explains how the nodes keep a request going while nodes die, pause, come back, or are cut off from the network, the request's client among them: the client is a role that one node's device takes on. Every rule is in `protocol/`: a node's in `protocol/node/`, a client's in `protocol/coordinator/`, a device's clients in `protocol/device/`, a requester's in `protocol/requester/` ([The code, layer by layer](#the-code-layer-by-layer)). The same code runs in the simulator ([simulation.md](simulation.md)) and in the real processes ([system.md](system.md#code)). What failures cost on 240 nodes is in [results/runtime-240-nodes.md](results/runtime-240-nodes.md).

The whole protocol rests on four things:

- **One data rule:** every value has a name, and a value can be taken from anyone who has it.
- **Two decisions:** *assign* a node to a shard that has none, and *recompute* a request when no node of some shard can go on.
- **One decision maker:** the request's client makes both decisions. It is a role, not a machine of its own: a node's device holds it, and when that device fails, another node takes it over ([The client's role](#the-clients-role)).
- **One timeout:** a node, or a request's client, not heard of for `gone_ms` is taken to be gone.

Everything else on this page makes recovery faster. None of it is needed for the tokens to be right.

The page is in four parts: what guarantees the tokens; the structure (what each party holds, the values, and the evidence a node or client acts on); what nodes and clients do, and which node holds a request's client; and the mechanisms that make it fast.

## What keeps tokens right

Three facts make a wrong token impossible, whatever else goes wrong:

1. **A value's name fixes its bits.** The name says what the value is, where it is made and at which step. A step computed on the same state with the same input gives the same bits on any node, in any attempt. So a value can be taken from anyone who has it, and two copies of a value are the same.
2. **A step runs only on the state right after the step before.** A state that missed anything cannot go on. It is replaced, never patched.
3. **How a request is cut into steps is part of the request.** The state depends on which tokens were computed together, so a recomputation cuts the request the same way: the prompt in ubatches of 512 tokens (llama.cpp's), each in chunks of at most `chunk_len`, then one step per generated token.

So a mistake in any other rule costs time, never a wrong token. Every run of the simulator and of the real system is checked bit for bit against the same request computed in one place.

A checkpoint and a whole state given to another node are the state alone: no tokens, no values ride with them. The tokens come with the client's polls, and the values are pulled by name like any value. How a state is packed is the compute side's and may differ from node to node, so a taker puts one together from one node's pieces only.

## What each party holds

**A node** is on one shard: its home shard when its memory is empty, another only when a client assigns it; on none while its device holds a request's client. It holds:

- the shard's weights, loaded from its storage or fetched from a node that stores it;
- its **storage**, which outlives the process: a few shards, and checkpoints;
- for each request: the request itself, its state, the values it made or took, the tokens it has, and the request's attempt number;
- its **record**, which tells the others what it is doing;
- its **directory**, what it knows of the others' records.

**A client** holds the request, the tokens it has collected, and its **view** of the nodes: each node's newest record and when it last heard of it. Everything it needs to begin, every node has, so any node can become it.

**A requester**, outside the nodes, sends the request and takes the tokens. It decides nothing, and whether the request is answered does not depend on it.

## Records and the directory

**A node's record** is written by the node alone. It says which shard the node is on (none while its device holds a client), whether it is ready, and, for each request, its attempt, its last step done, whether its state is usable, how many of the request's tokens it has, and the stages it made values on that it still keeps (of a shard it left too: [What a node does](#what-a-node-does)). A request that is over is listed as over and nothing else, so that the end of a request spreads with the records, also to nodes its client does not reach. It carries a **version** that grows with every change and every restart: 64 bits, with the node's incarnation (kept in its storage) in the high half and the changes since in the low half. Every decision is made from records; there is nothing else to agree on.

**Neighbours.** Every poll period a node tells its record to its **neighbours**, the nodes of the shards it exchanges values with: its own stage, the same rank in the stages before and after (the last stage and stage 0 count as adjacent), and its partner for the output head. A node that keeps values it made on a stage it is no longer on also tells the nodes of that stage and of the next, which may pull them. It also tells its record to anyone who asks. A node that becomes ready tells its neighbours at once (`REC_READY`), and they answer at once with their records, so the nodes that push to it learn of it within a round trip.

**The directory** is what a node knows of the others' records, with when it last heard from each, directly or through another node. It decides whom the node asks and whom it tells. To keep directories in step, every poll period a node sends one random node a short digest of the versions it has, one number per group of 32 nodes. For groups whose digests differ, the two exchange versions and then the records the other lacks. Every message of this exchange fits in one datagram.

**Restarts and wiped storage.** A node whose storage was wiped starts again from incarnation 1, so the others would take its new records for older than its old ones. Three rules sort this out:

- A node refuses a record older than the one it has of that node, or one with the same version but different contents, and tells the sender the record it has.
- A node that sees a record of itself newer than its own, or with its own version but different contents, moves to the next incarnation, saves it, and tells its neighbours.
- A record told twice, or late, within one life changes nothing.

## Values

Everything the nodes exchange is a value with a name. This table is the protocol's structure: what each value is, who makes it, who needs it, and what can stand in for it. The rules below apply to every row alike; the special cases (the output head, slices) are rows here, not exceptions in the rules.

| value | made by | needed by | what can stand in for it | kept until | bits fixed by its name |
|---|---|---|---|---|---|
| the request | the client | stage 0 | — | the request expires | yes |
| the token of step i | the last stage | stage 0 (for the next step), the clients | — | the request expires | yes |
| what stage g hands on after step i | every node of stage g | the next stage's nodes of the same rank | — | every shard's front is `steps_kept` steps past step i | yes |
| the head's input (what the last stage hands on in a step that needs the head) | the last stage | every stage, through its partner | — | on the last stage, as above; on the others, the last stage has done step i | yes |
| shard q's partial sum at all-reduce j of step i | every node of shard q | every node of its stage | the stage's sum | its maker has the sum of its next all-reduce | yes |
| slice s of that partial sum | every node of shard q | the nodes of rank s | slice s of the sum | as above | yes |
| the stage's sum at all-reduce j (or slice s of it) | every node of the stage (slice s: the nodes of rank s) | every node of the stage | — | every shard's front is `steps_kept` steps past step i | yes |
| a shard's best word of its head rows | every node of a shard before the last stage | its partner on the last stage | the step's token | as a partial sum | yes |
| shard q's checkpoint after step i | the nodes of shard q | the nodes that store shard q; a node of shard q starting an attempt from step i | — | it is below the common checkpoint and not the attempt's start | the state's, yes; its packing is the compute side's |
| a whole state of shard q | a node of shard q with a usable state | a node of shard q behind it | — | its pieces have left the giver, and `ask_after_ms` more | as a checkpoint |

A shard's **front** is the farthest step any of its nodes has done in the attempt; a shard with no node is at the attempt's start. The values stay until the least of the fronts is past them by `steps_kept` (the **window**), on every node, whichever shard it is on now: a value is the request's, and does not depend on the shard or the state it was made of. The client works the least front out from its view and tells it in its polls. A node goes by the greatest least front told in the attempt, so the window never moves back within an attempt, even when a fault takes a shard's front back; a new attempt starts it again at the attempt's start. A node keeps to the window every tick: a value outside it goes at once, whether it was made or taken before or after the window passed it. Within a prompt, "steps" in the kept-until column are chunks, and `chunks_kept` takes the place of `steps_kept`. A partial sum's sum is given in its place to anyone who asks for the partial sum after the all-reduce, and the step's token stands in for the head's sum: a last-stage node that gets the token needs none of the head's partial sums.

## Evidence

Nodes and clients act on evidence. The principle: **a conclusion is drawn from what arrives, never from elapsed time alone.** A value whose bytes are still coming is late, not lost. The one exception is `gone_ms`, the protocol's only timeout.

| conclusion | evidence |
|---|---|
| a piece of a value is lost | a later piece of the same value arrived; or its parity piece arrived; or something its sender made later arrived from it directly; or nothing that the node waits for has arrived for `quiet_ms` (the link is quiet). Never before the time the sender said the whole value would have left it. |
| a value of which nothing arrived is lost | every node that pushes it to this node has moved past it: something it made later arrived from it directly, or it said it has the value with none of it still on its way |
| a value is late, not lost | pieces of it are still arriving, or a node said it is on its way and for how long |
| a node has the value | it sent pieces of it, or said it has it |
| a push did not arrive | a node pulls a whole value long after it was made (`trip_ms`, plus its bytes at `trip_mbit`), having waited for it all along |
| a node is behind | it is more than a step short of another node of its shard, or it is catching up after taking over a state |
| a node is quiet | not heard of, directly or through another node, for two poll periods: neither relied on nor taken as gone |
| a node is gone | not heard of for `gone_ms`. For the client, judged on its latest poll, and a neighbour that still hears the node keeps it there |
| a value is at a dead end | every node there that can have it has said it does not: the nodes of the stage that makes it and of the stage that takes it, and every node whose record says it keeps values made on that stage; and a node of a shard that makes it is beyond it, so the shard's front is past it and nobody computes it again in this attempt. A node loading its shard cannot tell whether an all-reduce goes in slices (that depends on its partial sums' size, which only computing gives), so it asks of a partial sum both whole and as its own rank's slice: one of the two is never held, and only both at a dead end make one |
| a checkpoint is at a dead end | every holder known of has said it does not have it |

## What a node does

A node does seven things. Each is stated once, for every row of the value table.

- **Stay on one shard.** A node is on one shard: its home shard when its memory is empty, another only when assigned; on none while its device holds a client.
- **Compute.** A ready node that holds a request's state after step i − 1 and has step i's input computes step i. Every node of the shard does so; none waits for another. Stage 0's input is the step's tokens; every other stage's input is what the stage before hands on. Stage 0 starts step i only once the last stage has done step i − `steps_in_flight` (`chunks_in_flight` for a prompt's chunks).
- **Keep.** A node keeps what it made until the kept-until column says it may go, and what it took until it has used it, never past the window. It keeps them when it leaves its shard, for an assignment or a client's role: values go only with the window, with a new attempt, with the node's process, or with the request.
- **Tell.** A node tells its record every poll period to its neighbours, and to anyone who asks.
- **Pull.** A node missing a value it needs pulls it by name (below). A node asked for a value gives it, or what stands in for it; if it has neither, it answers with its record.
- **Follow the attempt.** A request has an **attempt** number, carried by every message about it. A node that sees a greater attempt drops its state and its values, takes the attempt's start, and computes the request again from it: the empty state, or the checkpoint the attempt starts from ([Where a shard's state comes from](#where-a-shards-state-comes-from)). It keeps the tokens. In the new attempt every shard's front is at the start, so each value after it is made again by its own shard and kept by its makers; no shard needs one before it (stage 0 takes the collected tokens).
- **Take the client's role.** A node that has heard of no client of a request for long enough, and can be spared from its shard, takes the request's client role over; it yields it to a client before it in the request's order ([The client's role](#the-clients-role)).

A step waiting at an all-reduce does not hold up another request's step. That is what keeps several requests from waiting on each other in a circle.

### Pulling a missing value

The node pulls exactly the pieces the evidence says are lost (a bitmap), from one node that has the value. It pulls them as soon as the evidence is in hand, not at its next tick: when the evidence arrives (a piece, something the sender made later, an answer), and when a wait begins with the evidence already there (a node catching up waits for values their pushers passed long ago). If none arrive within `quiet_ms` plus as long as that node's last answer took, it tries the next. A whole value is pulled from the same node once more first, since the pull itself may have been lost.

Of a value of which nothing has arrived, once it has waited long enough (`quiet_ms` for a partial sum, `ask_after_ms` for an input or a token), the node asks; sooner, as soon as nothing of its all-reduce is arriving, once the value is known to have been made, since its push is then behind it (`PullTiming::made`: the last stage, or a node making it or of a later stage, has done its step; a node of the stage has its all-reduce's sum; its maker has sent something it made later). That holds of the nodes that push it to this node. In several domains another domain's copy of a shard makes the same values and does not push what goes by multicast here, and it may be any number of all-reduces ahead, so of such a value only what shows that a node pushing it here made it counts: otherwise every node of a domain behind would ask for every such value as soon as it waited for it, and the answers from the domain ahead, telling of the next all-reduce done, would keep it so. One node is asked to send the value (`WANT_ASK`) and the others only to say whether they have it (`WANT_SAY`), so that one copy comes. A node asked about a value it will make but has not yet made gives a **promise**: one word when the value is made, so the asker does not ask again and again. Each node is asked again only when its answer is overdue, backing off up to once a poll period.

A value a node says it has is pulled from it, whatever the value's pusher says: the pusher's "not yet" shows only that the value is not lost. So a slow pusher costs a copy, not the stage's pace.

When none of the nodes that make a value gives hope (gone, twice silent in a row, or its record says the value will not come from it), the node pulls from the whole stage that makes the value and the whole stage that takes it, since a node that took the value earlier can give it, and from every node whose record says it keeps values made on that stage. If the value is at a dead end, the node's record says its state is not usable, which lets the client recompute.

Every wait is kept exactly: the node asks to be woken when the wait ends (`NodeNetwork::wake_at`), rather than at its next tick.

### The one order

Whom to pull pieces from, whom to ask for a checkpoint or a whole state, and through whom to send a question all follow **one order** (`protocol/order.h`), the same for every node and client:

1. a node heard from directly within two poll periods;
2. a node that has the thing, by the evidence;
3. a node in the same domain ([Domains](#domains));
4. a node that does not push that kind of value, whose link is less busy;
5. then round-robin from a starting point fixed by the asker and the thing, so that different askers spread their load.

Things that need one copy (a value's pieces, a checkpoint, a whole state) are asked of one node at a time in this order.

## Attempts and the client's two decisions

The requester sends the request to every node ([The requester](#the-requester)). The client takes the tokens the last stage pushes it, pulls those it lacks by name, and hands them on to the requester. Everything else it does serves the two decisions.

### Polling and the view

Every poll period the client polls every node for its record. From the answers it keeps its **view**: each node's newest record, and when it last heard of the node. A node is **there** while the client heard of it within `gone_ms`. Every decision is made on the view, not on the answers to one poll.

- **Back-off.** A gone node is polled only every 2, 4, 8 … periods, up to `backoff_max`; every period again once anyone hears of it, or while a pending decision depends on it.
- **Quiet nodes.** A node not heard of for two poll periods is **quiet**. A decision that would undo something (an assignment, a fetch, a recomputation) uses only recent evidence, so what depends on a quiet node waits until it is heard of again or is gone. Otherwise a recomputation could start from a checkpoint that only a quiet node holds, and that nobody can get once it is gone.
- **Only when something was heard.** The client decides only in a period in which some node answered its latest poll. A client that hears nobody is the one cut off.
- **What a poll carries.** Each poll tells the node its place in the request's order of succession ([The client's role](#the-clients-role)), the common checkpoint ([Checkpoints](#checkpoints)), the least of the shards' fronts (the window), and the last stage's step as the client knows it; and it carries the tokens from the first that the node's record says it lacks. So every node has the request's tokens up to its last poll. To a node with no state of the attempt, it names the nodes that hold its shard's checkpoint of the attempt's start.
- **Asking the neighbours** (`ask_neighbours`). Of a node it has not heard from for two poll periods, the client asks the node's neighbours. A neighbour that heard from it within `gone_ms` keeps it there. So a cut between the client and a few nodes costs neither an assignment nor a recomputation while those nodes keep working. The answers are dated from the poll they answer, not from when they arrive.

### Assign

A shard with no node on it (none ready, none loading it, every node last seen on it gone) is given a node. Which node:

- never the node **farthest on** for some request on its own shard: that node stays where it is, so the shard's progress is not lost;
- never a node whose device holds a client: its record has it on no shard;
- preferably one whose storage holds the shard; then one in a domain where the shard has no node; then one in the domain holding most of the shard's stage; then the lowest-numbered.

The assignment names a node to fetch the shard from, if needed. The node checks before it leaves (`assign_guard`): it refuses if its record has changed since, or if it holds a state that the node named to stay is not farther on than. Its refusal carries its current record, and the client decides again with it. So the farthest node of a shard never leaves, whatever several clients believe at once. A lost assignment shows in the node's later answers, and the shard is decided again.

### Recompute

A shard is **stuck** when no node on it can go on: every node last seen on it that is not gone is heard (not quiet), is in this attempt, and says in its record that it cannot go on (its next step's value is at a dead end; or, with no state, while it loads the shard, a value the first step from the attempt's start needs is at a dead end, and once ready, it cannot have the attempt's start); there is at least one such node; and a step still to be made needs the shard. A shard is no longer needed once a node of its stage has done the request's last step with a usable state (it keeps the stage's sums and output, which stand in for the shard's), or once the next stage holds that step's input on every shard.

The client recomputes when some shard is stuck, unless one of these holds it back:

- a gone node of a stuck shard was not asked in the latest poll, so it might still answer (it is asked in the next);
- a token came within a poll period: the request is going on;
- the common checkpoint is written on every shard only once quiet holders count, so whether to start from it waits until they are heard or gone.

The attempt goes up by one, and every node that hears of it starts again from the attempt's start: the common checkpoint, if every shard has it written on a holder that is there, else the empty state. Each recomputation follows a fault (a node stopped or gone, a cut, a wrong judgement, a client taking the role over), and after the last fault there is at most one: the simulator's judge checks this.

### The rest of a request's life

- A client that sees a greater attempt of its request than its own, because another client took the request over, follows it.
- A request no client asked about for `expire_s` is dropped. A requester's messages do not count.
- A client that has every token says so in its polls (`POLL_DONE`). The nodes then let the request's state, values and checkpoints go, and keep only its tokens until it expires. A node's record lists the request as over, so the nodes the client does not reach learn it from their neighbours. Once every node not gone has answered since, the client is done, and its node goes back to its shard.

## The client's role

A request's client is a role, not a machine of its own. It holds nothing that the nodes lack: every node has the request and its tokens, its attempt, and the common checkpoint as the client told it; the view is made again every period; and what a client remembers beyond that (the assignments under way) costs time when lost, never a wrong token. So any node can become a request's client. It leaves its shard, keeping the shard's weights in memory, and its device holds the client beside its node. Who holds the role is decided in `protocol/succession.h`; the node's side is in `protocol/node/` (`node_records.cpp`, `node.cpp`, `assignment/membership.cpp`), the device's in `protocol/device/`.

### Endpoints

A device has two endpoints: its node, n, and the client endpoint, N + n (`Layout::client_of`). One device may hold the clients of several requests, all at its client endpoint: every message to a client endpoint names its request, and the device gives it to that request's client alone. A requester is an endpoint from 2N on (`Layout::is_requester`). A client endpoint's address is its device's; a requester's is learnt from what it sends.

### The order of succession

Each request puts the N nodes in one order, fixed by the request's number (`succession_before`), the same on every node and client. Different requests have different orders, so their clients fall on different devices.

A node can be **spared** for the role when leaving its shard loses nothing (`Membership::spare`): it is on no shard, or by the guard's own rule another node of its shard stays. Of the nodes its own records have on the shard and that it heard from within `gone_ms`, the one farthest on stays for each request (the lowest-numbered of those as far; with no request there, the lowest-numbered), and every other can be spared. Each node judges on its own records, so two nodes cannot each count on the other to stay.

A node's **place** is how many nodes that can be spared come before it in the order. The client tells each node its place in every poll, as its view has the nodes (`succession_places`). A node told no place yet takes it from the layout (`layout_place`): every node on its home shard, none holding a state, so the lowest-numbered node of each shard stays and the nodes from S on can be spared. At a request's start that is what its client would tell.

### Taking the role over

A node that has a request whole and not over takes its client role over when it can be spared and has heard of no client of the request (directly, or through other nodes) for `gone_ms` plus its place times a **poll round** (`RequestClients::takes_over_at`). A request that came from its requester and of which no client has been heard has no client to be judged gone: its node at place 0 takes the role at once, and the others wait their places only.

A poll round (`poll_round_ns`) is how long a node waits for each node before it. The one before acts on its tick, and its first poll goes to the N nodes one after another through its device's core and up its link, then a link's delay on. So by a node's time, the first poll of any node before it that took the role has reached it. The round follows from the layout, the link and the settings; it is not set.

Taking the role over, the node leaves its shard as for an assignment: its states go, and its storage and the shard's weights stay. Its record has it on no shard, so no client assigns it. Its device makes the client from what the node has (`ClientStart`: the request and its tokens, the attempt, the common checkpoint). The client polls at once and decides as any client does: on a view, and only in a period in which a node answered its latest poll.

When the client's node and a shard's last node fail together, the role is taken over first (after about `gone_ms`), and the new client then assigns the shard.

### Two clients: yielding

A judgement by time can be wrong: a client cut off or stopped for `gone_ms` is still there when another takes over. Two clients of one request are safe: a node leaves its shard only for one farther on than itself, whatever several clients believe, and a client that sees a greater attempt follows it. The two meet when one polls the other's node. A node whose device holds the client and that hears a poll from a client before it in the order **yields**: its client ends, and the node goes back to its shard. Its weights are still in memory, so it is ready at once, as when a load ends. A poll from a client after it in the order changes nothing, so the role settles on one client and never swings back.

A node whose device holds no client any more, because its clients yielded or were done, is back on the shard of its weights: ready if they are loaded, loading them if not.

### The requester

The requester (`protocol/requester/`) is the one who asks, outside the nodes. It sends the request to every node, reliably: any node may become its client, and stage 0 computes from it. It takes the tokens the client hands on, and pulls those it lacks by name from the client it last heard from and from a few nodes, since every node has them. It decides nothing: its messages keep no request alive, and whether the request is answered does not depend on it.

A node that knows of a request but lacks the request itself (it restarted, or was cut off when the request came) pulls it every poll period, of the clients it hears, else of the other nodes of its shard (`Node::requests_lacked`). If the request is lost on its way to every node, the requester's own pulls of the tokens bring it back: a node asked for the tokens of a request it does not know learns of it, not as the request's start, and pulls the request of the requester (`Node::pull_request_of`).

### What it takes

A request goes on while every shard can have a node and one more node can hold its client: at least S + 1 nodes, with every shard stored by one of them. With S + 1 nodes some node can always be spared: the S shards need one node each, and the one more is on no shard, or on a shard with another node, one of which can be spared. Several requests at once take one more node for each device their clients are on, and their orders of succession put their clients on different devices: with S + 1 nodes, the second request's client may take the node a lost shard needed.

## Where a shard's state comes from

A node gets a state of a request in one of two ways:

- **The attempt's start.** A node without a state takes the attempt's start as soon as it is ready. In an attempt from the beginning that is the empty state, which every node has. Otherwise it is the attempt's checkpoint of its shard: its own, read from its storage, or one it pulls from a holder (the client names its shard's holders in its polls). While it reads or pulls the start its record says it can go on, as it will once it has it; if every holder there says it has none, its record says it cannot.
- **Catching up.** A node of the same shard farther on in the attempt gives its whole state (`state_transfer`, below). A node asks for one when it has no state, when its state cannot go on, and when it has waited a poll period while a node of its shard is farther on.

Nothing else: a node never goes on from a checkpoint by itself. A node whose next step's value is at a dead end says in its record that it cannot go on, and stays where it is: once every node of its shard is so, the shard is stuck, and the client recomputes ([Recompute](#recompute)). A shard's new node, while it loads the shard, already asks for what the first step from the attempt's start needs: the step's input, and the other shards' partial sums of its first all-reduce (or their sum), and it takes what comes. Loading takes longest, so the decision is not left until the node is ready: if those values are gone, its record says it cannot go on, and the client recomputes while the node loads. Once ready, it takes the attempt's start like any node.

### The whole state from a node of the same shard

A node with a usable state gives it, taken between two steps: the state alone. So a node assigned to a shard, or restarted with empty memory, catches up without a recomputation as long as one node of its shard still has the request. The values the giver made stay with it, and are pulled from it by name like any value. A state packed again by the same node at the same step is the same bytes, so its pieces make one with an earlier copy's.

### Checkpoints

Without checkpoints, a recomputed request starts again from the empty state. With them, it starts from the common checkpoint. The node's side is in `protocol/node/node_states.cpp` (with `state_chain.h`, `shard_state.h`, `state_recovery.h`, `checkpoint_replication.h` and `stored_checkpoints.h`), the client's in `protocol/coordinator/` (`decisions.h`, `node_view.h` and `client.cpp`).

- **When.** A checkpoint of a shard is its state after a step. It is taken at the prompt's last step, then every `checkpoint_every` generated tokens, and within the prompt every `checkpoint_every` chunks (`prompt_checkpoints`), at the same steps on every shard.
- **Where.** A node of the shard takes a snapshot between two steps and keeps it, and the shard's pusher sends copies to the nodes whose storage holds the shard, so that it leaves the shard. Its storage may refuse one when too many wait to be written (`checkpoints_unwritten_max`).
- **How many at once.** Checkpoints can come faster than a copy travels, so copies are bounded at both ends, by the bytes each end holds, and what a node holds of them does not grow with time or with the layout's size. A pusher holds the bytes of at most two checkpoints for its copies (`CHECKPOINTS_GIVEN_MOST`): the newest's, and the one before for a storer still taking it. It counts the bytes it holds (sent lately, or being read for a copy), not what the storers ask: a storer that asks nothing may be taking the copy slowly, or may hold it already, or keep it not, and the pusher cannot tell which. A storer takes a copy only if its storage has room for it after what waits to be written and the copies already coming in (`NodeStorage::checkpoint_room`). Otherwise it drops the copy's pieces and does not ask for the rest. So, as with a slow storage, a slow link keeps fewer copies, not more memory.
- **Holders.** Every node holding a checkpoint, written or not, is a **holder** and gives it to whoever asks. In answer to a poll, a node lists the checkpoints it holds and whether its storage has written each: only a written one outlives the node's restart. The client tells a node with no state of the attempt where the holders of its shard's start are, up to `HOLDERS_MOST` of them, those that answered its latest poll first.
- **The common checkpoint.** The client's common checkpoint is the greatest step that every shard has a written checkpoint of, on a holder that is there and not quiet, and whose token the client has (a step of the prompt gives none). It only rises, also across attempts. A recomputation starts from it when every shard has it written on a holder that is there; else from the empty state.
- **Dropping.** A node keeps a request's checkpoints at the common checkpoint and after it (one of them may become common), and the attempt's start; the rest go. All go when the request is done or expires.

A checkpoint is read from storage off the node's main loop (`NodeStorage::checkpoint_read`), so a slow storage holds up no message and no step.

## Making it fast

None of what follows is needed for correctness. Each part saves time, and most can be switched off to measure how much ([Settings](#settings)).

| part | switch | where in the code |
|---|---|---|
| [pieces](#pieces) | — | `pieces.h`; a node's `delivery/transport` sends them, `values/value_store` puts them together |
| [pushing](#pushing), and pushing to the late | `pushers`, `slice_pushers` | who: `delivery/pushers.h` (by domain: `pushes_to`); sending: `delivery/pushing`; the late: `delivery/late_receivers` |
| [parity](#parity) | `parity` | `delivery/pushing` (`with_parity`), `pieces.h` |
| [slices](#slices) | `slices`, `slices_save_ms` | the slices as values: `value_roles`; whether an all-reduce goes in them: `step/computing` (`allreduce_in_slices`); its plan: `step/step_computation` |
| partial sums kept before their all-reduce | `early_partials_kb` | `step/computing` (`early_room`) |
| [the output head through partners](#the-output-head-through-partners) | — ([Settings](#settings)) | `layout/model_shard` (the rows), `value_roles` and `layout/layout.h` (`head_from`), `step/step_computation` (`HeadRows`) |
| [on its way](#on-its-way) | — | `link.h` (the link up), `delivery/transport`, `delivery/bulk_pulling` (a window at a time) |
| [asking through a third node](#asking-through-a-third-node) | `relay`, `relays`, `direct_both_ways` | `relay.h`, `delivery/transport`, the client's `send` |
| [a whole state from a node of the shard](#the-whole-state-from-a-node-of-the-same-shard) | `state_transfer`, `catch_up_hint` | `kv_cache/state_transfer`, `delivery/bulk_pulling`, `delivery/pull_serving` |
| a silent node's neighbours asked | `ask_neighbours` | `coordinator/node_view` |
| [domains](#domains) | — (the plan's) | `layout/layout.h` |
| [requests in their prompt at once](#requests-in-their-prompt-at-once) | `prompts_at_once` | `node/prompt_admission` |

Paths are under `protocol/`, and a node's under `protocol/node/`, but for `layout/`.

### Pieces

A value larger than a datagram (`datagram_max`, 1200 bytes: one IP packet) goes in **pieces**, each with the value's name, its number and the count. A node puts them together in whatever order they come. A lost piece loses only that piece, which is pulled by itself.

### Pushing

Pulling every value would cost a round trip each time, so one node of each shard (`pushers`) **pushes** each value it computes to the nodes that will need it:

| value | pushed by | to |
|---|---|---|
| partial sums, sums, tokens | the shard's lowest-numbered candidate | the stage (by multicast), stage 0, the clients |
| a slice of a partial sum, of a sum | the two lowest-numbered candidates (`slice_pushers`) | the nodes of the slice's rank; the stage |
| what a stage hands on, checkpoints | the highest-numbered candidate | the next stage; the shard's storers |

Using two different nodes keeps the stage's all-reduces from queuing behind its output on one node's link. A slice comes from two nodes because it is mostly one datagram, which has no parity: from one, each slice lost is pulled, after the evidence or `quiet_ms`, and an all-reduce whose node takes in 30 slices loses one somewhere most of the time at a loss of 1%. From two, the other copy comes, and the sooner of the two. Each node of a rank then takes every slice in twice, a cost to its core that the slicing reckons (below). In the simulator at 1120 nodes (14 stages of 16 shards, five nodes a shard, 18 all-reduces a step), a decode token takes 6.3 s from two at 1% loss and about 10.4 s from one; with no loss one saves 3% (5.44 s against 5.63).

The **candidates** are the shard's nodes whose latest record, heard within two and a half poll periods, says their state is usable. A node that is behind does not count while another is there, since it would push late. Multicast reaches only the sender's domain, so what goes by multicast (an all-reduce's partial sums whole and its sum, the last stage's output to the head) has a pusher in each domain (`pushes_to`). What goes to its takers one by one (a partial sum's slices, what a stage hands on, the head's partial sums to partners, tokens, checkpoints) has the shard's pushers as with one domain: it costs its sender as much from any domain, and a pusher in each domain would make each domain a pipeline of its own, at its own pace, fed and trimmed by how far the fastest one's last stage is; of the slices, each domain's copies would make an all-reduce of their own, with no second copy of a slice, and the domains' all-reduces would drift apart. Values are pushed only to nodes that are there.

Pushing is a hint, not a decision: if two nodes push, the same bits arrive twice; if none does, the value is pulled. The other nodes of the shard compute everything too, and push only where the evidence shows pushes are not arriving (**pushing to the late**): to a node that showed a push did not arrive, a node pushes too, for the next two poll periods. When most of a value's takers show it, the node pushes like the pusher.

### Parity

A value in pieces pushed to a node that nobody else pushes it to is followed by a parity datagram: the pieces' bytes XORed together. It shows that every piece was sent, and rebuilds any one lost piece without a pull. Without it, at 1% loss most steps of a 16-node stage would have some node waiting for its link to go quiet.

A value of one datagram has no parity. Sent again, it would be saved only from a loss independent of its first copy's, and a wired network's losses are not: they come in bursts, when a queue overflows, and a copy sent within a millisecond goes with the first. It would also double what a node takes in, and on the device a datagram taken in costs the core more than the link ([compute.md](compute.md)). Its loss shows when something its sender made later arrives from it (for a slice of a partial sum, the sender's slice of the sum), and it is pulled then.

### Slices

At an all-reduce, a partial sum has two parts: the node's **own** bytes, its share of a value being put together, which the others take as they are; and the part to be **added**. Where it saves time, the added part goes in P slices: slice s goes to the nodes of rank s, which add slice s of every partial sum and give the stage that slice of the sum (a reduce-scatter, then an all-gather). The slices of the sum are bit for bit the slices of the whole sum. Slicing costs one more trip, and every slice is a datagram the node's core takes in and sends however small, so it is used only where it ends the all-reduce sooner on its busiest node (a pusher): the longer of its link's busier way and its core's datagrams, at what the device's core spends on each (the plan's `core` line), plus a trip a round (`Link::delay_ms`, the plan's `link_delay_ms`: two access links, 0.4 ms), by more than `slices_save_ms` (0). Every node of the stage reckons alike. With the core charged, at 16 shards per stage and one node a shard: the sums (the mixer's, the experts') and the FFN's input in slices, and a chunk's projections down; a decode step's projections down whole (1040 bytes, one datagram a node, against two datagrams a node in slices and a trip more), and so the mixer's input, the PLE layer's and the head's. At 2 shards a stage, none (a node's links would carry as much, and a trip more).

### The output head through partners

Every shard holds rows of the output head, so a step that needs the head has one more all-reduce, across every shard. Each stage g before the last has a **partner**, the last stage's shard of rank g mod P (`head_from`). The partner passes the head's input to its stages, each node scores its rows between its own steps (`ComputeSide::head`) and sends its best word and score (8 bytes) to the partner, and the last stage's all-reduce picks the best of all: the highest score, and on a tie the lowest word. This keeps every shard's neighbours few, however large the network. The rows need the shard's weights, not a state of the request: a ready node that holds no state, a lost shard's new node with none to take say, still waits for and pulls the head's input of a step whose best word it promised, so the step's token does not wait for the shard's state.

### On its way

Large transfers (checkpoints and whole states) must not slow down the values a step is waiting for. So they go **behind everything else** their sender sends, and **at the pace of the node that takes them**:

- Their pieces leave only when the sender's link is free, a millisecond's worth at a time, so that a value made meanwhile waits at most that long.
- Unasked, a sender sends only the first pieces. The taker asks for the rest, a window at a time, sized to what its own link can take in a round trip. Otherwise a node that stores several shards would receive every shard's copy at once, and the values it needs would wait behind them.
- While a transfer is on its way, a question about it is answered "coming, for this much longer", so the asker does not take the sender for gone.

The protocol paces both ends itself, rather than relying on the network, so that the simulator and the real system behave alike. What it reckons of its link up holds only if the link takes what it sends no faster than its rate: so it does on the device, in the simulator and in the emulator; on the host, where the loopback would take anything at once, the runtime paces each node's link up at that rate ([experiments.md](experiments.md#on-the-host-or-emulated)).

### Asking through a third node

Two endpoints that cannot reach each other may both reach a third. So a node or client that has not heard from the one it asks for two poll periods also sends its question through a few nodes it does hear (`relays`), and the answer comes back the same way (`relay`). Only questions and their answers go this way: pulls, state requests, polls, assignments. Pushes and records go directly or not at all.

A node sends directly only to endpoints it has heard directly, and only while the other says it hears it (`direct_both_ways`): across a one-way fault, the side whose messages are lost still hears the other perfectly. The relays are chosen in the one order: nodes heard lately, then nodes known to hear the endpoint, then the endpoint's neighbours, then nodes under the asker's own switch.

### Domains

A **domain** is a set of nodes that fail together and that one multicast reaches: in practice, the nodes under one access switch, since switches do not route multicast. Which domain each node is in is a fact of the network, given to the protocol (the plan's node lines, or the simulator's `--domain-size`). With none given there is one domain. Clients are in no domain. The links above the access switches are assumed to be redundant, so what fails is a node or a whole domain.

Two rules follow (`layout/layout.h`):

- **Copies go into as many domains as they can.** A shard's nodes, its stored copies and its checkpoints are spread over domains, so that losing one domain for good takes no shard with it. A node's storage holds its home shard, then shards of later stages that have no home node in its domain, up to `store` shards. Checkpoints follow the stored shards, and so do the tables (kept by the stage that reads them, `Layout::table_stages`). When assigning a node, a client prefers one in a domain where the shard has no node yet.
- **Near means the same domain.** A node asks nodes of its own domain first, fetches shards from them, asks them for table rows, and is pushed what goes by multicast by a pusher in its own domain.

`simulate --odds` computes the odds that a layout survives losing some of its domains for good ([simulation.md](simulation.md)).

### Requests in their prompt at once

A prompt's chunk is the most a node holds for a request. Stage 0 starts a request's first step only while fewer than `prompts_at_once` earlier requests are in their prompt, in an order every node shares: when the requester sent the request, then the request's number. A node that started a later request and then finds an earlier one waiting gives the later one back, if no node has started it yet. A request recomputed from a checkpoint within its prompt has no first step to start in its new attempt and goes on, so a node may then have one more in its prompt than `prompts_at_once`.

## The code, layer by layer

The code is a tree whose folders are the protocol's layers. `protocol/` holds the parties: a node (`node/`), a request's client (`coordinator/`), the clients a device holds beside its node (`device/`), a requester (`requester/`); its root holds what they share. A node is in layers by the concepts of this page, a folder each, from the lowest; a file includes only the files of its own layer and of the layers below it, and `tests/layers.py` checks that it does. Reading `protocol/node/` from the bottom up is reading this page: the evidence, the shard a node serves, a value's life, the state chain, a step computed, the client's role a node takes over, getting values there, and the loop that hands each event to them.

The specification (`spec/integrated/`) names the same things. `spec/integrated/code.tsv` gives the place in this tree of each of its actions and definitions, one for each party that draws it, and `tests/spec_names.py` checks that each place is there; the trace names each transition by the specification's action ([simulation.md](simulation.md)).

A few rules keep the layers so:

- A unit holds its own state, which only its own methods change, and draws its conclusions from it. A request's units read only what they are given, and send, log and count nothing.
- A conclusion that reads several of a request's units belongs to the layer that holds them, as a function of what that layer sees of the request: the state chain's (`KvCacheRequest`, `state_chain.h`: where the state comes from, `works_from`, `start_source`, `fetching`, `takes_state`; the checkpoints it keeps, `checkpoints_kept`); computing's (`StepRequest`, `computing.h`: what the request waits for, `wanted`); and the whole request as a node has it, with how it is delivered (`NodeRequest`, `node_request.h`).
- A layer's rules are classes of their own that hold no state. What one layer concludes that another acts on goes back to the loop, which acts on it in its order.
- What a request's units and the rules read of the node they read through one `NodeFacts`, made once with the node, whose fields follow it.
- A fact that follows from one unit's state as it changes is kept by that unit's transitions (how far the last stage is, kept by `PeerRecords` as the records come, never lower in an attempt when one goes, since every event asks it several times and a walk over every node's record would grow with the network; the bytes a request's values hold, the least step of one and the stages of those the node made, kept by `ValueStore` as values come and go, since every event measures them and a walk would grow with what a node keeps; the plan of the all-reduce being computed, made by `StepComputation` where the all-reduce's shape is set, and which of the values it gathers are kept and their bytes, kept by `ValueStore` as values come and go for the names the plan gives it when it is made (`StepComputation`'s transitions are given the values kept), since every value that comes reads them; how far each sender of a value coming in pieces has passed, kept by `IncomingValue` as its pieces come); a fact that takes work across units is worked out where a conclusion uses it, not ahead for every caller.
- A unit or a rule holds only the references it uses, and a function makes one decision.

### `protocol/`: what the parties share

The values' graph (`value_roles.h`, `ValueRoles`): who makes each value, who takes it, the forms it is waited for in, what stands for it, and who pushes it to whom; the variants that make a step faster (slices, the output head through partners, a pusher in each domain) are known here only. How a request is cut into steps (`request_steps.h`); the messages, one type for each kind (`msg.h`); the settings, with a switch for each part that only saves time (`settings.h`); who holds a request's client (`succession.h`); the tokens collected, the client's and the requester's (`collected_tokens.h`); the checkpoints a recomputation may start from (`common_checkpoint.h`); the one order (`order.h`); pieces, a link and asking through a third node, a node's and a client's alike (`pieces.h`, `link.h`, `relay.h`); what the protocol asks of its surroundings (`io.h`); and the trace's lines (`trace.h`). Every file is listed in [system.md](system.md#protocol-what-the-actors-share).

### `protocol/node/`: a node, from the lowest layer

A unit is the node's (one on the node), a request's (one for each request the node knows), or a rule (no state of its own).

**`base/`: its clock and log.**

| unit | kind | what it is |
|---|---|---|
| `NodeClock` | the node's | now, and the earliest time something is due |
| `NodeLog`, `NodeCounts` | the node's | what the node writes, its lines of the trace, and what it counts |

**`membership/`: the evidence** ([Records and the directory](#records-and-the-directory), [Evidence](#evidence)).

| unit | kind | what it is |
|---|---|---|
| `Directory` | the node's | the others' records it has, and the exchange that keeps every node's directory alike |
| `Contacts` | the node's | when each node and client was last heard from, and sent to |
| `NodeFacts` | the node's | what a request's units and the rules read of the node: its number, shard and whether it is ready, the layout and settings, the clock, the directory and contacts; the one order in which nodes are asked. `Membership` makes it |
| `PeerRecords` | a request's | the others' records of the request, how far the last stage is, and the least of the shards' fronts as the client's polls tell it |
| `PeerArrivals` | a request's | what came straight from the others: how far each has made, this stage's all-reduces told, who asked for a state |
| `RequestClients` | a request's | when a client of the request was last heard of, here or through other nodes (the age a node's messages pass on, and the request's expiry), and the clients heard here; the node's place in the order of succession, and when it takes the client's role over |

**`assignment/`: the shard it serves** ([What each party holds](#what-each-party-holds), [Assign](#assign)).

| unit | kind | what it is |
|---|---|---|
| `Membership` | the node's | where the node is: its shard (none while its device holds a client) and whether it is ready; the shard whose weights it has and their phase (loading, loaded, or a home shard that failed to load waiting to load again); the clients its device holds; its incarnation; loading a shard; an assignment's checks; whether it can be spared for a client's role. It reads no request: the loop hands it the usable states its checks need |

**`values/`: a value's life** ([Values](#values)).

| unit | kind | what it is |
|---|---|---|
| `ValueStore` | a request's | each value, from the first that is known of it to its going, in one place that drops it: what is here whole (the values and tokens it made or took, and how long each stays, the window; the bytes they hold, and the stages of those it made; where each went from this node, `ValueDestinations`), and what is exchanged of it with the others (`ValueExchange`: what came of it in pieces and what is lost; the answers to this node's pulls of it, `MissingValue`; its pieces pulled node by node, `PiecePull`; the node asked for it; the nodes promised it) |
| `dead_end.h` | rule | whether a value waited for is at a dead end: every node that can have it has answered, none with it, and its shard is past it ([Pulling a missing value](#pulling-a-missing-value)); and whether the checkpoint pulled to start from is |

**`kv_cache/`: the state chain** ([Where a shard's state comes from](#where-a-shards-state-comes-from)).

| unit | kind | what it is |
|---|---|---|
| `StoredCheckpoints` | the node's | the checkpoints its storage holds, and those being read |
| `ValueWait` | a request's | what the request waits for and since when, and whether it is stuck |
| `ShardState` | a request's | the state the compute side holds, after which step, whether it is catching up, and the snapshot of it being taken (one at a time, for a checkpoint or for a whole state); which checkpoint it saves |
| `StateRecovery` | a request's | where its state comes from: the attempt's start, its own checkpoint or one it pulls, and whom it pulls it from (the holders it was told of) |
| `StateChain` | rule | the attempt's start taken, a checkpoint restored as the state, a checkpoint saved and kept, the common checkpoint heard, the checkpoints a recomputation can no longer start from dropped |
| `StateTransfer` | a request's | a whole state given to a node of its shard, both sides: who asked it of this node and what it gave; when this node asked for one, whom, and the one said to be on its way |

**`step/`: a step computed.**

| unit | kind | what it is |
|---|---|---|
| `StepComputation` | a request's | the step on the compute side and its all-reduces (`AllreducePlan`) |
| `HeadRows` | a request's | on a stage before the last, the head's rows it computes for the last stage |
| `Computing` | rule | the request taken, a step begun on its state and input, its all-reduces gathered, summed and handed on, the head's rows, a step done |

**`request/`: the client's role** ([The client's role](#the-clients-role)).

| unit | kind | what it is |
|---|---|---|
| `ClientRole` | rule | whether the node takes its request's client's role over, what its client starts from, of whom it pulls a request it lacks, whether its client yields |

**`delivery/`: getting there** ([Pulling a missing value](#pulling-a-missing-value), [Making it fast](#making-it-fast)). A push is a hint: what is right depends on none of it, only on what gets there.

| unit | kind | what it is |
|---|---|---|
| `Transport` | the node's | a message on its way: whole, in pieces, through a third node, at the pace of the node's link |
| `LateReceivers` | a request's | the nodes a push did not reach, pushed to as late |
| `AskedPeers` | a request's | whom it asked in this wait and how they answered, whether everyone who can have it was asked and has had the time to answer |
| `CheckpointReplication` | a request's | a checkpoint's copies pushed to its storers off the shard |
| `NodeRequest` | a request's | the request as the node has it: every layer's units, and how it is delivered |
| `pushers.h` | rule | who pushes what a shard makes, and whether a node is catching up (`pushes_by_record`, `pushes_to`, `pushed_by`, `pusher_of`, `catching_up`): the pushers push by it and the takers wait by it, and only what is changed for speed changes it |
| `OwnRecord` | the node's | what the node says of itself, from where it is and from each request, and to whom: every poll period its neighbours (and, of the values it made on a stage it left, that stage's nodes and the next's), a node that became ready, a client whose poll it answers; a "no" to a pull carries it too. It sends nothing: the telling is the records exchanged (`RecordExchange`). Above a request's units (it reads each request), below the rules (which say "no" with it) |
| `Pushing` | rule | sends what the node made to those who will need it, unasked, with parity and in slices; a checkpoint's copies to its storers |
| `PullServing` | rule | answers a pull: the value or its pieces, a checkpoint the storage holds, the node's record, a promise; gives a whole state |
| `BulkPulling` | rule | asks for a checkpoint's or a whole state's pieces a window at a time, at the node's pace; whom a checkpoint is asked of; asks the nodes of its shard for a whole state |
| `PullTiming` | rule | by the evidence of where a value waited for is (made, lost, still coming), whether it is pulled now |
| `Pulling` | rule | asks for the values a request waits for, in the one order; a dead end by the answers |
| `RecordExchange` | rule | this node's record told, the directory's anti-entropy, the records a node that became ready is told, a record learned into the directory |

**The root: the loop.**

| unit | kind | what it is |
|---|---|---|
| `PromptAdmission` | the node's | how many requests stage 0 lets into their prompt at once |
| `Node` | the node's | the loop (`node.h`): each event's calls to the layers, in order, and the trace of the transitions it makes; its files go by the kind of event: `node.cpp` (events in, the tick, a request's life), `node_records.cpp` (records, assignments, loading, the client's role), `node_values.cpp`, `node_compute.cpp`, `node_states.cpp` |
| `NodeChecks` | rule | what must hold of a node after every event, checked by whoever drives it (the simulation, the tests); it reads the node and decides nothing |

### `protocol/coordinator/`: a request's client

In layers too: its view of the nodes, the two decisions, then the client itself.

| unit | kind | what it is |
|---|---|---|
| `NodeView` | the client's | each node's newest record (`ViewEntry`) and when it was last heard of |
| `View` | the client's | a period's view: the newest records of the nodes that are there, and when it was taken, as of which a node is gone or quiet |
| `PollSchedule` | the client's | when each node is polled, and the holders of the attempt's start the polls tell |
| `decisions.h` | rule | of a period's view: the greatest attempt, the last stage's step, the least of the shards' fronts (`greatest_attempt`, `last_step`, `least_front`) |
| `ShardSummary` | the client's | each period's summary of the shards from its view, on which Recompute decides: which are stuck and still needed, what is written where, and the common checkpoint |
| `Assignments` | the client's | the assignments sent and the fetches started, and whom to send where |
| `Client` | the client's | the loop: polls, collects the tokens and hands them on to the requester, makes the two decisions, sends |

**A device's clients** (`protocol/device/`): `ClientRoles`, the clients a device holds beside its node. It makes one when its node takes a role over, gives each the messages to the client endpoint of its request, and ends one when it is done or when its node yields. The node asks it only through `ClientRoleHost` (`protocol/io.h`), so a node's code and a client's still include nothing of each other.

**A requester** (`protocol/requester/`): `Requester`, which sends the request to every node, takes the tokens, and pulls those it lacks.

"On its way" is not a unit of its own: the sender's side is its link up (and a checkpoint being read), the taker's is where the taker waits for it (the missing value, the value coming, the state it recovers).

## Settings

The protocol's settings are `Settings` in `protocol/settings.h`, set by name: `set <name> <value>` in the plan file, or `--set name=value` to `experiments.run` and `simulate`. The defaults were measured on 240 compute nodes of 200 MiB on 100 Mbit links, each with one slow core (as estimated then, 22.4 times slower than a host thread), performing close to a Milk-V Duo 256M: 224 shards ([results/runtime-240-nodes.md](results/runtime-240-nodes.md#the-settings)).

| setting | default | what |
|---|---|---|
| `poll_ms` | 1000 | the poll period: a node tells its record, a client polls |
| `gone_ms` | 4000 | not heard of this long: gone (a request's client: taken over) |
| `quiet_ms` | 20 | nothing awaited arrived this long: pull what is missing, ask about what has not come |
| `ask_after_ms` | 500 | an input or a token not known to be made is asked about after this long |
| `steps_kept`, `steps_in_flight` | 16, 16 | decode steps: values kept until every shard's front is this many steps on (the window); stage 0 at most this many ahead of the last stage |
| `chunks_kept`, `chunks_in_flight` | 16, one a stage | the same for a prompt's chunks; a node takes the most that fit its memory, up to these. One chunk in flight a stage keeps every stage busy, short only of a chunk's trips between stages when the stages are equally fast |
| `chunk_len` | 8 | tokens in a prompt chunk |
| `early_partials_kb` | 1024 | partial sums that arrive before their all-reduce, kept up to this much |
| `pushers` | 1 | nodes of a shard that push what they compute |
| `slice_pushers` | 2 | the same for a slice of an all-reduce, at least (each slice lost from one is pulled; the second copy covers it) |
| `slices_save_ms` | 0 | slices are used only where they end an all-reduce this much sooner on its busiest node (negative: wherever they can, to test; one no saving reaches: every partial sum whole) |
| `trip_ms`, `trip_mbit` | 20, 25 | a value pulled whole this long after it was made, plus its bytes at this rate, shows a push did not arrive |
| `checkpoint_every` | 16 | generated tokens between checkpoints (0: none) |
| `prompt_checkpoints` | on | checkpoints in the prompt too, every `checkpoint_every` chunks |
| `prompts_at_once` | 1 | requests stage 0 has in their prompt at once (0: no limit) |
| `expire_s` | 600 | a request no client asked about this long is dropped |
| `backoff_max` | 16 | a gone node is polled every 2, 4, 8 … periods up to this many (0: every period) |
| `relays` | 4 | nodes a question is also sent through (a large answer: one) |
| `tick_ms` | 25 | the protocol is ticked at least this often |
| `load_retry_ms` | 5000 | a node whose home shard failed to load tries again after this long |
| `ctx` | 0 | positions a node's state holds; a longer request is refused (0: no limit) |

The features below are on by default. Each can be switched off to measure what it buys:

| feature | what it does |
|---|---|
| `state_transfer` | a node without a state asks its shard's other nodes for theirs |
| `relay` | questions also go through third nodes |
| `direct_both_ways` | send directly only while the endpoint says it hears back |
| `assign_guard` | a node checks an assignment before leaving its shard |
| `ask_neighbours` | the client asks a silent node's neighbours whether they hear it |
| `slices` | an all-reduce goes in slices where they save time (`slices_save_ms`) |
| `parity` | a value in pieces pushed to a node from one pusher alone is followed by its parity |
| `catch_up_hint` | a node that has waited a poll period while another of its shard is farther on asks for that one's whole state |

With all of them off, `pushers` 0 (every value pulled) and `early_partials_kb` 0, every request still ends with the reference's tokens, bit for bit, only later: ctest's `simulation-all-off` runs a request so through faults. The output head through partners has no switch: every shard holds rows of the head (`layout/model_shard.h`), so a step without partners would need either the rows on the last stage alone or an all-reduce across every shard at once, each a change of the compute side, not a part of the protocol left out.

Some numbers come from the network and the device, not from the settings (`Link` in `protocol/link.h`, from the plan): `link_mbit`, a node's link speed each way (100 when not given); `datagram_max`, the most data bytes in one datagram (1200: one IP packet within an MTU of 1500); `link_delay_ms`, one way from one node to another (0.4 when not given: two access links of 0.2 ms); and what the device's core spends taking in a datagram and sending one (the `core` line's first two; none when the core is not charged). `experiments.run` writes them from the emulated device and network; `simulate` takes its links' rate from `--rate-mbit`, twice a link's delay, and its core's costs.
