# Survival

swarm's aim is a 35B model that runs on a crowd of devices each too small to matter, and that cannot be shut down: nodes may die, stop, come back, or be cut off with their switch, and the model goes on answering, every token the same as without faults. This page is how; [survival.md](results/survival.md) is what it does under faults. The code is `swarm/` ([system.md](system.md#code)).

## Seats, copies and stored shares

A **seat** is what one node of a plan without copies holds: a split group's rank, its share of every layer of the group's range (the last group's seats also hold rows of the output head). A run has S = G × P seats. Each seat is held by its **members**, in order: the first is its **primary**, which computes; the others are hot **copies**, with the share in memory, following the primary's state step by step. Every node's storage also holds shares of other seats: at the start the node of seat s stores s, s + 1, ..., s + c − 1 (`lab/run.py --store c`). A node that holds no seat is **idle**: it keeps its stored shares and can be called on.

Hot copies cover the common case, one node at a time (a copy takes over in about 0.4 s); stored shares cover the rest: when every member of a seat is gone, a node storing it loads it and the sequences are computed again. The plan gives the start (`--copies R`: node k × S + s starts as copy k of seat s); after that, who holds what is the nodes' **view**.

## What keeps tokens right

Correctness does not rest on membership. Every step is a deterministic function of (sequence, position): the same inputs give the same bits on any node. Every receiver drops what it has already had, by (sequence, round, position). So a step computed twice, by two primaries at once or by one again after a failure, sends the same bits and the second copy is dropped; a sequence can always be computed again from its start (the owner keeps the prompt and the tokens given). Membership decides who does the work and when, and how fast the system recovers; a mistake there costs time, never a wrong token.

Every run with copies or stored shares checks (`lab/invariants.py`):

1. the tokens are those of the same run without faults, bit for bit (`lab/run.py --check`);
2. the members of each seat that reach the end of a sequence have the same state, bit for bit (each logs a hash; the end carries the sequence's last position, and a new primary that dropped its last step when it took over, with that step's inputs gone with the end, logs that it ended behind);
3. one node was primary of each (seat, generation);
4. a node declared dead that comes back is fenced, and computes nothing of its old seat after;
5. the client gets every token once, in order;
6. after faults at random, every seat is back to its hot copies and stored shares.

## The view

Every node has the whole view, from the plan at the start (`swarm/control/view.h`):

- per seat, an **entry**: its generation, who proposed it, whether it is loading, its members in order, its **voters** (who decide the next generation), and the (node, incarnation) pairs its changes declared dead (the last 16);
- per node: its seat or none, the shares its storage holds, its **incarnation** as known here, and the incarnation declared dead. A node is dead while its declared-dead incarnation is at least its known one; a node fenced comes back as the next incarnation and is alive again.

A change of seat q goes to the nodes q concerns, I(q): the members of q and of every seat that sends to q or gets from it (its group, for the syncs; the same rank in the groups before and after; seat 0, which orders group 0's steps and takes the last group's tokens; for seat 0, group 0 and the last group), q's voters, and the nodes storing q. Elsewhere an entry may be old: a node decides only about seats it is concerned with, and catches up from announcements, anti-entropy and probes.

## Membership

Generation g + 1 of seat q is decided by the voters in generation g's entry, by single-decree Paxos (`swarm/control/membership.cpp`):

- A ballot is (attempt, proposer). Phase 1 (PREPARE): a voter that has adopted generation g + 1 or later refuses and sends its entry; else it promises if the ballot is higher than any it promised for g + 1, and sends what it accepted for g + 1, if anything. Phase 2: with a majority of promises, the proposer proposes the accepted entry with the highest ballot if any, else its own (ACCEPT); a voter accepts if the ballot is at least its promise. With a majority, the entry is chosen and announced (MSG_VIEW to I(q), the old members and the old and new voters).
- One value per generation: never two versions of an entry, never two nodes fencing each other. A node cut off cannot reach a majority and changes nothing.
- Voters are W = 5 nodes (3 below 5 nodes): the members first, then nodes off the access switches with the fewest voters, preferring switches no member is on. They need not hold the seat, so they spread over 3 or more switches and a whole switch going takes no majority with it. With two switches, losing the one with the majority stops changes to that seat until it is back: two places cannot both survive a partition and keep going.
- A new entry may name new voters: those declared dead or silent to the proposer are replaced in any change, and a primary whose voters are silent proposes a change that only replaces them. It is safe: g + 2 is decided by g + 1's voters, and proposing it takes knowing the chosen g + 1. A voter just named gets 6 s of grace (it may still be loading).
- The receiver thread answers votes, so a primary deep in a step answers at once; a voter's state survives a fence. The proposer waits for a majority, not for the timeout.
- Anti-entropy: every 20 beats each primary sends its entry to I(q) over UDP; heartbeats carry the sender's seat and generation, and a node that sees a newer one asks for it. A node that missed an announcement catches up within about 2 s.

## Detection

- **Heartbeats** over UDP every beat (100 ms, emulated): between a seat's primary and each copy, and between a primary and its voters (`swarm/control/failover.cpp`).
- **Suspicion is local**: a connection closed without a bye, no heartbeat for 3 beats, or, for a node waiting, inputs or partial sums not in after 20 beats. A suspicion changes nothing in the view and does not stop sending; any message from the node lifts it.
- **No thread of a node waits for a connection.** Each connection is made by its own sender thread, non-blocking and bounded (a blocking connect to a node whose packets are dropped waits for the kernel's SYN timeout, minutes); one that failed is not tried again for 5 beats, and messages to that node meanwhile are dropped (the kept messages, anti-entropy and the watchdog cover them). The main thread waits only for probes and votes, at most 5 beats.
- **Acting**: suspected, then probed (no answer within 5 beats: not answering), then a change proposed and voted on. One that does not pass is tried again every 5 beats while the suspicion lasts. A node waiting on a seat whose primary does not answer but a copy does tells the copy (MSG_DOWN), which probes and takes over itself.
- A death is declared only by an entry: its list of dead (node, incarnation) pairs, which travels with it.

## Recovery

- **L1, a primary dies**: the first member after it that is alive probes the members before it; if none answers it proposes an entry without them (declared dead), itself first. Its step in flight is dropped: it computes again from the last step it applied, its inputs sent again by the nodes that kept them, the partial sums asked for again from its group. Everything it computes goes out as usual; receivers drop what they had.
- **A copy dies**: its primary probes it and proposes an entry without it. No pause.
- **L2, every member dies**: a node waiting on a seat whose members all fail to answer sends MSG_LOST (seat, generation) to I(q). The nodes storing q that can leave their place (idle, or a copy of a seat that keeps another member) are candidates in id order; the k-th waits k × 10 beats, probes every member again, and proposes (q, [itself], loading). Once it passes, the candidate leaves its old seat, loads q from storage, and proposes "loaded"; then the owner computes every sequence again. Two candidates at once: the vote lets one through. A loading claimant answers probes, so nobody takes it for dead.
- **Kept messages**: every node keeps the last 8 messages it sent per (seat, sequence): passes, prompt pieces, steps, requests, tokens, ends, resets. When a seat's primary changes, every node that sent it something sends the new primary what it kept. Partial sums: a decode step's are kept whole (the last three steps); a prompt piece's are too big, so only who they went to is kept, and they always go over TCP. A new primary that asks for one that went to its dead predecessor is told it is not kept, and the sequence is computed again.
- **The epoch**: a sequence's round is `(seat 0's generation << 16) | count`, so a round a new owner starts is above any of an old owner's. Every message of a sequence is admitted first: an older round than the sequence's is dropped; a newer one drops everything of the older rounds (state, the pending step, partial sums, kept messages, messages waiting) and moves the sequence to it; a sequence that ended drops everything up to the round it ended in. In the same round each kind checks the position:

| message | dropped when |
|---|---|
| a step's input (pass, prompt piece, next token) | its position is below the sequence's (above: a gap, the sequence is computed again) |
| a token (to the owner) | it is not for the step the owner collects, or that seat already answered it |
| a partial sum | (round, position, sync) is not after the last sum done; an older round's part is replaced by the newer's |
| a request | the owner has the sequence |
| an output (to the client) | the client has its index |

- **Computing again**: only the owner starts it, when a new primary finds a gap in its inputs, a claimant has loaded, a new owner's record does not fit the client's, or the watchdog fires. It moves the sequence to a new round, sends MSG_RESET along the edges an end takes (the owner to group 0, each seat's primary to the next group's seat and to its copies), and computes it from the start: the prompt in pieces, then the tokens given one by one, each of which must come out the same (the owner checks). A node waiting for a sync of that sequence leaves the step.
- **The watchdog** catches everything else: the owner computes a sequence again when it has made no progress (a token, a prompt piece, a RESUME) for 100 beats, and doubles that time each time, so a long prompt gets the time it takes. A lost message, a node gone with nobody noticing: slower, never stuck.
- **Fencing and incarnations**: a node finding its incarnation declared dead in an entry, or told so (MSG_FENCE, sent to any message from a dead incarnation), does not exit: it drops its seat and sequences, becomes idle as the next incarnation and tells the nodes concerned with what it stores and the owner (MSG_REVIVE). It can then be made a copy again or claim a seat: after a partition heals, the redundancy comes back by itself.

## Copies following

After each step, once its outputs are out, a primary sends each copy and each node joining the seat what the step did (MSG_STATE, `Runner::pack`): its tokens, per layer the DeltaNet projections or the cache rows attention wrote, the PLE history's new columns. A copy holds one step back: the next applies it (`Runner::replay`: the same ops as the primary's, so the same bits), a step at the same position replaces it, an older one is dropped, a gap marks the sequence out of step (as primary it asks for the sequence to be computed again). A few KiB per token per copy. Seat 0's copies also get the owner's record: the client's address and the prompt.

## The owner and the client

- The **owner** is seat 0's primary (`swarm/node/owner.cpp`). A client sends MSG_REQUEST, with its own address, to any node, which passes it on to the owner. The last group's seats each send the owner their best token of their rows; the owner takes the best, orders group 0's next step, and pushes the token to the client (MSG_OUTPUT, with its index), and a keepalive every 5 beats.
- The **client** (`swarm/client/client.cpp`) drops a token it has. With nothing for 30 beats it probes 16 nodes at random for seat 0's entry, goes to the primary of the highest generation, and tells it what it has (MSG_RESUME) whether or not the owner changed.
- A **new owner** that knows the client's address tells it (MSG_HERE), and holds the tokens of those sequences until the client's RESUME. With the RESUME: if its state fits what the client has, it goes on, pushing only what the client lacks; else it computes the sequence again with the client's prompt and tokens.

## Repairs in the background

Off the critical path (`swarm/control/repair.cpp`), every 10 beats:

- **Hot copies**: a primary with fewer members than its target asks a node storing the seat (idle first; one silent for 100 beats counts as a refusal) through that node's primary to donate it (MSG_DONATE, with how many members the seat has). The donor's primary agrees only if it keeps two more than that, and votes the node out of its seat first, so it never gives it twice. The node loads the share, gets every sequence's whole state (MSG_SNAPSHOT) between two steps, follows from there, and is voted in.
- **Stored shares**: a primary whose seat is stored on fewer live nodes than at the start (copies × c) asks a node with room (at most c + 2 shares) to store it; the copy is timed (`--netcopy-mbs`) and announced (MSG_STORED).
- **Moving back**: a primary off the access switch most of its group's primaries are on hands the seat, between two steps, to a copy that is on it.

Every change, repairs included, is voted on.

## Syncs across switches

Before each sync a node checks whether every primary of its group hangs off its own access switch: then it multicasts its partial sum, else it sends it to each over TCP. Receivers take both; a part not in after 50 ms is asked for again over TCP from that rank's current primary. Copies do not join the multicast group; a node joins when it becomes a primary and leaves when it stops being one.

## Faults and checks

The first stage checked the invariants above after every run with copies or stored shares (`lab/invariants.py`, removed with the old runtime in `fa609b0`). Now the drill checks the protocol core's after every run ([drill.md](drill.md)), and the runtime's runs are checked by their tokens ([lab.md](lab.md#checks)).

## Settings

Plan file (`swarm/plan.h`): `beat <wall ms>`, `store <c>`, `storage <wall MB/s>` (reading a share from storage), `netcopy <wall MB/s>` (copying one to another node), `target <r>` (hot copies a seat should have; default the plan's copies), and `copy <k>` on the node lines. The time constants, in beats, are in `swarm/node/node_impl.h`.
