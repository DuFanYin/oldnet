// A request as a node has it (NodeRequest, Node::requests): its state on the compute side, the step
// being computed, what the node knows of the request, the values and tokens it keeps (KeptValues), what it heard
// of the other nodes (PeerProgress), what it waits for (ValueWait) and the nodes it asked (AskedPeers), what comes in pieces
// (IncomingValues), the state given and asked for, its clients, its checkpoints.
// Each of a request's things is a class whose state only its own methods write. A thing concludes from its own state,
// reading at most one or two of the request's things below it, those its concept is about, given as they are; and of
// the node, its facts (NodeFacts). What follows from several of the request's things together is the request's: the
// conclusions below, which read them as its own (node_request.cpp). None sends, logs or counts: the core (Node) and the
// rules do that, in their order. What a conclusion reads is given to it, but where it is used: a fact that costs
// something to work out (how far the last stage is: top) is worked out where a conclusion needs it, not before, for
// every caller.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/common_checkpoint.h"
#include "protocol/msg.h"
#include "protocol/node/kept_values.h"
#include "protocol/node/node_facts.h"
#include "protocol/node/peer_progress.h"
#include "protocol/node/stored_checkpoints.h"
#include "protocol/node/state_recovery.h"
#include "protocol/node/step_computation.h"
#include "protocol/node/value_wait.h"
#include "protocol/pieces.h"
#include "protocol/request_steps.h"

namespace protocol {

// one request on this node: its things, which the core and the rules change through their methods; id, attempt,
// t_attempt, clients and over are the core's (a request's life, node.cpp).
struct NodeRequest {
	uint32_t id = 0;
	uint64_t attempt = 0;
	uint64_t t_attempt = 0;		// when this node took up the attempt
	// its state on the compute side, and catching up
	ShardState state;
	// the step being computed
	StepComputation computing;
	// the head (HEAD_ALLREDUCE): on a node of a stage before the last, the step whose head's input its rows are computed
	// on
	HeadRows head;
	// what the request is: its prompt and tokens to generate, its steps
	RequestShape shape;
	// Keep: what this node made in the last steps_kept steps (each all-reduce's sum, what the stage hands on);
	// what it takes and has not used yet (the next step's input, the other shards' partial sums); its tokens; where
	// each value it pushed went
	KeptValues kept;
	Promises promises;	// told when a value asked about is made
	LateReceivers late;	// pushed to as late
	// how far the other nodes are, as heard
	PeerProgress peers;
	// waiting for values, and pulling them (Pull): what it waits for and what it learned of it, the nodes it asked, and
	// what comes in pieces
	ValueWait wait;
	AskedPeers asked;
	IncomingValues incoming;
	// the snapshot being taken, for a checkpoint or for a whole state asked for
	PendingSnapshot snapshot;
	// the whole state given to the nodes of its shard that asked (state transfer)
	StateTransfer transfer;
	// its clients
	struct Clients {
		std::map<int, uint64_t> heard;	// the clients heard of it, and when
		uint64_t last = 0;		// when a client's message about it last got to this node, itself or
						// through other nodes
	} clients;
	// how long ago, in seconds and rounded up, a client's message about it last got to this node, itself or through
	// others (what a message from this node says of it: only a client makes it newer)
	uint16_t client_age(uint64_t now) const
	{
		return (uint16_t)std::min<uint64_t>(65535, (now - clients.last + 999999999ULL) / 1000000000ULL);
	}
	// its checkpoints: the common checkpoint and the level below; this node's taken and the copies it pushes; where its
	// state comes from when it has none (and the whole state it asks for)
	CommonCheckpoint common;
	Checkpointing checkpointing;
	StateRecovery recovery;
	bool over = false;	// its client has every token (POLL_DONE): it keeps the tokens alone, and does nothing more for it

	// ---- What follows from several of its things together, on this node (node: what it reads of the node)

	// how far the last stage is in this attempt: the tokens it made, or its nodes' own records (PeerProgress::top)
	int32_t top() const { return peers.top(attempt); }
	// the kept line, by how far the last stage is as heard (kept_from): a state of its shard after step c, c + 1 before
	// it, cannot go on by itself
	int32_t kept_line(const Settings &set) const { return kept_from(top(), shape.M(), set.chunks_kept, set.steps_kept); }
	// its state can go on: the node ready, the state held, and not at a dead end
	bool usable(const NodeFacts &node) const { return state.usable(node.ready, wait); }

	// Who pushes what a shard makes, by the records and this node's own state (docs/protocol.md, "Pushing"; why each is
	// so: node_request.cpp). Node x is catching up; x pushes what its shard makes (output: what the stage hands on and
	// the checkpoints), one of at most `most` (-1: Settings::pushers), of the shard's nodes in `domain` (-1: all); how
	// many nodes of a shard push value n; x pushes n to node y; of the takers, those x pushes n to; x pushes what its
	// shard makes to the takers of its own domain at least (its link up busy so); x pushes n to this node.
	bool catching_up(int x, const NodeFacts &node) const;
	bool pushes_by_record(int x, bool output, int most, int domain, const NodeFacts &node) const;
	static int pushers_of(const ValueName &n, const Settings &set);
	bool pushes_to(int x, const ValueName &n, int y, const NodeFacts &node) const;
	std::vector<int> pushed_by(int x, const ValueName &n, const std::vector<int> &takers, const NodeFacts &node) const;
	bool pushes_here(int x, bool output, const NodeFacts &node) const;
	bool pusher_of(int x, const ValueName &n, const NodeFacts &node) const;

	// Where its state comes from (Get, state transfer; held: the checkpoints the node's storage holds of the request).
	// Where it takes its state from now (StateRecovery::Source); whether it pulls a checkpoint to take (one whose state
	// is not usable: none, or one that cannot go on); whether it takes a whole state after step `step` of its shard (it
	// has none, or one less far); whether a state a node said is on its way to it, or whose pieces come, from a node that
	// is there, is one it would still take (it asks no other meanwhile); what it takes of checkpoint or whole state n
	// coming in pieces (as its state: 0; as a copy it keeps: 1; not: -1); whether it lags (another hint: it has waited a
	// poll period for what its next step needs, and the record of a node of its own shard, there and ready, says that one
	// is farther on in this attempt).
	StateRecovery::Source best_source(const StoredCheckpoints::Held *held, const NodeFacts &node) const;
	bool fetching(const StoredCheckpoints::Held *held, const NodeFacts &node) const;
	bool takes_state(int32_t step, const NodeFacts &node) const
	{
		return node.set.state_transfer && node.ready && (!state.held() || step > state.done());
	}
	bool state_coming(const NodeFacts &node) const;
	int bulk_class(const ValueName &n, const StoredCheckpoints &stored, const NodeFacts &node) const;
	bool lags(const NodeFacts &node) const;

	// What it waits for now (Node::wanted): the checkpoint it pulls to take; on a node of a stage before the last, the
	// head's input of a step whose partial sum of the head it promised (head_input_missing); the step being computed's
	// all-reduce (StepComputation::missing), or the next step's input (next_input_missing). The head's input of step i
	// is taken, on a node of a stage before the last, while its rows of it are to be computed (takes_head_input).
	std::vector<ValueName> wanted(const StoredCheckpoints::Held *held, const NodeFacts &node) const;
	bool takes_head_input(int32_t i, const NodeFacts &node) const;
	void head_input_missing(const NodeFacts &node, std::vector<ValueName> &out) const;
	void next_input_missing(const NodeFacts &node, std::vector<ValueName> &out) const;
};

}	// namespace protocol
