// A request as a node has it (NodeRequest, Node::requests): its state on the compute side, the step
// being computed, what the node knows of the request, the values and tokens it keeps (KeptValues), what it heard
// of the other nodes (PeerRecords, PeerArrivals), what it waits for (ValueWait) and the nodes it asked (AskedPeers), what comes in pieces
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
#include "protocol/node/peer_arrivals.h"
#include "protocol/node/peer_records.h"
#include "protocol/node/request_clients.h"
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
	// Keep: what this node made until every shard's front is steps_kept steps past it (each all-reduce's sum, what
	// the stage hands on); what it takes and has not used yet (the next step's input, the other shards' partial
	// sums); its tokens; where each value it pushed went
	KeptValues kept;
	Promises promises;	// told when a value asked about is made
	LateReceivers late;	// pushed to as late
	// the other nodes' records of it (evidence), and what came straight from them (getting there)
	PeerRecords peers;
	PeerArrivals arrivals;
	// waiting for values, and pulling them (Pull): what it waits for and what it learned of it, the nodes it asked, and
	// what comes in pieces
	ValueWait wait;
	AskedPeers asked;
	IncomingValues incoming;
	// the whole state given to the nodes of its shard that asked (state transfer)
	StateTransfer transfer;
	// its clients: when one was last heard of, and those heard here (the age a message from this node says)
	RequestClients clients;
	// its checkpoints: the common checkpoint, as its client's polls tell it (it only rises); this node's taken and the
	// copies it pushes; where its state comes from when it has none (and the whole state it asks for)
	int32_t common = -1;
	Checkpointing checkpointing;
	StateRecovery recovery;
	bool over = false;	// its client has every token (POLL_DONE): it keeps the tokens alone, and does nothing more for it

	// ---- What follows from several of its things together, on this node (node: what it reads of the node)

	// how far the last stage is in this attempt: the tokens it made, or its nodes' own records (PeerRecords::top)
	int32_t top() const { return peers.top(attempt); }
	// the step it works from in its attempt (the integrated model's WorksFrom): its state's, or with none the
	// attempt's start, which it takes once ready
	int32_t works_from() const { return state.held() ? state.done() : attempt_start(attempt); }
	// the least of the shards' fronts in this attempt, as the client's polls tell it (the window: Keep)
	int32_t least_front() const { return peers.least_front(); }
	// the checkpoints a recomputation may start from, which its storage keeps (Drop): the attempt's start, and the
	// common checkpoint and those after it
	CheckpointsKept checkpoints_kept() const { return CheckpointsKept{ common, attempt_start(attempt) }; }
	// its state can go on: the node ready, the state held, and not at a dead end
	bool usable(const NodeFacts &node) const { return state.usable(node.ready, wait); }
	// how many generated tokens it holds, in order from the first (none while the prompt's steps are not known): what
	// its record says (RequestStatus::tokens); those tokens (a client it starts has them: ClientStart)
	int32_t tokens_held() const;
	std::vector<int32_t> tokens_in_order() const;

	// Where its state comes from (Get, state transfer; held: the checkpoints the node's storage holds of the request).
	// Where it takes its state from, with none (StateRecovery::Source): the attempt's start, taken once it is ready;
	// whether it pulls a checkpoint to take (the start's, of a holder, once ready); whether it takes a whole state after step `step` of its shard (it
	// has none, or one less far); whether a state a node said is on its way to it, or whose pieces come, from a node that
	// is there, is one it would still take (it asks no other meanwhile); what it takes of checkpoint or whole state n
	// coming in pieces (as its state: 0; as a copy it keeps: 1; not: -1); whether it lags (another hint: it has waited a
	// poll period for what its next step needs, and the record of a node of its own shard, there and ready, says that one
	// is farther on in this attempt).
	StateRecovery::Source start_source(const StoredCheckpoints::Held *held, const NodeFacts &node) const;
	bool fetching(const StoredCheckpoints::Held *held, const NodeFacts &node) const;
	bool takes_state(int32_t step, const NodeFacts &node) const
	{
		return node.set.state_transfer && node.ready && (!state.held() || step > state.done());
	}
	bool state_coming(const NodeFacts &node) const;
	int bulk_class(const ValueName &n, const StoredCheckpoints &stored, const NodeFacts &node) const;
	bool lags(const NodeFacts &node) const;

	// What it waits for now (Node::wanted): the checkpoint it pulls to take; on a node of a stage before the last, the
	// head's input of a step whose partial sum of the head it promised (head_input_missing); with a state, the step
	// being computed's all-reduce (StepComputation::missing), or the next step's input (next_input_missing); loading
	// its shard, what the first step from the start needs (first_step_missing). The head's
	// input of step i is taken, on a node of a stage before the last, while its rows of it are to be computed
	// (takes_head_input).
	std::vector<ValueName> wanted(const StoredCheckpoints::Held *held, const NodeFacts &node) const;
	bool takes_head_input(int32_t i, const NodeFacts &node) const;
	void head_input_missing(const NodeFacts &node, std::vector<ValueName> &out) const;
	void next_input_missing(const NodeFacts &node, std::vector<ValueName> &out) const;
	void first_step_missing(const NodeFacts &node, std::vector<ValueName> &out) const;
};

}	// namespace protocol
