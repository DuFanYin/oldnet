// The state chain of a request at this node (docs/protocol.md, "Checkpoints", "Catching up"; the integrated model's
// WorksFrom, TakeStart, CatchUp, Save): what a state chain's rules see of a request (KvCacheRequest), and what follows
// from it of where the node's state comes from.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/common_checkpoint.h"
#include "protocol/io.h"
#include "protocol/msg.h"
#include "protocol/node/membership/node_facts.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/membership/peer_arrivals.h"
#include "protocol/node/membership/peer_records.h"
#include "protocol/node/membership/request_clients.h"
#include "protocol/node/kv_cache/shard_state.h"
#include "protocol/node/kv_cache/state_recovery.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/values/value_store.h"
#include "protocol/node/kv_cache/value_wait.h"
#include "protocol/request_steps.h"

namespace protocol {

// A request as this node has it, as far as its state chain goes: which request and attempt (and when this node took
// it up), whether it is over (its client has every token: it keeps the tokens alone, and does nothing more for it),
// what the request is (its shape), its clients heard, what the others said of it (their records, and what came
// straight from them), its values, its state on the compute side and what that waits for, its checkpoints: the common
// one, as its client's polls tell it (it only rises), and where its state comes from when it has none. The step being
// computed is StepRequest's (computing.h), how it is delivered NodeRequest's (node_request.h): each layer's rules read
// their own slice of the request and those below it. id, attempt, t_attempt, clients and over are the request's life's
// (the core's, node.cpp).
struct KvCacheRequest {
	uint32_t id = 0;
	uint64_t attempt = 0;
	uint64_t t_attempt = 0;		// when this node took up the attempt
	bool over = false;
	// what the request is: its prompt and tokens to generate, its steps
	RequestShape shape;
	// its clients: when one was last heard of, and those heard here (the age a message from this node says)
	RequestClients clients;
	// the other nodes' records of it (evidence), and what came straight from them (getting there)
	PeerRecords peers;
	PeerArrivals arrivals;
	// its values, each from the first that is known of it to its going: Keep, what this node made until every
	// shard's front is steps_kept steps past it (each all-reduce's sum, what the stage hands on), and what it takes
	// and has not used yet (the next step's input, the other shards' partial sums); its tokens; where each value it
	// pushed went; what comes of each in pieces; what the wait learned of each; the nodes promised each, told when it
	// is made
	ValueStore values;
	// its state on the compute side, catching up, and the checkpoint it saves
	ShardState state;
	// what it waits for (Pull), and whether that is at a dead end
	ValueWait wait;
	// the common checkpoint, as its client's polls tell it (it only rises); where its state comes from when it has none
	int32_t common = -1;
	StateRecovery recovery;
};

// The step it works from in its attempt (the integrated model's WorksFrom): its state's, or with none the attempt's
// start, which it takes once ready
inline int32_t works_from(const KvCacheRequest &c)
{
	return c.state.held() ? c.state.done() : attempt_start(c.attempt);
}
// the checkpoints a recomputation may start from, which its storage keeps (Drop): the attempt's start, and the common
// checkpoint and those after it
inline CheckpointsKept checkpoints_kept(const KvCacheRequest &c)
{
	return CheckpointsKept{ c.common, attempt_start(c.attempt) };
}
// Where its state comes from (Get, state transfer; held: the checkpoints the node's storage holds of the request).
// Where it takes its state from, with none (StateRecovery::Source): the attempt's start, taken once it is ready;
// whether it pulls a checkpoint to take (the start's, of a holder, once ready); whether it takes a whole state after
// step `step` of its shard (it has none, or one less far); what it takes of checkpoint or whole state n coming in
// pieces (as its state: 0; as a copy it keeps: 1; not: -1).
StateRecovery::Source start_source(const KvCacheRequest &c, const StoredCheckpoints::Held *held, const NodeFacts &node);
bool fetching(const KvCacheRequest &c, const StoredCheckpoints::Held *held, const NodeFacts &node);
inline bool takes_state(const KvCacheRequest &c, int32_t step, const NodeFacts &node)
{
	return node.set.state_transfer && node.ready && (!c.state.held() || step > c.state.done());
}
int bulk_class(const KvCacheRequest &c, const ValueName &n, const StoredCheckpoints &stored, const NodeFacts &node);

// The state chain's rules (StateChain, state_chain.cpp; docs/protocol.md, "Checkpoints"): a node's state of a request
// taken from the attempt's start (TakeStart), its checkpoints saved, kept and dropped, a checkpoint as its state (Get),
// a snapshot of it for a checkpoint or a node of its shard that asked. They hold no state: they read and write a
// request's things up to its state chain (KvCacheRequest), the checkpoints the node's storage holds, and call the
// compute side; what follows in the steps after is the core's to order (Node).
class StateChain {
public:
	StateChain(const NodeFacts &node, ComputeSide &cmp, StoredCheckpoints &checkpoints, NodeLog &log)
		: node(node), cmp(cmp), checkpoints(checkpoints), log(log)
	{
	}

	// TakeStart: the attempt's start, of a node ready without a state (start_source): the empty state, in an attempt
	// from -1, taken at once (true: it goes on from it); else its own checkpoint of the start's step, read from the
	// storage off the loop and taken when read if it is still the one (its state, the attempt, its shard can change
	// meanwhile). One it has not, it pulls (fetching)
	bool take_start(KvCacheRequest &c);
	// Get: the state of checkpoint X(shard, step), its own (from < 0) or one node `from` sent, which it keeps (Take and
	// keep): the state to take; nullopt: it is not one (its own is forgotten then, as one not read whole is)
	std::optional<Snapshot> restore(KvCacheRequest &c, int32_t step, const std::vector<char> &data, int from);
	// what a state is made of: the state alone
	Snapshot state_of(const KvCacheRequest &c, std::vector<char> &&blob) const;
	// Save: a step done, at a checkpoint step, its state usable and the step one the request keeps, the snapshot taken
	// next (between steps) is the checkpoint of it. After step `step`: that, and a state asked for while the step ran
	// (asked): the snapshot is begun (true: the request goes on once it is in, Node::snapshot_ready)
	void save(KvCacheRequest &c, int32_t step);
	bool snapshot_after(KvCacheRequest &c, int32_t step, bool asked);
	void snapshot_begins(KvCacheRequest &c);
	// Whether this node would keep checkpoint X(q, step) of the request, were it sent it: of a step the request keeps,
	// and one it has not
	bool keeps_checkpoint(const KvCacheRequest &c, int32_t q, int32_t step) const;
	// The common checkpoint, as a poll tells it: only greater ones are taken (it only rises). True: it rose, and the
	// checkpoints a recomputation can no longer start from go (Drop: the core drops them, Node::drop_checkpoints)
	bool common_heard(KvCacheRequest &c, int32_t common);
	// Drop: the request's checkpoints of the steps it no longer keeps, of every shard (CheckpointsKept{}: all of them);
	// what of them is coming in pieces
	void drop_checkpoints(KvCacheRequest &c, const CheckpointsKept &kept);

private:
	const NodeFacts &node;
	ComputeSide &cmp;
	StoredCheckpoints &checkpoints;
	NodeLog &log;
};

}	// namespace protocol
