// The KV cache chain of a request at this node (docs/protocol.md, "Checkpoints", "Catching up"; the integrated model's
// WorksFrom, TakeStart, CatchUp, Save): what a KV cache chain's rules see of a request (KvCacheRequest), and what follows
// from it of where the node's KV cache comes from.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/completed_checkpoint.h"
#include "protocol/io.h"
#include "protocol/msg.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/membership/peer_arrivals.h"
#include "protocol/node/membership/peer_records.h"
#include "protocol/node/membership/request_coordinators.h"
#include "protocol/node/kv_cache/kv_cache_state.h"
#include "protocol/node/kv_cache/kv_cache_source.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/values/value_store.h"
#include "protocol/node/kv_cache/value_wait.h"
#include "protocol/request_steps.h"

namespace protocol {

// A request as this node has it, as far as its KV cache chain goes: which request and attempt (and when this node took
// it up), whether it is over (its coordinator has every token: it keeps the tokens alone, and does nothing more for it),
// what the request is (its shape), its coordinators heard, what the others said of it (their records, and what came
// straight from them), its values, its KV cache on the compute side and what that waits for, its checkpoints: the completed
// one, as its coordinator's polls tell it (it only rises), and where its KV cache comes from when it has none. The step being
// computed is StepRequest's (computing.h), how it is delivered NodeRequest's (node_request.h): each layer's rules read
// their own slice of the request and those below it. id, attempt, t_attempt, coordinators and over are the request's life's
// (the core's, node.cpp).
struct KvCacheRequest {
	uint32_t id = 0;
	uint64_t attempt = 0;
	uint64_t t_attempt = 0;		// when this node took up the attempt
	bool over = false;
	// what the request is: its prompt and tokens to generate, its steps
	RequestShape shape;
	// its coordinators: when one was last heard of, and those heard here (the age a message from this node says)
	RequestCoordinators coordinators;
	// the other nodes' records of it (evidence), and what came straight from them (getting there)
	PeerRecords peers;
	PeerArrivals arrivals;
	// its values, each from the first that is known of it to its going: Retain, what this node made until every
	// shard's progress is retention_steps steps past it (each all-reduce's sum, what the stage hands on), and what it takes
	// and has not used yet (the next step's input, the other shards' partial sums); its tokens; where each value it
	// pushed went; what comes of each in pieces; what the wait learned of each; the nodes promised each, told when it
	// is made
	ValueStore values;
	// its KV cache on the compute side, catching up, and the checkpoint it saves
	KvCacheState kv_cache;
	// what it waits for (Pull), and whether that is lost
	ValueWait wait;
	// the completed checkpoint, as its coordinator's polls tell it (it only rises); where its KV cache comes from when it has none
	int32_t completed_checkpoint = -1;
	KvCacheSource recovery;
};

// The step it works from in its attempt (the integrated model's WorksFrom): its KV cache's, or with none the attempt's
// start, which it takes once ready
inline int32_t works_from(const KvCacheRequest &c)
{
	return c.kv_cache.held() ? c.kv_cache.done() : attempt_start(c.attempt);
}
// the checkpoints a recomputation may start from, which its storage keeps (Drop): the attempt's start, and the completed
// checkpoint and those after it
inline CheckpointRetention checkpoint_retention(const KvCacheRequest &c)
{
	return CheckpointRetention{ c.completed_checkpoint, attempt_start(c.attempt) };
}
// Where its KV cache comes from (The attempt's start, KV cache transfer; held: the checkpoints the node's storage holds of the request).
// Where it takes its KV cache from, with none (KvCacheSource::Source): the attempt's start, taken once it is ready;
// whether it pulls a checkpoint to take (the start's, of a location, once ready); whether it takes a KV cache after
// step `step` of its shard (it has none, or one less far); what it takes of checkpoint or KV cache n coming in
// pieces (as its KV cache: 0; as a copy it keeps: 1; not: -1).
KvCacheSource::Source start_source(const KvCacheRequest &c, const StoredCheckpoints::OfRequest *held, const NodeContext &node);
bool fetching(const KvCacheRequest &c, const StoredCheckpoints::OfRequest *held, const NodeContext &node);
inline bool takes_kv_cache(const KvCacheRequest &c, int32_t step, const NodeContext &node)
{
	return node.set.kv_cache_transfer && node.ready && (!c.kv_cache.held() || step > c.kv_cache.done());
}
int bulk_class(const KvCacheRequest &c, const ValueName &n, const StoredCheckpoints &stored, const NodeContext &node);

// The KV cache chain's rules (KvCacheChain, kv_cache_chain.cpp; docs/protocol.md, "Checkpoints"): a node's KV cache of a request
// taken from the attempt's start (TakeStart), its checkpoints saved, kept and dropped, a checkpoint as its KV cache (The attempt's start),
// a snapshot of it for a checkpoint or a node of its shard that asked. They hold no KV cache: they read and write a
// request's things up to its KV cache chain (KvCacheRequest), the checkpoints the node's storage holds, and call the
// compute side; what follows in the steps after is the core's to order (Node).
class KvCacheChain {
public:
	KvCacheChain(const NodeContext &node, ComputeSide &cmp, StoredCheckpoints &checkpoints, NodeLog &log)
		: node(node), cmp(cmp), checkpoints(checkpoints), log(log)
	{
	}

	// TakeStart: the attempt's start, of a node ready without a KV cache (start_source): the empty KV cache, in an attempt
	// from -1, taken at once (true: it goes on from it); else its own checkpoint of the start's step, read from the
	// storage off the loop and taken when read if it is still the one (its KV cache, the attempt, its shard can change
	// meanwhile). One it has not, it pulls (fetching)
	bool take_start(KvCacheRequest &c);
	// The attempt's start: the KV cache of checkpoint X(shard, step), its own (from < 0) or one node `from` sent, which it keeps (Where):
	// the KV cache to take; nullopt: it is not one (its own is forgotten then, as one not read whole is)
	std::optional<Snapshot> restore(KvCacheRequest &c, int32_t step, const std::vector<char> &data, int from);
	// what a KV cache is made of: the KV cache alone
	Snapshot kv_cache_of(const KvCacheRequest &c, std::vector<char> &&blob) const;
	// Save: a step done, at a checkpoint step, its KV cache able to progress and the step one the request keeps, the snapshot taken
	// next (between steps) is the checkpoint of it. After step `step`: that, and a KV cache asked for while the step ran
	// (asked): the snapshot is begun (true: the request goes on once it is in, Node::snapshot_ready)
	void snapshot_checkpoint(KvCacheRequest &c, int32_t step);
	bool snapshot_after(KvCacheRequest &c, int32_t step, bool asked);
	void snapshot_begins(KvCacheRequest &c);
	// Whether this node would keep checkpoint X(q, step) of the request, were it sent it: of a step the request keeps,
	// and one it has not
	bool retains_checkpoint(const KvCacheRequest &c, int32_t q, int32_t step) const;
	// The completed checkpoint, as a poll tells it: only greater ones are taken (it only rises). True: it rose, and the
	// checkpoints a recomputation can no longer start from go (Drop: the core drops them, Node::drop_checkpoints)
	bool completed_checkpoint_heard(KvCacheRequest &c, int32_t common);
	// Drop: the request's checkpoints of the steps it no longer keeps, of every shard (CheckpointRetention{}: all of them);
	// what of them is coming in pieces
	void drop_checkpoints(KvCacheRequest &c, const CheckpointRetention &kept);

private:
	const NodeContext &node;
	ComputeSide &cmp;
	StoredCheckpoints &checkpoints;
	NodeLog &log;
};

}	// namespace protocol
