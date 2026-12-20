// The KV cache chain of a request at this node (docs/protocol.md, "Checkpoints", "Catching up"; the integrated model's
// WorksFrom, TakeStart, CatchUp, Save): what follows from a request (NodeRequest) of where the node's KV cache comes from,
// and the rules that take it from there.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/completed_checkpoint.h"
#include "protocol/io.h"
#include "protocol/msg.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/request/actions.h"
#include "protocol/node/request/node_request.h"

namespace protocol {

// Where its KV cache comes from (The attempt's start, KV cache transfer; held: the checkpoints the node's storage holds of the request).
// Where it takes its KV cache from, with none (KvCacheSource::Source): the attempt's start, taken once it is ready;
// whether it pulls a checkpoint to take (the start's, of a location, once ready); whether it takes a KV cache after
// step `step` of its shard (it has none, or one less far; with KV cache transfer off none is asked for or given:
// KvCacheTransfer); what it takes of checkpoint or KV cache n coming in
// pieces (as its KV cache: 0; as a copy it keeps: 1; not: -1).
KvCacheSource::Source start_source(const NodeRequest &c, const StoredCheckpoints::OfRequest *held, const NodeContext &node);
bool fetching(const NodeRequest &c, const StoredCheckpoints::OfRequest *held, const NodeContext &node);
inline bool takes_kv_cache(const NodeRequest &c, int32_t step, const NodeContext &node)
{
	return node.ready && (!c.kv_cache().held() || step > c.kv_cache().done());
}
int bulk_class(const NodeRequest &c, const ValueName &n, const StoredCheckpoints &stored, const NodeContext &node);
// Whether this node keeps checkpoint X(q, step) of the request, were it sent it: of a step the request keeps, and one its
// storage does not hold
bool retains_checkpoint(const NodeRequest &c, const StoredCheckpoints &stored, int32_t q, int32_t step);

// The KV cache chain's rules (KvCacheChain, kv_cache_chain.cpp; docs/protocol.md, "Checkpoints"): a node's KV cache of a request
// taken from the attempt's start (TakeStart), its checkpoints saved, kept and dropped, a checkpoint as its KV cache (The attempt's start),
// a snapshot of it for a checkpoint or a node of its shard that asked. They hold no KV cache: they read and write a
// request's things up to its KV cache chain (NodeRequest), the checkpoints the node's storage holds, and call the
// compute side; what follows in the steps after is the core's to order (Node).
class KvCacheChain {
public:
	KvCacheChain(const NodeContext &node, ComputeSide &cmp, StoredCheckpoints &checkpoints, NodeLog &log, RequestActions &actions)
		: node(node), cmp(cmp), checkpoints(checkpoints), log(log), actions(actions)
	{
	}

	// TakeStart: the attempt's start, of a node ready without a KV cache (start_source): the empty KV cache, in an attempt
	// from -1, taken at once (true: it goes on from it); else its own checkpoint of the start's step, read from the
	// storage off the loop and taken when read if it is still the one (its KV cache, the attempt, its shard can change
	// meanwhile: take_start_from). One it has not, it pulls (fetching)
	bool take_start(NodeRequest &c);
	// TakeStart, of the start's checkpoint X(shard, step) read or pulled: its own (from < 0) or one node `from` sent,
	// which it keeps (Save), taken as its KV cache (true); false: it is not one (its own is forgotten then, as one not
	// read whole is)
	bool take_start_from(NodeRequest &c, int32_t step, const std::vector<char> &data, int from);
	// CatchUp: KV cache n of its shard, after step n.step, that node `from` gave it (s), in place of the one it has (none,
	// one it could not progress from, or one less far)
	void catch_up(NodeRequest &c, const ValueName &n, Snapshot &&s, int from);
	// A checkpoint that came whole from node `from` (n, its bytes data), taken (Take): kept if the request keeps its
	// step (keep: Save); taken as its KV cache if it is the start this node pulls (restore: take_start_from). True:
	// taken as its KV cache
	bool checkpoint_in(NodeRequest &c, const ValueName &n, std::vector<char> &&data, int from, bool keep, bool restore);
	// Save: checkpoint X(q, step) of the request, made by node `from`, kept in the storage (true; false: one it has,
	// or no room for it)
	bool save(const NodeRequest &c, int32_t q, int32_t step, std::vector<char> data, int from);
	// what a KV cache is made of: the KV cache alone
	Snapshot kv_cache_of(const NodeRequest &c, std::vector<char> &&blob) const;
	// Save: a step done, at a checkpoint step (checkpoint_due: the scheduling's policy, Policies::checkpoint_due), its KV
	// cache able to progress and the step one the request keeps, the snapshot taken next (between steps) is the
	// checkpoint of it. After step `step`: that, and a KV cache asked for while the step ran (asked): the snapshot is
	// begun (true: the request goes on once it is in, Node::snapshot_ready)
	bool snapshot_after(NodeRequest &c, int32_t step, bool checkpoint_due, bool asked);
	void snapshot_begins(NodeRequest &c);
	// The snapshot is in (taken at position n_past; asked: a node of the shard asked for the KV cache): what it is for,
	// still of the KV cache it was taken of and between steps: the checkpoint (Snapshot), those who asked; or nothing
	struct SnapshotFor {
		bool checkpoint = false;
		bool transfer = false;
	};
	SnapshotFor snapshot_in(NodeRequest &c, int32_t n_past, bool asked);
	// what is given those who asked of the snapshot `blob`, packed (Snapshot)
	std::vector<char> snapshot_for_transfer(const NodeRequest &c, std::vector<char> &&blob) const;

private:
	// a KV cache, after step `step`, taken in place of the one it has (s): the compute side is given its blob
	void take(NodeRequest &c, int32_t step, Snapshot &&s);

	const NodeContext &node;
	ComputeSide &cmp;
	StoredCheckpoints &checkpoints;
	NodeLog &log;
	RequestActions &actions;
};

}	// namespace protocol
