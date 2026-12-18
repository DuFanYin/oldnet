// The KV cache chain of a request at this node (kv_cache_chain.h).
#include "protocol/node/kv_cache/kv_cache_chain.h"

#include <format>
#include <string>


namespace protocol {

// Where this node takes the request's KV cache from now: with none, the attempt's start (Follow the attempt): the empty
// KV cache, its own checkpoint of the start's step, or one it pulls of a location (The attempt's start). A node with a KV cache takes none: one
// that cannot progress says so (its record), and its coordinator recomputes; one behind a node of its shard takes that one's
// KV cache (KV cache transfer, BulkPulling::ask_kv_cache).
KvCacheSource::Source start_source(const KvCacheRequest &c, const StoredCheckpoints::OfRequest *held, const NodeContext &node)
{
	using Source = KvCacheSource::Source;
	if (c.kv_cache.held())
		return Source{};
	const int32_t s = attempt_start(c.attempt);
	if (s < 0 || (held && held->count({ node.shard, s })))
		return Source{ s, true };
	return Source{ s, false };
}

bool fetching(const KvCacheRequest &c, const StoredCheckpoints::OfRequest *held, const NodeContext &node)
{
	const KvCacheSource::Source b = start_source(c, held, node);
	return node.ready && b.step != no_step && !b.own;
}

// As its KV cache: a KV cache of its shard it takes, or the start's checkpoint it pulls to take (fetching); as a copy it
// keeps: one it has not, of a step a recomputation may start from (checkpoint_retention)
int bulk_class(const KvCacheRequest &c, const ValueName &n, const StoredCheckpoints &stored, const NodeContext &node)
{
	if (n.kind == v_kv_cache)
		return n.at == node.shard && takes_kv_cache(c, n.step, node) ? 0 : -1;
	if (n.kind != v_checkpoint)
		return -1;
	if (n.at == node.shard && fetching(c, stored.of(c.id), node) && n.step == attempt_start(c.attempt))	// the start it pulls
		return 0;
	return checkpoint_retention(c).retains(n.step) && !stored.has(c.id, n.at, n.step) ? 1 : -1;
}


// ---- KvCacheChain

bool KvCacheChain::take_start(KvCacheRequest &c)
{
	const KvCacheSource::Source b = start_source(c, checkpoints.of(c.id), node);
	if (!b.own || !node.ready)
		return false;
	if (b.step >= 0) {
		checkpoints.read_to_start(c.id, node.shard, b.step);
		return false;
	}
	log.logf("request {}: starts from the empty KV cache", c.id);
	c.kv_cache.hold_empty_kv_cache();
	log.transition("TakeStart", c.id, c.attempt, "step=-1 source=empty");
	return true;
}

std::optional<Snapshot> KvCacheChain::restore(KvCacheRequest &c, int32_t step, const std::vector<char> &data, int from)
{
	Snapshot s;
	if (!unpack_snapshot(data, s)) {
		if (from < 0)
			checkpoints.forget(c.id, node.shard, step);
		return std::nullopt;
	}
	log.logf("request {}: starts from {} checkpoint at step {}", c.id, from < 0 ? "its own" : std::format("node {}'s", from), step);
	if (from >= 0 && checkpoints.save(c.id, node.shard, step, data))
		log.transition("Save", c.id, c.attempt, "shard={} step={} from={}", node.shard, step, from);
	if (from < 0)
		log.transition("TakeStart", c.id, c.attempt, "step={} source=own", step);
	else
		log.transition("TakeStart", c.id, c.attempt, "step={} source=pulled from={}", step, from);
	return s;
}

Snapshot KvCacheChain::kv_cache_of(const KvCacheRequest &c, std::vector<char> &&blob) const
{
	Snapshot s;
	s.M = c.shape.M();
	s.last = c.shape.last();
	s.n_past = c.kv_cache.n_past();
	s.blob = std::move(blob);
	return s;
}

void KvCacheChain::snapshot_checkpoint(KvCacheRequest &c, int32_t step)
{
	c.kv_cache.snapshot_checkpoint(step, checkpoint_retention(c), c.kv_cache.can_progress(node.ready, c.wait), c.shape.M(), c.shape.last(), node.set);
}

bool KvCacheChain::snapshot_after(KvCacheRequest &c, int32_t step, bool asked)
{
	snapshot_checkpoint(c, step);
	if ((c.kv_cache.checkpoint_snapshot_step() == step || asked) && !c.kv_cache.snapshot_pending() && c.kv_cache.can_progress(node.ready, c.wait)) {
		snapshot_begins(c);
		return true;
	}
	return false;
}

// the compute side takes a snapshot of the KV cache (one at a time, between two steps)
void KvCacheChain::snapshot_begins(KvCacheRequest &c)
{
	c.kv_cache.snapshot_begins();
	cmp.snapshot(c.id, c.kv_cache.version());
}

bool KvCacheChain::retains_checkpoint(const KvCacheRequest &c, int32_t q, int32_t step) const
{
	return checkpoint_retention(c).retains(step) && !checkpoints.has(c.id, q, step);
}

bool KvCacheChain::completed_checkpoint_heard(KvCacheRequest &c, int32_t common)
{
	if (common <= c.completed_checkpoint)
		return false;
	c.completed_checkpoint = common;
	return true;
}

void KvCacheChain::drop_checkpoints(KvCacheRequest &c, const CheckpointRetention &kept)
{
	c.values.drop_checkpoints(kept);
	checkpoints.drop(c.id, kept);
}

}	// namespace protocol
