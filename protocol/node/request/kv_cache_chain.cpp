// The KV cache chain of a request at this node (kv_cache_chain.h).
#include "protocol/node/request/kv_cache_chain.h"

#include <format>
#include <string>


namespace protocol {

// Where this node takes the request's KV cache from now: with none, the attempt's start (Follow the attempt): the empty
// KV cache, its own checkpoint of the start's step, or one it pulls of a location (The attempt's start). A node with a KV cache takes none: one
// that cannot progress says so (its record), and its coordinator recomputes; one behind a node of its shard takes that one's
// KV cache (KV cache transfer, BulkPulling::ask_kv_cache).
KvCacheSource::Source start_source(const NodeRequest &c, const StoredCheckpoints::OfRequest *held, const NodeContext &node)
{
	using Source = KvCacheSource::Source;
	if (c.kv_cache().held())
		return Source{};
	const int32_t s = attempt_start(c.attempt());
	if (s < 0 || (held && held->count({ node.shard, s })))
		return Source{ s, true };
	return Source{ s, false };
}

bool fetching(const NodeRequest &c, const StoredCheckpoints::OfRequest *held, const NodeContext &node)
{
	const KvCacheSource::Source b = start_source(c, held, node);
	return node.ready && b.step != no_step && !b.own;
}

// As its KV cache: a KV cache of its shard it takes, or the start's checkpoint it pulls to take (fetching); as a copy it
// keeps: one it has not, of a step a recomputation may start from (checkpoint_retention)
int bulk_class(const NodeRequest &c, const ValueName &n, const StoredCheckpoints &stored, const NodeContext &node)
{
	if (n.kind == v_kv_cache)
		return n.at == node.shard && takes_kv_cache(c, n.step, node) ? 0 : -1;
	if (n.kind != v_checkpoint)
		return -1;
	if (n.at == node.shard && fetching(c, stored.of(c.id()), node) && n.step == attempt_start(c.attempt()))	// the start it pulls
		return 0;
	return retains_checkpoint(c, stored, n.at, n.step) ? 1 : -1;
}


// ---- KvCacheChain

bool KvCacheChain::take_start(NodeRequest &c)
{
	const KvCacheSource::Source b = start_source(c, checkpoints.of(c.id()), node);
	if (!b.own || !node.ready)
		return false;
	if (b.step >= 0) {
		checkpoints.read_to_start(c.id(), node.shard, b.step);
		return false;
	}
	log.logf("request {}: starts from the empty KV cache", c.id());
	c.kv_cache_.hold_empty_kv_cache(node.now());
	log.transition("TakeStart", c.id(), c.attempt(), "step=-1 source=empty");
	return true;
}

bool KvCacheChain::take_start_from(NodeRequest &c, int32_t step, const std::vector<char> &data, int from)
{
	Snapshot s;
	if (!unpack_snapshot(data, s)) {
		if (from < 0)
			checkpoints.forget(c.id(), node.shard, step);
		return false;
	}
	log.logf("request {}: starts from {} checkpoint at step {}", c.id(), from < 0 ? "its own" : std::format("node {}'s", from), step);
	if (from >= 0)
		save(c, node.shard, step, data, from);
	if (from < 0)
		log.transition("TakeStart", c.id(), c.attempt(), "step={} source=own", step);
	else
		log.transition("TakeStart", c.id(), c.attempt(), "step={} source=pulled from={}", step, from);
	take(c, step, std::move(s));
	return true;
}

void KvCacheChain::catch_up(NodeRequest &c, const ValueName &n, Snapshot &&s, int from)
{
	log.logf("request {}: takes node {}'s KV cache at step {} (had {})", c.id(), from, n.step,
		 !c.kv_cache().held() ? "none" : c.wait().lost() ? "one it could not progress from" : "one less far");
	log.transition("Take", c.id(), c.attempt(), "value={} from={}", trace_name(n), from);
	log.transition("CatchUp", c.id(), c.attempt(), "step={} from={}", n.step, from);
	take(c, n.step, std::move(s));
}

// The KV cache after step `step` replaces the KV cache this node had of the request (the values it holds stay: they are
// of no KV cache): a new version, held at that step; the compute side is given its blob
void KvCacheChain::take(NodeRequest &c, int32_t step, Snapshot &&s)
{
	actions.drop_kv_cache(c);
	c.kv_cache_.taken(step, s.n_past, node.now());
	actions.shape_in(c, s.M, s.last);
	cmp.restore(c.id(), c.kv_cache().version(), c.kv_cache().n_past(), std::move(s.blob));
}

bool KvCacheChain::checkpoint_in(NodeRequest &c, const ValueName &n, std::vector<char> &&data, int from, bool keep, bool restore)
{
	log.transition("Take", c.id(), c.attempt(), "value={} from={}", trace_name(n), from);
	if (keep)
		save(c, n.at, n.step, restore ? std::vector<char>(data) : std::move(data), from);
	return restore && take_start_from(c, n.step, data, from);
}

bool KvCacheChain::save(const NodeRequest &c, int32_t q, int32_t step, std::vector<char> data, int from)
{
	if (!checkpoints.save(c.id(), q, step, std::move(data)))
		return false;
	log.transition("Save", c.id(), c.attempt(), "shard={} step={} from={}", q, step, from);
	return true;
}

Snapshot KvCacheChain::kv_cache_of(const NodeRequest &c, std::vector<char> &&blob) const
{
	Snapshot s;
	s.M = c.shape().M();
	s.last = c.shape().last();
	s.n_past = c.kv_cache().n_past();
	s.blob = std::move(blob);
	return s;
}

bool KvCacheChain::snapshot_after(NodeRequest &c, int32_t step, bool checkpoint_due, bool asked)
{
	if (checkpoint_due && checkpoint_retention(c).retains(step) && can_progress_from(c, node.ready))
		c.kv_cache_.snapshot_checkpoint(step);
	if ((c.kv_cache().checkpoint_snapshot_step() == step || asked) && !c.kv_cache().snapshot_pending() && can_progress_from(c, node.ready)) {
		snapshot_begins(c);
		return true;
	}
	return false;
}

// the compute side takes a snapshot of the KV cache (one at a time, between two steps)
void KvCacheChain::snapshot_begins(NodeRequest &c)
{
	c.kv_cache_.snapshot_begins();
	cmp.snapshot(c.id(), c.kv_cache().version());
}

KvCacheChain::SnapshotFor KvCacheChain::snapshot_in(NodeRequest &c, int32_t n_past, bool asked)
{
	c.kv_cache_.snapshot_ends();
	const bool now = can_progress_from(c, node.ready) && n_past == c.kv_cache().n_past() && !c.computing().on();
	SnapshotFor f;
	f.transfer = now && asked;
	f.checkpoint = c.kv_cache().checkpoint_snapshot_step() == c.kv_cache().done() && now;
	if (f.checkpoint)
		log.transition("Snapshot", c.id(), c.attempt(), "step={} for=checkpoint", c.kv_cache().done());
	c.kv_cache_.checkpoint_snapshot_ends();
	return f;
}

std::vector<char> KvCacheChain::snapshot_for_transfer(const NodeRequest &c, std::vector<char> &&blob) const
{
	log.transition("Snapshot", c.id(), c.attempt(), "step={} for=transfer", c.kv_cache().done());
	return pack_snapshot(kv_cache_of(c, std::move(blob)));
}

bool retains_checkpoint(const NodeRequest &c, const StoredCheckpoints &stored, int32_t q, int32_t step)
{
	return checkpoint_retention(c).retains(step) && !stored.has(c.id(), q, step);
}

}	// namespace protocol
