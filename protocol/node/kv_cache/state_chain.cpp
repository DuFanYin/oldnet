// The state chain of a request at this node (state_chain.h).
#include "protocol/node/kv_cache/state_chain.h"

#include <string>

using namespace base;

namespace protocol {

// Where this node takes the request's state from now: with none, the attempt's start (Follow the attempt): the empty
// state, its own checkpoint of the start's step, or one it pulls of a holder (Get). A node with a state takes none: one
// that cannot go on says so (its record), and its client recomputes; one behind a node of its shard takes that one's
// whole state (state transfer, BulkPulling::ask_state).
StateRecovery::Source start_source(const KvCacheRequest &c, const StoredCheckpoints::Held *held, const NodeFacts &node)
{
	using Source = StateRecovery::Source;
	if (c.state.held())
		return Source{};
	const int32_t s = attempt_start(c.attempt);
	if (s < 0 || (held && held->count({ node.shard, s })))
		return Source{ s, true };
	return Source{ s, false };
}

bool fetching(const KvCacheRequest &c, const StoredCheckpoints::Held *held, const NodeFacts &node)
{
	const StateRecovery::Source b = start_source(c, held, node);
	return node.ready && b.step != NO_STATE && !b.own;
}

// As its state: a whole state of its shard it takes, or the start's checkpoint it pulls to take (fetching); as a copy it
// keeps: one it has not, of a step a recomputation may start from (checkpoints_kept)
int bulk_class(const KvCacheRequest &c, const ValueName &n, const StoredCheckpoints &stored, const NodeFacts &node)
{
	if (n.kind == V_STATE)
		return n.at == node.shard && takes_state(c, n.step, node) ? 0 : -1;
	if (n.kind != V_CHECKPOINT)
		return -1;
	if (n.at == node.shard && fetching(c, stored.of(c.id), node) && n.step == attempt_start(c.attempt))	// the start it pulls
		return 0;
	return checkpoints_kept(c).keeps(n.step) && !stored.holds(c.id, n.at, n.step) ? 1 : -1;
}


// ---- StateChain

bool StateChain::take_start(KvCacheRequest &c)
{
	const StateRecovery::Source b = start_source(c, checkpoints.of(c.id), node);
	if (!b.own || !node.ready)
		return false;
	if (b.step >= 0) {
		checkpoints.read_to_start(c.id, node.shard, b.step);
		return false;
	}
	log.logf("request %u: starts from the empty state", c.id);
	c.state.hold_empty();
	log.transition("TakeStart", c.id, c.attempt, "step=-1 source=empty");
	return true;
}

std::optional<Snapshot> StateChain::restore(KvCacheRequest &c, int32_t step, const std::vector<char> &data, int from)
{
	Snapshot s;
	if (!unpack_snapshot(data, s)) {
		if (from < 0)
			checkpoints.forget(c.id, node.shard, step);
		return std::nullopt;
	}
	log.logf("request %u: starts from %s checkpoint at step %d", c.id, from < 0 ? "its own" : ("node " + std::to_string(from) + "'s").c_str(),
		 step);
	if (from >= 0 && checkpoints.keep(c.id, node.shard, step, data))
		log.transition("Save", c.id, c.attempt, "shard=%d step=%d from=%d", node.shard, step, from);
	if (from < 0)
		log.transition("TakeStart", c.id, c.attempt, "step=%d source=own", step);
	else
		log.transition("TakeStart", c.id, c.attempt, "step=%d source=pulled from=%d", step, from);
	return s;
}

Snapshot StateChain::state_of(const KvCacheRequest &c, std::vector<char> &&blob) const
{
	Snapshot s;
	s.M = c.shape.M();
	s.last = c.shape.last();
	s.n_past = c.state.n_past();
	s.blob = std::move(blob);
	return s;
}

void StateChain::save(KvCacheRequest &c, int32_t step)
{
	c.state.save(step, checkpoints_kept(c), c.state.usable(node.ready, c.wait), c.shape.M(), c.shape.last(), node.set);
}

bool StateChain::snapshot_after(KvCacheRequest &c, int32_t step, bool asked)
{
	save(c, step);
	if ((c.state.saving() == step || asked) && !c.state.snapshot_pending() && c.state.usable(node.ready, c.wait)) {
		snapshot_begins(c);
		return true;
	}
	return false;
}

// the compute side takes a snapshot of the state (one at a time, between two steps)
void StateChain::snapshot_begins(KvCacheRequest &c)
{
	c.state.snapshot_begins();
	cmp.snapshot(c.id, c.state.version());
}

bool StateChain::keeps_checkpoint(const KvCacheRequest &c, int32_t q, int32_t step) const
{
	return checkpoints_kept(c).keeps(step) && !checkpoints.holds(c.id, q, step);
}

bool StateChain::common_heard(KvCacheRequest &c, int32_t common)
{
	if (common <= c.common)
		return false;
	c.common = common;
	return true;
}

void StateChain::drop_checkpoints(KvCacheRequest &c, const CheckpointsKept &kept)
{
	c.values.drop_checkpoints(kept);
	checkpoints.drop(c.id, kept);
}

}	// namespace protocol
