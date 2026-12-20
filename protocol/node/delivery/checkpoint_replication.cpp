// Checkpoint replication (checkpoint_replication.h).
#include "protocol/node/delivery/checkpoint_replication.h"

#include <algorithm>

#include "protocol/io.h"
#include "protocol/node/step/step_computation.h"


namespace protocol {

bool CheckpointReplication::copying(int32_t step) const
{
	return std::any_of(copies_.begin(), copies_.end(), [&](const Copy &p) { return p.step == step; });
}

// The checkpoint whose copies go next, of its shard's this node holds of a step the request keeps: the newest that can
// become the completed checkpoint now, past those of which a whole copy has left this node (out) or one is in flight. Can
// become: of a step the last stage has done (its token made: the coordinator takes a step as completed only once it has the
// token), the last stage's step as this node knows it (top, or what its own steps show: stage 0 begins step i once the
// last stage has done i - the steps in flight). Else the oldest past them: the next to be of use. Else the newest, to
// more storage locations. The newest first would not do: a shard's checkpoint is ahead of the last stage until it gets there (the
// steps in flight, several chunks in a prompt), and one past it cannot be completed yet; nor the oldest first: copies
// that fell behind (a slow link, a silent storage location) would go out farther and farther behind the last stage.
int32_t CheckpointReplication::next(const CheckpointRetention &kept, const KvCacheState &kv_cache, int32_t last_stage_progress, const StoredCheckpoints::OfRequest *held,
			    int32_t M, const NodeContext &node) const
{
	int32_t hi = last_stage_progress;
	if (kv_cache.done() != no_step)
		hi = std::max(hi, kv_cache.done() - node.set.in_flight_at(kv_cache.done(), M, node.layout.G));
	int32_t past = out;
	for (const auto &p : copies_)
		past = std::max(past, p.step);
	int32_t can_progress = no_step, oldest = no_step, newest = no_step;
	if (held)
		for (const auto &[q, k] : *held) {
			const int32_t s = q.second;
			if (q.first != node.shard || !kept.retains(s))
				continue;
			newest = std::max(newest, s);
			if (s <= past)
				continue;
			if (s <= hi)
				can_progress = std::max(can_progress, s);
			if (oldest == no_step || s < oldest)
				oldest = s;
		}
	return can_progress != no_step ? can_progress : oldest != no_step ? oldest : newest;
}

CheckpointReplication::Reviewed CheckpointReplication::review(uint32_t req, int32_t shard, const CheckpointRetention &kept, uint64_t now, uint64_t failure_timeout,
					      const Uplink &up, const StoredCheckpoints &stored)
{
	Reviewed r;
	std::erase_if(copies_, [&](Copy &p) {
		const BulkId g{ req, ValueName{ v_checkpoint, 0, shard, p.step }, p.to };
		const Uplink::OutgoingBulk *o = up.going_of(g);
		const bool left = o && o->highest_left + 1 >= o->count && o->waiting <= 0;
		const bool waits = (o && o->waiting > 0) || stored.read_for_copy_to(req, shard, p.step, p.to);
		if (o)
			p.t = std::max({ p.t, o->asked, o->until });
		if (kept.retains(p.step) && !left && (waits || now < p.t + failure_timeout)) {
			r.room = r.room && !waits;
			return false;
		}
		if (left)
			out = std::max(out, p.step);
		r.ended.push_back(g);
		return true;
	});
	return r;
}

// Whatever the pace of its checkpoints (taken every chunk, they come faster than one is copied: a copy begun to every
// storage location at each would never be whole, each a share of the links, and they would pile up), a node holds the bytes
// of at most checkpoints_given_most checkpoints for its copies (protocol/io.h): the newest's round goes on while a
// storage location slow to ask takes the one before, and no more. Counted as they are held (held: given lately, or being read for
// a copy), not by what the storage locations ask: one that asks nothing of a copy may be taking it slowly, or hold it already,
// keep it not or be out of reach, and the node sending cannot tell which (what a storage location takes is its storage's cap's:
// Policies::copy_room).
int CheckpointReplication::copy_begins(uint64_t now, const std::set<int32_t> &held)
{
	if (!held.count(push_) && (int)held.size() >= checkpoints_given_most)
		return -1;
	const int x = push_left_.front();
	push_left_.erase(push_left_.begin());
	copies_.push_back({ push_, x, now });
	given.insert(x);
	push_turn = x;
	return x;
}

void CheckpointReplication::from_first()
{
	out = push_ = no_step;
	push_left_.clear();
	given.clear();
}

void CheckpointReplication::shard_left()
{
	from_first();
	copies_.clear();
}

}	// namespace protocol
