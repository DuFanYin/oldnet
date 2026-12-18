// Checkpoint replication (checkpoint_replication.h).
#include "protocol/node/delivery/checkpoint_replication.h"

#include <algorithm>

#include "protocol/io.h"
#include "protocol/node/step/step_computation.h"

using namespace base;

namespace protocol {

bool CheckpointReplication::copying(int32_t step) const
{
	return std::any_of(copies_.begin(), copies_.end(), [&](const Copy &p) { return p.step == step; });
}

// The checkpoint whose copies go next, of its shard's this node holds of a step the request keeps: the newest that can
// become the common checkpoint now, past those of which a whole copy has left this node (out) or one is on its way. Can
// become: of a step the last stage has done (its token made: the client takes a step as common only once it has the
// token), the last stage's step as this node knows it (top, or what its own steps show: stage 0 begins step i once the
// last stage has done i - the steps in flight). Else the oldest past them: the next to be of use. Else the newest, to
// more storers. The newest first would not do: a shard's checkpoint is ahead of the last stage until it gets there (the
// steps in flight, several chunks in a prompt), and one past it cannot be common yet; nor the oldest first: copies
// that fell behind (a slow link, a silent storer) would go out farther and farther behind the last stage.
int32_t CheckpointReplication::next(const CheckpointsKept &kept, const ShardState &state, int32_t top, const StoredCheckpoints::Held *held,
			    int32_t M, const NodeFacts &node) const
{
	int32_t hi = top;
	if (state.done() != NO_STATE)
		hi = std::max(hi, state.done() - StepComputation::in_flight_at(state.done(), M, node.set, node.lay.G));
	int32_t past = out_;
	for (const auto &p : copies_)
		past = std::max(past, p.step);
	int32_t usable = NO_STATE, oldest = NO_STATE, newest = NO_STATE;
	if (held)
		for (const auto &[q, k] : *held) {
			const int32_t s = q.second;
			if (q.first != node.shard || !kept.keeps(s))
				continue;
			newest = std::max(newest, s);
			if (s <= past)
				continue;
			if (s <= hi)
				usable = std::max(usable, s);
			if (oldest == NO_STATE || s < oldest)
				oldest = s;
		}
	return usable != NO_STATE ? usable : oldest != NO_STATE ? oldest : newest;
}

CheckpointReplication::Reviewed CheckpointReplication::review(uint32_t req, int32_t shard, const CheckpointsKept &kept, uint64_t now, uint64_t gone,
					      const Uplink &up, const StoredCheckpoints &stored)
{
	Reviewed r;
	std::erase_if(copies_, [&](Copy &p) {
		const BulkId g{ req, ValueName{ V_CHECKPOINT, 0, shard, p.step }, p.to };
		const Uplink::OutgoingBulk *o = up.going_of(g);
		const bool left = o && o->top + 1 >= o->count && o->waiting <= 0;
		const bool waits = (o && o->waiting > 0) || stored.read_for_copy_to(req, shard, p.step, p.to);
		if (o)
			p.t = std::max({ p.t, o->asked, o->until });
		if (kept.keeps(p.step) && !left && (waits || now < p.t + gone)) {
			r.room = r.room && !waits;
			return false;
		}
		if (left)
			out_ = std::max(out_, p.step);
		r.ended.push_back(g);
		return true;
	});
	return r;
}

// Whatever the pace of its checkpoints (taken every chunk, they come faster than one is copied: a copy begun to every
// storer at each would never be whole, each a share of the links, and they would pile up), the pusher holds the bytes
// of at most CHECKPOINTS_GIVEN_MOST checkpoints for its copies (protocol/io.h): the newest's round goes on while a
// storer slow to ask takes the one before, and no more. Counted as they are held (held: given lately, or being read for
// a copy), not by what the storers ask: one that asks nothing of a copy may be taking it slowly, or hold it already,
// keep it not or be out of reach, and the pusher cannot tell which (what a storer takes is its storage's cap's:
// Node::copy_room).
int CheckpointReplication::copy_begins(uint64_t now, const std::set<int32_t> &held)
{
	if (!held.count(push_) && (int)held.size() >= CHECKPOINTS_GIVEN_MOST)
		return -1;
	const int x = push_left_.front();
	push_left_.erase(push_left_.begin());
	copies_.push_back({ push_, x, now });
	push_turn = x;
	return x;
}

void CheckpointReplication::from_first()
{
	out_ = push_ = NO_STATE;
	push_left_.clear();
}

void CheckpointReplication::shard_left()
{
	from_first();
	copies_.clear();
}

}	// namespace protocol
