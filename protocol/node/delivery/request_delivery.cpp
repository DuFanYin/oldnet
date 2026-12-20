// A request's delivery, its parts' methods (request_delivery.h).
#include "protocol/node/delivery/request_delivery.h"

#include <algorithm>

#include "protocol/io.h"
#include "protocol/node/step/step_computation.h"

namespace protocol {

// ---- Whom it asked (AskedPeers)

bool AskedPeers::overdue(int x, const NodeClock &clock, const Settings &set) const
{
	auto p = pulled_at.find(x);
	if (p == pulled_at.end())
		return false;
	const int k = std::min(unanswered(x), 6);
	return clock.reached(p->second + std::min<uint64_t>(ms_ns(set.poll_ms), (ms_ns(set.missing_timeout_ms) + answer_time(x, set)) << k));
}

bool AskedPeers::ask_due(int x, const NodeClock &clock, const Settings &set) const
{
	if (pulled_at.count(x))
		return overdue(x, clock, set);
	auto a = asked.find(x);
	if (a == asked.end() || !a->second.answered || a->second.again)
		return true;
	return clock.reached(a->second.answered + ms_ns(set.poll_ms));
}

void AskedPeers::asked_now(int x, uint64_t now)
{
	Peer &a = asked[x];
	a.unanswered = pulled_at.count(x) ? a.unanswered + 1 : 0;
	a.again = false;
	pulled_at[x] = now;
}

void AskedPeers::answered(int x, uint64_t now)
{
	if (auto p = pulled_at.find(x); p != pulled_at.end()) {
		answered_in[x] = now - std::min(now, p->second);
		pulled_at.erase(p);
	}
	Peer &a = asked[x];
	a.answered = now;
	a.unanswered = 0;
}

void AskedPeers::answered_by_value(int x, uint64_t now)
{
	auto p = pulled_at.find(x);
	if (p == pulled_at.end())
		return;
	answered_in[x] = now - std::min(now, p->second);
	pulled_at.erase(p);
	if (auto a = asked.find(x); a != asked.end())
		a->second.unanswered = 0;
}

bool AskedPeers::asked_for(const ValueName &grp, const NodeClock &clock, const Settings &set, const Receiving &receiving) const
{
	const int x = receiving.asked_of(grp);
	if (x < 0 || !pulled(x) || overdue(x, clock, set))
		return false;
	return unanswered(x) == 0;
}

// ---- What came straight (PeerArrivals)

bool PeerArrivals::passed(int x, const ValueName &n, const Directory &directory, const ValueRoles &r) const
{
	auto it = made_by_.find(x);
	const int64_t o = r.order(n);
	return it != made_by_.end() && o >= 0 && o < it->second && r.makes(directory[x].shard, n);
}

bool PeerArrivals::shows_made(const ValueName &n, const Directory &directory, const ValueRoles &r) const
{
	if (ValueRoles::of_allreduce(n) && n.step == told_step_ && ValueRoles::allreduce_position(n.allreduce) < told_allreduces_)
		return true;
	// a node that makes it has passed it (passed): of the nodes on the shards that make it, as the directory has them
	if (const int64_t o = r.order(n); o >= 0) {
		const auto [first, last] = r.making_shards(n);
		for (int32_t q = first; q < last; q++)
			for (int x : directory.nodes_on(q))
				if (auto it = made_by_.find(x); it != made_by_.end() && o < it->second)
					return true;
	}
	const int32_t i = r.input_of_step(n);
	return i >= 0 && i <= told_step_;
}

void PeerArrivals::allreduces_told(int32_t step, int done)
{
	if (step < told_step_)
		return;
	told_allreduces_ = step > told_step_ ? done : std::max(told_allreduces_, done);
	told_step_ = step;
}

std::optional<int64_t> PeerArrivals::made_by(int x, int64_t o)
{
	auto [it, fresh] = made_by_.try_emplace(x, o);
	if (!fresh && o <= it->second)
		return std::nullopt;
	const int64_t before = fresh ? -1 : it->second;
	it->second = o;
	return before;
}

void PeerArrivals::kv_cache_dropped()
{
	told_step_ = -1;
	told_allreduces_ = 0;
	made_by_.clear();
}

// ---- KV cache transfer (KvCacheTransfer)

void KvCacheTransfer::asks(uint64_t now, const Settings &set)
{
	t_asked_ = now;
	gap_ = std::min<uint64_t>(ms_ns(set.poll_ms), std::max<uint64_t>(ms_ns(set.ask_after_ms), gap_ * 2));
}

void KvCacheTransfer::told_in_flight(int x, int32_t step_, uint64_t until_)
{
	from = x;
	step = step_;
	until = until_;
}

void KvCacheTransfer::transfer_ends()
{
	gap_ = 0;
	tried_.clear();
	from = -1;
	until = 0;
}

// Pieces whose giver has failed, or said it has them not, or sent none and answered no pull for failure_timeout_ms, go
// (BulkPulling::review_pieces), and the node asks again.
bool KvCacheTransfer::in_flight(const NodeRequest &c, const std::map<ValueName, IncomingValue> &incoming, const NodeContext &node) const
{
	const uint64_t now = node.now();
	if (from >= 0 && now < until && node.contacts.alive(from, now) && takes_kv_cache(c, step, node))
		return true;
	for (const auto &[n, k] : incoming)
		if (n.kind == v_kv_cache && takes_kv_cache(c, n.step, node))
			for (const auto &[x, i] : k.from)
				if (node.contacts.alive(x, now))
					return true;
	return false;
}

// ---- Checkpoint replication (CheckpointReplication)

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
