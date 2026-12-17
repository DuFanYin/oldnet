// A request's state across faults, at this node (state_recovery.h).
#include "protocol/node/state_recovery.h"

#include <algorithm>

#include "protocol/io.h"

using namespace base;

namespace protocol {

// ---- Checkpointing

bool Checkpointing::copying(int32_t step) const
{
	return std::any_of(copies_.begin(), copies_.end(), [&](const Copy &p) { return p.step == step; });
}

// A checkpoint is taken after the prompt's last step and every checkpoint_every generated tokens after it; not after
// the request's last step (nothing comes after it). In the prompt (prompt_checkpoints), after every chunks_kept chunks:
// a node keeps a value until the last stage is chunks_kept chunks past its step, so the newest checkpoint at or below
// the last stage's step has every value of the steps after it still kept (before the first one, the empty state has)
bool Checkpointing::checkpoint_step(int32_t i, int32_t M, int32_t last, const Settings &set)
{
	if (set.checkpoint_every <= 0 || M < 1 || i < 0 || i >= last)
		return false;
	if (i < M - 1)
		return set.prompt_checkpoints && (i + 1) % std::max(set.chunks_kept, 1) == 0;
	return (i - (M - 1)) % set.checkpoint_every == 0;
}

// The checkpoint whose copies go next, of its shard's this node holds not older than the drop line: the newest a node
// could start from were the shard lost now, past those of which a whole copy has left this node (out) or one is on its
// way. Its bound, Get's as this node knows it: the farthest of the attempt's start, the common checkpoint, the last
// stage's step it knows (top), and the one its own steps show (stage 0 begins step i once the last stage has done i -
// the steps in flight). Else the oldest past them: the next to be of use. Else the newest, to more storers. The newest
// first would not do: a shard's checkpoint is ahead of the last stage until it gets there (the steps in flight, several
// chunks in a prompt), and one past the bound is of no use to a node that takes the shard over meanwhile; nor the
// oldest first: copies that fell behind (a slow link, a silent storer) would go out farther and farther behind the last
// stage, and one more than chunks_kept chunks behind it is of no use either (the values after it are no longer kept).
int32_t Checkpointing::next(int32_t line, const ShardState &state, int32_t top, const CommonCheckpoint &common,
			    const StoredCheckpoints::Held *held, int32_t M, uint64_t attempt, const NodeFacts &node) const
{
	int32_t hi = std::max({ attempt_start(attempt), top, common.common() });
	if (state.done() != NO_STATE)
		hi = std::max(hi, state.done() - StepComputation::in_flight_at(state.done(), M, node.set, node.lay.G));
	int32_t past = out_;
	for (const auto &p : copies_)
		past = std::max(past, p.step);
	int32_t usable = NO_STATE, oldest = NO_STATE, newest = NO_STATE;
	if (held)
		for (const auto &[q, k] : *held) {
			const int32_t s = q.second;
			if (q.first != node.shard || s < line)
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

void Checkpointing::take(int32_t step, int32_t line, bool usable, int32_t M, int32_t last, const Settings &set)
{
	if (checkpoint_step(step, M, last, set) && step >= line && usable)
		taking_ = step;
}

Checkpointing::Reviewed Checkpointing::review(uint32_t req, int32_t shard, int32_t line, uint64_t now, uint64_t gone,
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
		if (p.step >= line && !left && (waits || now < p.t + gone)) {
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
int Checkpointing::copy_begins(uint64_t now, const std::set<int32_t> &held)
{
	if (!held.count(push_) && (int)held.size() >= CHECKPOINTS_GIVEN_MOST)
		return -1;
	const int x = push_left_.front();
	push_left_.erase(push_left_.begin());
	copies_.push_back({ push_, x, now });
	push_turn = x;
	return x;
}

void Checkpointing::from_first()
{
	out_ = push_ = NO_STATE;
	push_left_.clear();
}

void Checkpointing::shard_left()
{
	from_first();
	copies_.clear();
}

// ---- StateRecovery

bool StateRecovery::told_holder(int32_t step_, int x) const
{
	auto t = told_.find(step_);
	return t != told_.end() && std::find(t->second.begin(), t->second.end(), x) != t->second.end();
}

bool StateRecovery::dead_checkpoint(int32_t step_, const NodeFacts &node) const
{
	auto d = dead_.find(step_);
	if (d == dead_.end())
		return false;
	for (int x : holders(ValueName{ V_CHECKPOINT, 0, node.shard, step_ }, node))
		if (x != node.id && node.lay.is_node(x) && node.contacts.there(x, node.now()) && !d->second.count(x))
			return false;
	return true;
}

// Whom checkpoint n (X(n.at, n.step)) is pulled from, and who must have said it has not for a dead end: the nodes the
// directory has on its shard and the layout's storers of it, and (any_holder) those the client told this node of for
// its own shard
std::vector<int> StateRecovery::holders(const ValueName &n, const NodeFacts &node) const
{
	std::vector<int> out = node.directory.checkpoint_holders(n.at);
	auto t = told_.find(n.step);
	if (node.set.any_holder && n.at == node.shard && t != told_.end())
		for (int x : t->second)
			if (std::find(out.begin(), out.end(), x) == out.end())
				out.push_back(x);
	return out;
}

void StateRecovery::attempt_begins()
{
	told_.clear();
	dead_.clear();
}

void StateRecovery::shard_left()
{
	told_.clear();
	dead_.clear();
	concluded(StateSource{}, false, NO_STATE, {});
	outputs_held_by_none_.clear();
}

void StateRecovery::holders_told(const std::vector<std::pair<int32_t, int>> &holders, int N)
{
	told_.clear();
	for (const auto &[st, x] : holders)
		if (x >= 0 && x < N)
			told_[st].push_back(x);
}

void StateRecovery::dead_found(int32_t step_, const MissingValue *m)
{
	std::set<int> &no = dead_[step_];
	if (m)
		for (const auto &[x, a] : m->answers)
			no.insert(x);
}

void StateTransfer::asks(uint64_t now, const Settings &set)
{
	t_asked_ = now;
	gap_ = std::min<uint64_t>(ms_ns(set.poll_ms), std::max<uint64_t>(ms_ns(set.ask_after_ms), gap_ * 2));
}

void StateTransfer::on_its_way(int x, int32_t step_, uint64_t until_)
{
	from = x;
	step = step_;
	until = until_;
}

void StateTransfer::transfer_ends()
{
	gap_ = 0;
	tried_.clear();
	from = -1;
	until = 0;
}

}	// namespace protocol
