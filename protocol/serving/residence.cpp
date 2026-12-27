#include "protocol/serving/residence.h"

#include <algorithm>

#include "protocol/serving/values.h"

namespace protocol {

void Residence::load(ComputeSide &cmp)
{
	loading_ = shard_;
	loaded_ = -1;
	tables_loaded_ = tables_.count(env.layout.stage(shard_)) > 0;
	cmp.load(shard_, ++epoch_);
}

bool Residence::pull()
{
	const auto begin = [&](const Name &unit, uint64_t bytes) {
		const int32_t ranges = env.terms.ranges_of(bytes);
		pulled_ = Pulled{ unit, ranges, std::vector<bool>((size_t)ranges), 0, {} };
		return true;
	};
	const auto weights = [&](int32_t q) { return begin(weights_name(q, 0), env.terms.model.stages[(size_t)env.layout.stage(q)].shard_bytes); };
	const auto stage_tables = [&](int32_t g) { return begin(tables_name(g, 0), env.terms.model.stages[(size_t)g].tables_bytes); };
	if (loading_ < 0 && shard_ >= 0 && loaded_ != shard_ && !stored_.count(shard_) && !(pulled_ && pulled_->unit == weights_name(shard_, 0)))
		return weights(shard_);
	if (pulled_)
		return false;
	for (int q : env.layout.stores[(size_t)env.id])
		if (!stored_.count(q))
			return weights(q);
	const std::set<int> held = env.layout.tables_held(env.id);
	if (const int g = shard_ >= 0 ? env.layout.stage(shard_) : -1; held.count(g) && !tables_.count(g))
		return stage_tables(g);
	for (int g : held)
		if (!tables_.count(g))
			return stage_tables(g);
	return false;
}

bool Residence::answered(uint32_t of_epoch, bool ok)
{
	if (of_epoch != epoch_)
		return false;
	if (ok)
		loaded_ = loading_;
	else
		stored_changes_ += stored_.erase(loading_);
	loading_ = -1;
	return true;
}

std::vector<Name> Residence::lacked(int at_once) const
{
	std::vector<Name> out;
	if (!pulled_)
		return out;
	const int room = at_once - std::max(0, (int)pulled_->writing.size() - (unwritten_most - 1));
	for (int32_t r = 0; r < pulled_->ranges && (int)out.size() < room; r++)
		if (!pulled_->has(r) && !pulled_->writing.count(r)) {
			out.push_back(pulled_->unit);
			out.back().step = r;
		}
	return out;
}

void Residence::put(const Name &range, std::vector<char> &&bytes, NodeStorage &store)
{
	if (pulled_ && pulled_->unit == whole_of(range) && !pulled_->has(range.step) && !pulled_->writing.count(range.step)) {
		pulled_->writing.insert(range.step);
		store.range_write(range, (uint64_t)range.step * env.terms.range_bytes, std::move(bytes));
	}
}

void Residence::written(const Name &range, NodeStorage &store)
{
	if (!pulled_ || pulled_->unit != whole_of(range))
		return;
	pulled_->writing.erase(range.step);
	if (range.step >= 0 && range.step < pulled_->ranges && !pulled_->has(range.step)) {
		pulled_->written[(size_t)range.step] = true;
		pulled_->done++;
	}
	if (pulled_->done >= pulled_->ranges) {
		store.stored(pulled_->unit);
		stored_changes_ += (range.kind == Kind::weights ? stored_ : tables_).insert(range.at).second;
		pulled_.reset();
	}
}

uint64_t Residence::held_most(const Terms &t)
{
	int32_t most = 0;	// the ranges of the largest whole it may pull, weights or tables
	for (const auto &s : t.model.stages)
		most = std::max({ most, t.ranges_of(s.shard_bytes), t.ranges_of(s.tables_bytes) });
	return (uint64_t)(of_each * t.link.givers_at_once() + unwritten_most - 1) * (t.range_bytes + value_held) + ((uint64_t)most + 7) / 8;
}

}	// namespace protocol
