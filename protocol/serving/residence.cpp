#include "protocol/serving/residence.h"

#include <algorithm>

#include "protocol/serving/values.h"

namespace protocol {

void Residence::load(ComputeSide &cmp)
{
	loading = shard;
	loaded = -1;
	tables_loaded = tables.count(env.layout.stage(shard)) > 0;
	cmp.load(shard, ++epoch);
}

bool Residence::pull()
{
	const auto begin = [&](const Name &unit, uint64_t bytes) {
		const int32_t ranges = env.terms.ranges_of(bytes);
		pulled = Pulled{ unit, ranges, std::vector<bool>((size_t)ranges), 0, {} };
		return true;
	};
	const auto weights = [&](int32_t q) { return begin(weights_name(q, 0), env.terms.model.stages[(size_t)env.layout.stage(q)].shard_bytes); };
	const auto stage_tables = [&](int32_t g) { return begin(tables_name(g, 0), env.terms.model.stages[(size_t)g].tables_bytes); };
	if (loading < 0 && shard >= 0 && loaded != shard && !stored.count(shard) && !(pulled && pulled->unit == weights_name(shard, 0)))
		return weights(shard);
	if (pulled)
		return false;
	for (int q : env.layout.stores[(size_t)env.id])
		if (!stored.count(q))
			return weights(q);
	const std::set<int> held = env.layout.tables_held(env.id);
	if (const int g = shard >= 0 ? env.layout.stage(shard) : -1; held.count(g) && !tables.count(g))
		return stage_tables(g);
	for (int g : held)
		if (!tables.count(g))
			return stage_tables(g);
	return false;
}

bool Residence::answered(uint32_t of_epoch, bool ok)
{
	if (of_epoch != epoch)
		return false;
	if (ok)
		loaded = loading;
	else
		stored_changes += stored.erase(loading);
	loading = -1;
	return true;
}

std::vector<Name> Residence::lacked(int at_once) const
{
	std::vector<Name> out;
	if (!pulled)
		return out;
	const int room = at_once - std::max(0, (int)pulled->writing.size() - (unwritten_most - 1));
	for (int32_t r = 0; r < pulled->ranges && (int)out.size() < room; r++)
		if (!pulled->has(r) && !pulled->writing.count(r)) {
			out.push_back(pulled->unit);
			out.back().step = r;
		}
	return out;
}

void Residence::put(const Name &range, std::vector<char> &&bytes, NodeStorage &store)
{
	if (pulled && pulled->unit == whole_of(range) && !pulled->has(range.step) && !pulled->writing.count(range.step)) {
		pulled->writing.insert(range.step);
		store.range_write(range, (uint64_t)range.step * env.terms.range_bytes, std::move(bytes));
	}
}

void Residence::written(const Name &range, NodeStorage &store)
{
	if (!pulled || pulled->unit != whole_of(range))
		return;
	pulled->writing.erase(range.step);
	if (range.step >= 0 && range.step < pulled->ranges && !pulled->has(range.step)) {
		pulled->written[(size_t)range.step] = true;
		pulled->done++;
	}
	if (pulled->done >= pulled->ranges) {
		store.stored(pulled->unit);
		stored_changes += (range.kind == Kind::weights ? stored : tables).insert(range.at).second;
		pulled.reset();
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
