#include "protocol/serving/residence.h"

namespace protocol {

void Residence::load(ComputeSide &cmp)
{
	loading = shard;
	loaded = -1;
	tables_loaded = tables.count(layout.stage(shard)) > 0;
	cmp.load(shard, ++epoch);
}

bool Residence::pull()
{
	const auto begin = [&](const Name &unit, uint64_t bytes) {
		pulled = Pulled{ unit, terms.ranges_of(bytes), {}, {} };
		return true;
	};
	if (loading < 0 && shard >= 0 && loaded != shard && !stored.count(shard) && !(pulled && pulled->unit == weights_name(shard, 0)))
		return begin(weights_name(shard, 0), terms.model.stages[(size_t)layout.stage(shard)].shard_bytes);
	if (pulled)
		return false;
	for (int g : layout.tables_held(id))
		if (!tables.count(g))
			return begin(tables_name(g, 0), terms.model.stages[(size_t)g].tables_bytes);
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
	for (int32_t r = 0; pulled && r < pulled->ranges && (int)out.size() < at_once; r++)
		if (!pulled->written.count(r) && !pulled->writing.count(r)) {
			out.push_back(pulled->unit);
			out.back().step = r;
		}
	return out;
}

void Residence::put(const Name &range, std::vector<char> &&bytes, NodeStorage &store)
{
	if (pulled && pulled->unit == whole_of(range) && !pulled->written.count(range.step) && !pulled->writing.count(range.step)) {
		pulled->writing.insert(range.step);
		store.range_write(range, (uint64_t)range.step * terms.range_bytes, std::move(bytes));
	}
}

void Residence::written(const Name &range, NodeStorage &store)
{
	if (!pulled || pulled->unit != whole_of(range))
		return;
	pulled->writing.erase(range.step);
	pulled->written.insert(range.step);
	if ((int32_t)pulled->written.size() >= pulled->ranges) {
		store.stored(pulled->unit);
		stored_changes += (range.kind == Kind::weights ? stored : tables).insert(range.at).second;
		pulled.reset();
	}
}

}	// namespace protocol
