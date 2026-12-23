#include "protocol/residence.h"

namespace protocol {

void Residence::load(ComputeSide &cmp)
{
	loading = shard;
	loaded = -1;
	cmp.load(shard, ++epoch);
}

bool Residence::pull(const ComputeSide &cmp)
{
	if (loading >= 0 || shard < 0 || loaded == shard || stored.count(shard) || (pulled && pulled->q == shard))
		return false;
	pulled = Pulled{ shard, (int32_t)((cmp.shard_bytes(shard) + range_bytes - 1) / range_bytes), {}, {} };
	return true;
}

bool Residence::answered(uint32_t of_epoch, bool ok)
{
	if (of_epoch != epoch)
		return false;
	if (ok)
		loaded = loading;
	else
		stored.erase(loading);
	loading = -1;
	return true;
}

std::vector<Name> Residence::lacked() const
{
	std::vector<Name> out;
	for (int32_t r = 0; pulled && r < pulled->ranges && out.size() < 2; r++)
		if (!pulled->written.count(r) && !pulled->writing.count(r))
			out.push_back(weights_name(pulled->q, r));
	return out;
}

void Residence::put(const Name &range, std::vector<char> &&bytes, NodeStorage &store)
{
	if (pulled && pulled->q == range.at && !pulled->written.count(range.step) && !pulled->writing.count(range.step)) {
		pulled->writing.insert(range.step);
		store.shard_write(range.at, range.step, (uint64_t)range.step * range_bytes, std::move(bytes));
	}
}

void Residence::written(int q, int r, NodeStorage &store)
{
	if (!pulled || pulled->q != q)
		return;
	pulled->writing.erase(r);
	pulled->written.insert(r);
	if ((int32_t)pulled->written.size() == pulled->ranges) {
		store.shard_stored(q);
		stored.insert(q);
		pulled.reset();
	}
}

}	// namespace protocol
