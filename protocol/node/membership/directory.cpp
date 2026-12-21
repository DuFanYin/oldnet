// A node's directory of the other nodes' records (directory.h).
#include "protocol/node/membership/directory.h"

#include <algorithm>

#include "protocol/order.h"

namespace protocol {

Directory::Directory(const Layout &layout_, int self_)
	: layout(layout_), self(self_), entries(layout_.N), ready_on_(layout_.S), on(layout_.S), homes(layout_.S), stored(layout_.S)
{
	for (int n = 0; n < layout.N; n++)
		homes[layout.home(n)].push_back(n);
	for (int n = 0; n < (int)layout.stores.size() && n < layout.N; n++)
		for (int q : layout.stores[n])
			if (q >= 0 && q < layout.S)
				stored[q].push_back(n);
}

void Directory::set_listed(int n, bool in)
{
	const DirectoryEntry &e = entries[n];
	if (e.shard < 0 || e.shard >= layout.S)
		return;
	auto put = [&](std::vector<int> &v) {
		auto it = std::lower_bound(v.begin(), v.end(), n);
		if (in)
			v.insert(it, n);
		else if (it != v.end() && *it == n)
			v.erase(it);
	};
	put(on[e.shard]);
	if (e.ready)
		put(ready_on_[e.shard]);
}

bool Directory::learn(int n, int32_t shard, bool ready, uint64_t version)
{
	if (!layout.is_node(n) || n == self || version <= entries[n].version)
		return false;
	DirectoryEntry &e = entries[n];
	if (e.shard != shard || e.ready != ready) {
		changes_++;
		set_listed(n, false);
		e.shard = shard;
		e.ready = ready;
		set_listed(n, true);
	}
	e.version = version;
	e.counter = 0;
	return true;
}

bool Directory::told(int n, uint64_t version, uint32_t counter)
{
	DirectoryEntry &e = entries[n];
	if (version != e.version || counter <= e.counter)	// an older telling of it
		return false;
	e.counter = counter;
	return true;
}

const std::vector<int> &Directory::ready_on(int q) const
{
	static const std::vector<int> none;
	return q >= 0 && q < layout.S ? ready_on_[q] : none;
}

const std::vector<int> &Directory::nodes_on(int q) const
{
	static const std::vector<int> none;
	return q >= 0 && q < layout.S ? on[q] : none;
}

std::vector<int> Directory::by_number(std::vector<int> &&v) const
{
	std::sort(v.begin(), v.end());
	v.erase(std::unique(v.begin(), v.end()), v.end());
	std::erase(v, self);
	return std::move(v);
}

std::vector<int> Directory::ready_on_stage(int g) const
{
	std::vector<int> out;
	if (g < 0 || g >= layout.G)
		return out;
	for (int k = 0; k < layout.P; k++) {
		const std::vector<int> &v = ready_on_[layout.shard(g, k)];
		out.insert(out.end(), v.begin(), v.end());
	}
	return by_number(std::move(out));
}

std::vector<int> Directory::neighbours(int q) const
{
	std::vector<int> out;
	for (int s : layout.neighbour_shards(q)) {
		out.insert(out.end(), on[s].begin(), on[s].end());
		out.insert(out.end(), homes[s].begin(), homes[s].end());
	}
	return by_number(std::move(out));
}

std::vector<int> Directory::checkpoint_sources(int q) const
{
	std::vector<int> out;
	if (q < 0 || q >= layout.S)
		return out;
	out = on[q];
	out.insert(out.end(), stored[q].begin(), stored[q].end());
	return by_number(std::move(out));
}

std::vector<int> Directory::shard_holders(int q) const
{
	std::vector<int> out;
	if (q < 0 || q >= layout.S)
		return out;
	out = ready_on_[q];
	out.insert(out.end(), stored[q].begin(), stored[q].end());
	return by_number(std::move(out));
}

std::vector<int> Directory::storage_locations_off(int q) const
{
	std::vector<int> out;
	if (q < 0 || q >= layout.S)
		return out;
	for (int n : stored[q])
		if (n != self && entries[n].shard != q)
			out.push_back(n);
	return out;
}

// ---- Anti-entropy

void Directory::restart(uint32_t incarnation)
{
	rng = golden_ratio64 * (uint64_t)(self + 1) + incarnation;
	told_older.assign(layout.N, 0);
	taken_from.assign(layout.N, 0);
}

// A sum, not an exclusive or: versions have a structure (an incarnation and a count of changes), which an
// exclusive or of them would cancel in patterns
uint64_t Directory::digest(int g, uint64_t own) const
{
	uint64_t d = 0;
	for (int x = g * digest_group; x < std::min(layout.N, (g + 1) * digest_group); x++)
		d += mix64((mix64((uint64_t)x + golden_ratio64) ^ version_of(x, own)) + golden_ratio64);	// splitmix64 twice
	return d;
}

std::vector<GroupVersions> Directory::versions(const std::vector<int> &gs, uint64_t own) const
{
	std::vector<GroupVersions> out;
	for (int g : gs) {
		GroupVersions v{ g, {} };
		for (int x = g * digest_group; x < std::min(layout.N, (g + 1) * digest_group); x++)
			v.versions.push_back(version_of(x, own));
		out.push_back(std::move(v));
	}
	return out;
}

int Directory::digest_to()
{
	rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
	int n = (int)((rng >> 33) % (uint64_t)(layout.N - 1));
	n += n >= self;
	return n;
}

std::vector<int> Directory::fitting(const std::vector<int> &gs, size_t k, int datagram_max)
{
	const size_t per = 4 + (size_t)digest_group * 8;
	std::vector<int> out;
	for (size_t i = 0; i < gs.size(); i++)
		if (out.empty() || 4 + (out.size() + 1) * per <= (size_t)datagram_max)
			out.push_back(gs[(k + i) % gs.size()]);
	return out;
}

bool Directory::tells_older(int x, uint64_t now, uint64_t every)
{
	if (!entries[x].version || (told_older[x] && now - told_older[x] < every))
		return false;
	told_older[x] = now;
	return true;
}

}	// namespace protocol
