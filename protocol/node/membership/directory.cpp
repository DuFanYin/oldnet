// A node's directory of the other nodes' records (directory.h).
#include "protocol/node/membership/directory.h"

#include <algorithm>

namespace protocol {

Directory::Directory(const Layout &lay_, int self_)
	: lay(lay_), self(self_), entries(lay_.N), ready_on(lay_.S), on(lay_.S), homes(lay_.S), stored(lay_.S)
{
	for (int n = 0; n < lay.N; n++)
		homes[lay.home(n)].push_back(n);
	for (int n = 0; n < (int)lay.stores.size() && n < lay.N; n++)
		for (int q : lay.stores[n])
			if (q >= 0 && q < lay.S)
				stored[q].push_back(n);
}

void Directory::place(int n, bool in)
{
	const DirectoryEntry &e = entries[n];
	if (e.shard < 0 || e.shard >= lay.S)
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
		put(ready_on[e.shard]);
}

bool Directory::learn(int n, int32_t shard, bool ready, uint64_t version)
{
	if (!lay.is_node(n) || n == self || version <= entries[n].version)
		return false;
	DirectoryEntry &e = entries[n];
	if (e.shard != shard || e.ready != ready) {
		place(n, false);
		e.shard = shard;
		e.ready = ready;
		place(n, true);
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

const std::vector<int> &Directory::holders(int q) const
{
	static const std::vector<int> none;
	return q >= 0 && q < lay.S ? ready_on[q] : none;
}

const std::vector<int> &Directory::nodes_on(int q) const
{
	static const std::vector<int> none;
	return q >= 0 && q < lay.S ? on[q] : none;
}

std::vector<int> Directory::by_number(std::vector<int> &&v) const
{
	std::sort(v.begin(), v.end());
	v.erase(std::unique(v.begin(), v.end()), v.end());
	std::erase(v, self);
	return std::move(v);
}

std::vector<int> Directory::stage_holders(int g) const
{
	std::vector<int> out;
	if (g < 0 || g >= lay.G)
		return out;
	for (int k = 0; k < lay.P; k++) {
		const std::vector<int> &v = ready_on[lay.shard(g, k)];
		out.insert(out.end(), v.begin(), v.end());
	}
	return by_number(std::move(out));
}

std::vector<int> Directory::neighbours(int q) const
{
	std::vector<int> out;
	for (int s : lay.neighbour_shards(q)) {
		out.insert(out.end(), on[s].begin(), on[s].end());
		out.insert(out.end(), homes[s].begin(), homes[s].end());
	}
	return by_number(std::move(out));
}

std::vector<int> Directory::checkpoint_holders(int q) const
{
	std::vector<int> out;
	if (q < 0 || q >= lay.S)
		return out;
	out = on[q];
	out.insert(out.end(), stored[q].begin(), stored[q].end());
	return by_number(std::move(out));
}

std::vector<int> Directory::storers_off(int q) const
{
	std::vector<int> out;
	if (q < 0 || q >= lay.S)
		return out;
	for (int n : stored[q])
		if (n != self && entries[n].shard != q)
			out.push_back(n);
	return out;
}

// ---- Anti-entropy

void Directory::restart(uint32_t incarnation)
{
	rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(self + 1) + incarnation;
	told_older.assign(lay.N, 0);
	taken_from.assign(lay.N, 0);
}

namespace {

uint64_t mix(uint64_t z)	// splitmix64's
{
	z += 0x9e3779b97f4a7c15ULL;
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

} // namespace

// A sum, not an exclusive or: versions have a structure (an incarnation and a count of changes), which an
// exclusive or of them would cancel in patterns
uint64_t Directory::digest(int g, uint64_t own) const
{
	uint64_t d = 0;
	for (int x = g * DIGEST_GROUP; x < std::min(lay.N, (g + 1) * DIGEST_GROUP); x++)
		d += mix(mix((uint64_t)x) ^ version_of(x, own));
	return d;
}

std::vector<GroupVersions> Directory::versions(const std::vector<int> &gs, uint64_t own) const
{
	std::vector<GroupVersions> out;
	for (int g : gs) {
		GroupVersions v{ g, {} };
		for (int x = g * DIGEST_GROUP; x < std::min(lay.N, (g + 1) * DIGEST_GROUP); x++)
			v.versions.push_back(version_of(x, own));
		out.push_back(std::move(v));
	}
	return out;
}

int Directory::digest_to()
{
	rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
	int n = (int)((rng >> 33) % (uint64_t)(lay.N - 1));
	n += n >= self;
	return n;
}

std::vector<int> Directory::fitting(const std::vector<int> &gs, size_t k, int datagram_max)
{
	const size_t per = 4 + (size_t)DIGEST_GROUP * 8;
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
