// A node's directory of the other nodes' records (directory.h).
#include "protocol/directory.h"

#include <algorithm>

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
	if (n < 0 || n >= lay.N || n == self || version <= entries[n].version)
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

void Directory::heard_from(int n, uint64_t now, bool direct, bool heard_you)
{
	entries[n].heard = now;
	if (direct)
		entries[n].direct = now;
	if (direct && heard_you)
		entries[n].unheard = 0;
}

const std::vector<int> &Directory::holders(int q) const
{
	static const std::vector<int> none;
	return q >= 0 && q < lay.S ? ready_on[q] : none;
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
	const int g = lay.stage(q), k = lay.rank(q);
	std::vector<int> near;
	for (int kk = 0; kk < lay.P && g >= 0 && g < lay.G; kk++)
		near.push_back(lay.shard(g, kk));
	near.push_back(lay.shard(g + 1, k));
	near.push_back(lay.shard(g - 1, k));
	std::vector<int> out;
	for (int s : near)
		if (s >= 0 && s < lay.S) {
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

std::vector<int> Directory::there_but(int n, uint64_t now) const
{
	std::vector<int> out;
	for (int x = 0; x < lay.N; x++)
		if (x != self && x != n && there(x, now))
			out.push_back(x);
	return out;
}
