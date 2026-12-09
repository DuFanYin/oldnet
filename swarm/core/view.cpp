#include "swarm/core/view.h"

#include <algorithm>
#include <cstring>

bool Entry::has(int n) const
{
	return std::find(members.begin(), members.end(), n) != members.end();
}

bool Entry::operator==(const Entry &o) const
{
	return gen == o.gen && by == o.by && loading == o.loading && members == o.members;
}

void View::init(const Layout &lay)
{
	S = lay.S;
	N = lay.N;
	seat.assign(S, Entry{});
	where.assign(N, -1);
	stores = lay.stores;
	for (int n = 0; n < N; n++)		// copy 0, 1, ...: listed in node order
		if (lay.start[n] >= 0) {
			seat[lay.start[n]].members.push_back(n);
			where[n] = lay.start[n];
		}
}

bool View::adopt(int q, const Entry &e)
{
	if (q < 0 || q >= S || !e.newer_than(seat[q]))
		return false;
	for (int n : seat[q].members)
		if (!e.has(n) && where[n] == q)
			where[n] = -1;
	for (int n : e.members)		// a node listed by two seats' entries (it moved before the old
		if (n >= 0 && n < N)	// seat's change came): where it was listed last
			where[n] = q;
	seat[q] = e;
	return true;
}

std::vector<int> View::storers(int q) const
{
	std::vector<int> out;
	for (int n = 0; n < N; n++)
		if (stores[n].count(q))
			out.push_back(n);
	return out;
}

std::string View::describe(int q) const
{
	const Entry &e = seat[q];
	std::string s = "seat " + std::to_string(q) + " gen " + std::to_string(e.gen) + " by " + std::to_string(e.by) +
			(e.loading ? " loading" : "") + " [";
	for (size_t i = 0; i < e.members.size(); i++)
		s += (i ? " " : "") + std::to_string(e.members[i]);
	return s + "]";
}

template <typename T> static void put(std::vector<char> &d, const T &v)
{
	d.insert(d.end(), (const char *)&v, (const char *)&v + sizeof(v));
}

std::vector<char> pack_entry(int q, const Entry &e)
{
	std::vector<char> d;
	put(d, (int32_t)q);
	put(d, e.gen);
	put(d, (int32_t)e.by);
	put(d, (int32_t)e.loading);
	put(d, (int32_t)e.members.size());
	for (int n : e.members)
		put(d, (int32_t)n);
	return d;
}

bool unpack_entry(const char *d, size_t len, int &q, Entry &e, size_t *used)
{
	const size_t head = 5 * sizeof(int32_t);
	if (len < head)
		return false;
	int32_t w[5];
	memcpy(w, d, head);
	if (w[4] < 0 || len < head + (size_t)w[4] * sizeof(int32_t))
		return false;
	Entry x;
	x.gen = (uint32_t)w[1];
	x.by = w[2];
	x.loading = w[3] != 0;
	x.members.resize(w[4]);
	memcpy(x.members.data(), d + head, (size_t)w[4] * sizeof(int32_t));
	q = w[0];
	e = std::move(x);
	if (used)
		*used = head + (size_t)w[4] * sizeof(int32_t);
	return true;
}
