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

Found assess(const Entry &e, const std::vector<Said> &said)
{
	Found f;
	const size_t n = e.members.size();
	size_t first = n;		// the first member doing it
	bool out = false, unknown = false;
	for (size_t i = 0; i < n; i++) {
		if (said[i] == Said::doing && first == n)
			first = i;
		out = out || said[i] == Said::out;
		unknown = unknown || said[i] == Said::unknown;
	}
	if (n > 0 && said[0] == Said::unknown)
		f.what = Found::wait;
	else if (first == n)
		f.what = unknown ? Found::wait : Found::lost;
	else if (out) {
		f.what = Found::fix;
		f.e = e;
		f.e.members = { e.members[first] };
		for (size_t i = 0; i < n; i++)
			if (i != first && said[i] != Said::out)
				f.e.members.push_back(e.members[i]);
	}
	return f;
}

void View::init(const Layout &lay)
{
	S = lay.S;
	N = lay.N;
	seat.assign(S, Entry{});
	where.assign(N, -1);
	stores = lay.stores;
	stores_ver.assign(N, 0);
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

bool View::adopt_stored(int n, uint32_t ver, const std::set<int> &seats)
{
	if (n < 0 || n >= N || ver <= stores_ver[n])
		return false;
	stores_ver[n] = ver;
	stores[n] = seats;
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

const char *Role::name() const
{
	static const char *names[] = { "idle", "loading", "joining", "copy", "primary" };
	return names[kind];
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

std::vector<char> pack_answer(const Answer &a)
{
	std::vector<char> d;
	put(d, (int32_t)a.role.kind);
	put(d, (int32_t)a.role.q);
	put(d, (int32_t)a.claiming);
	put(d, (int32_t)a.state.size());
	d.insert(d.end(), a.state.begin(), a.state.end());
	if (a.q >= 0) {
		const std::vector<char> e = pack_entry(a.q, a.e);
		d.insert(d.end(), e.begin(), e.end());
	}
	return d;
}

bool unpack_answer(const char *d, size_t len, Answer &a)
{
	int32_t w[4];
	if (len < sizeof(w))
		return false;
	memcpy(w, d, sizeof(w));
	if (w[0] < Role::idle || w[0] > Role::primary || w[3] < 0 || len < sizeof(w) + (size_t)w[3])
		return false;
	Answer x;
	x.role = Role{ (Role::Kind)w[0], w[1] };
	x.claiming = w[2] != 0;
	x.state.assign(d + sizeof(w), d + sizeof(w) + w[3]);
	const size_t at = sizeof(w) + (size_t)w[3];
	if (len > at && !unpack_entry(d + at, len - at, x.q, x.e))
		return false;
	a = std::move(x);
	return true;
}

std::vector<char> pack_stored(uint32_t ver, const std::set<int> &seats)
{
	std::vector<char> d;
	put(d, ver);
	put(d, (int32_t)seats.size());
	for (int q : seats)
		put(d, (int32_t)q);
	return d;
}

bool unpack_stored(const char *d, size_t len, uint32_t &ver, std::set<int> &seats)
{
	const size_t head = sizeof(uint32_t) + sizeof(int32_t);
	if (len < head)
		return false;
	int32_t n;
	memcpy(&ver, d, sizeof(ver));
	memcpy(&n, d + sizeof(ver), sizeof(n));
	if (n < 0 || len < head + (size_t)n * sizeof(int32_t))
		return false;
	seats.clear();
	for (int32_t i = 0; i < n; i++) {
		int32_t q;
		memcpy(&q, d + head + (size_t)i * sizeof(q), sizeof(q));
		seats.insert(q);
	}
	return true;
}
