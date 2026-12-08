#include "swarm/control/view.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <tuple>

#include "model/util.h"

bool Entry::has(int n) const
{
	return std::find(members.begin(), members.end(), n) != members.end();
}

bool Entry::operator==(const Entry &o) const
{
	return gen == o.gen && by == o.by && loading == o.loading && members == o.members && acc == o.acc &&
	       gone == o.gone;
}

void View::init(const Plan &plan)
{
	S = plan.seats;
	N = (int)plan.nodes.size();
	P = plan.nodes[0].group >= 0 && plan.nodes[0].part.P > 0 ? plan.nodes[0].part.P : 1;
	G = S / P;
	W = N >= 5 ? 5 : N >= 3 ? 3 : N;
	seat.assign(S, Entry{});
	where.assign(N, -1);
	stores.assign(N, {});
	inc.assign(N, 1);
	dead_inc.assign(N, 0);
	leaf.assign(N, 0);
	store_cap = plan.store + 2;
	std::set<int> ls;
	for (const NodeSpec &n : plan.nodes) {
		const int q = n.id % S;
		seat[q].members.push_back(n.id);		// copy 0, 1, ...: listed in order
		where[n.id] = q;
		leaf[n.id] = n.leaf;
		ls.insert(n.leaf);
		for (int j = 0; j < plan.store; j++)
			stores[n.id].insert((q + j) % S);
	}
	leaves = (int)ls.size();
	for (int q = 0; q < S; q++)	// every node computes the same voters from the plan
		seat[q].acc = pick_voters(q, seat[q].members, {});
}

void View::declare_dead(int n, uint32_t at)
{
	if (n < 0 || n >= N)
		return;
	dead_inc[n] = std::max(dead_inc[n], at);
	if (dead(n) && where[n] >= 0 && !seat[where[n]].has(n))
		where[n] = -1;
}

bool View::revive(int n, uint32_t at)
{
	if (n < 0 || n >= N || at <= inc[n])
		return false;
	inc[n] = at;
	if (where[n] >= 0 && !seat[where[n]].has(n))
		where[n] = -1;
	return true;
}

bool View::adopt(int q, const Entry &e)
{
	if (q < 0 || q >= S)
		die("view: seat %d of %d", q, S);
	Entry &cur = seat[q];
	if (e.gen <= cur.gen)
		return false;
	for (int n : cur.members)
		if (!e.has(n) && where[n] == q)
			where[n] = -1;
	for (int n : e.members) {
		if (where[n] >= 0 && where[n] != q) {	// it moved here from another seat (a claim, a
			Entry &o = seat[where[n]];	// donation) before that seat's change came: not there
			o.members.erase(std::remove(o.members.begin(), o.members.end(), n), o.members.end());
		}
		where[n] = q;
	}
	cur = e;
	for (const auto &[n, at] : e.gone)
		declare_dead(n, at);
	return true;
}

std::vector<int> View::peers(int q) const
{
	std::vector<int> v;
	const int first = q - rank(q);
	for (int i = first; i < first + P; i++)
		if (i != q)
			v.push_back(i);
	return v;
}

std::vector<int> View::storers(int q) const
{
	std::vector<int> v;
	for (int n = 0; n < N; n++)
		if (!dead(n) && stores[n].count(q))
			v.push_back(n);
	return v;
}

std::vector<int> View::alive_members(int q) const
{
	std::vector<int> v;
	for (int n : seat[q].members)
		if (!dead(n))
			v.push_back(n);
	return v;
}

std::vector<int> View::pick_voters(int q, const std::vector<int> &keep, const std::set<int> &avoid) const
{
	std::vector<int> out;
	auto in = [&](int n) { return std::find(out.begin(), out.end(), n) != out.end(); };
	for (int n : keep)
		if ((int)out.size() < W && !dead(n) && !avoid.count(n) && !in(n))
			out.push_back(n);
	std::map<int, int> per;				// leaf -> voters on it so far
	std::set<int> with_member;
	for (int n : out)
		per[leaf[n]]++;
	for (int n : seat[q].members)
		with_member.insert(leaf[n]);
	std::map<int, std::vector<int>> by_leaf;
	for (int n = 0; n < N; n++)
		if (!dead(n) && !avoid.count(n))
			by_leaf[leaf[n]].push_back(n);
	while ((int)out.size() < W) {
		int best = -1;
		std::vector<int> cand;
		for (auto &[l, ns] : by_leaf) {
			std::vector<int> c;
			for (int n : ns)
				if (!in(n))
					c.push_back(n);
			if (c.empty())
				continue;
			auto key = [&](int x) { return std::make_tuple(per.count(x) ? per.at(x) : 0, (int)with_member.count(x), x); };
			if (best < 0 || key(l) < key(best)) {
				best = l;
				cand = c;
			}
		}
		if (best < 0)
			break;
		out.push_back(cand[q % cand.size()]);
		per[best]++;
	}
	return out;
}

std::vector<int> View::interest(int q, int self) const
{
	std::set<int> s;
	auto add = [&](int p) {
		if (p >= 0)
			s.insert(seat[p].members.begin(), seat[p].members.end());
	};
	add(q);
	for (int p : peers(q))
		add(p);
	add(up(q));
	add(down(q));
	if (group(q) == 0 || last_group(q))	// the owner orders group 0's steps, gets the last's tokens
		add(0);
	if (q == 0)
		for (int p = 0; p < S; p++)
			if (group(p) == 0 || last_group(p))
				add(p);
	s.insert(seat[q].acc.begin(), seat[q].acc.end());
	for (int n : storers(q))
		s.insert(n);
	std::vector<int> v;
	for (int n : s)
		if (n != self && !dead(n))
			v.push_back(n);
	return v;
}

std::string View::describe(int q) const
{
	std::string m, a;
	for (int n : seat[q].members)
		m += strf("%s%d%s", m.empty() ? "" : " ", n, dead(n) ? "x" : "");
	for (int n : seat[q].acc)
		a += strf("%s%d", a.empty() ? "" : " ", n);
	return strf("seat %d gen %u%s [%s] voters [%s]", q, seat[q].gen, seat[q].loading ? " loading" : "", m.c_str(),
		    a.c_str());
}

std::vector<char> pack_entry(int q, const Entry &e)
{
	std::vector<int32_t> w = { q, (int32_t)e.gen, e.by, e.loading ? 1 : 0, (int32_t)e.members.size(),
				   (int32_t)e.acc.size(), (int32_t)e.gone.size() };
	w.insert(w.end(), e.members.begin(), e.members.end());
	w.insert(w.end(), e.acc.begin(), e.acc.end());
	for (const auto &[n, at] : e.gone) {
		w.push_back(n);
		w.push_back((int32_t)at);
	}
	std::vector<char> d(w.size() * sizeof(int32_t));
	memcpy(d.data(), w.data(), d.size());
	return d;
}

bool unpack_entry(const char *d, size_t len, int &q, Entry &e, size_t *used)
{
	const size_t n = len / sizeof(int32_t);
	if (n < 7)
		return false;
	std::vector<int32_t> w(n);
	memcpy(w.data(), d, n * sizeof(int32_t));
	if (w[4] < 0 || w[5] < 0 || w[6] < 0 || w[4] > 4096 || w[5] > 4096 || w[6] > 4096)
		return false;
	const size_t need = 7 + (size_t)w[4] + (size_t)w[5] + 2 * (size_t)w[6];
	if (n < need)
		return false;
	q = w[0];
	e.gen = (uint32_t)w[1];
	e.by = w[2];
	e.loading = w[3] != 0;
	size_t i = 7;
	e.members.assign(w.begin() + i, w.begin() + i + w[4]);
	i += w[4];
	e.acc.assign(w.begin() + i, w.begin() + i + w[5]);
	i += w[5];
	e.gone.clear();
	for (int k = 0; k < w[6]; k++, i += 2)
		e.gone.emplace_back(w[i], (uint32_t)w[i + 1]);
	if (used)
		*used = need * sizeof(int32_t);
	return true;
}
