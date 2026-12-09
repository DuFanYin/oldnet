// Lost seats claimed (the design notes, sections 2.5 and 10): the part of reconciliation where
// no member of a seat is doing it, so that the one to write its entry is not in it. The seat's
// candidates are given a hint by whoever finds it lost (look.cpp), and each keeps a claim until the
// seat's entry changes: a candidate busy now (reading a share for another claim, a copy whose primary
// it does not hear) claims it once it is free. The first candidate free to claim writes itself in;
// who that is, is asked, never inferred from the view, which after a mass loss is the least right it
// ever is (the nodes gone stand in it as nodes with nothing to do, ahead of most that are left): when
// the seat has been lost CLAIM_BEATS a candidate looks at it itself, and if it finds it lost asks the
// candidates before it, nearest first and twice as many each time, whether they would claim it now;
// it waits only for one that says so, and nobody waits for a place in the order.
// The candidates, in an order every node computes alike from what changes least: the nodes that may
// leave what they do (idle ones, copies of seats that keep another member; a seat's members are not
// candidates for it), those storing the seat first (they read it), then the others (they copy the
// share from a node storing it first); within each, the spares of the layout first, then by a hash of
// seat and node. A seat without a primary comes before a seat short of a copy: a node loading or
// joining to be a copy may still claim (it gives the join up).
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

static uint64_t mixq(int q, int n)
{
	uint64_t h = ((uint64_t)q * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)n * 0xc2b2ae3d27d4eb4fULL);
	h ^= h >> 29;
	h *= 0xbf58476d1ce4e5b9ULL;
	return (h ^ (h >> 32)) >> 2;
}

std::vector<int> Membership::candidates(int q) const
{
	std::vector<std::pair<uint64_t, int>> cand;
	for (int n = 0; n < c.lay.N; n++) {
		if (view.seat[q].has(n))
			continue;
		const int p = view.where[n];
		if (p >= 0 && (view.seat[p].primary() == n || view.seat[p].members.size() < 2))
			continue;
		const uint64_t k = (view.stores[n].count(q) ? 0 : 1ULL << 63) | (c.lay.start[n] < 0 ? 0 : 1ULL << 62) |
				   mixq(q, n);
		cand.push_back({ k, n });
	}
	std::sort(cand.begin(), cand.end());
	std::vector<int> out;
	for (const auto &x : cand)
		out.push_back(x.second);
	return out;
}

// may this node claim now? not as a primary, nor while reading a share for a claim; a copy only while
// it hears its primary (it does not leave a seat it may have to take over)
bool Membership::may_claim() const
{
	switch (role.kind) {
	case Role::primary:
		return false;
	case Role::loading:
		return join.has_value();
	case Role::copy: {
		const int p = view.seat[role.q].primary();
		return p >= 0 && p != c.id && !prober.quiet(p, c.beats(SUSPECT_BEATS));
	}
	default:
		return true;
	}
}

bool Membership::claiming(int q) const
{
	auto it = claims.find(q);
	return it != claims.end() && view.seat[q].is(it->second.gen, it->second.by) && may_claim();
}

// seat q's entry here is of no member doing it: a candidate keeps a claim for it
void Membership::lost(int q)
{
	if (q < 0 || q >= view.S || q == role.held())
		return;
	const Entry &e = view.seat[q];
	auto old = claims.find(q);
	if (old != claims.end() && e.is(old->second.gen, old->second.by))
		return;
	const std::vector<int> cand = candidates(q);
	auto me = std::find(cand.begin(), cand.end(), c.id);
	if (me == cand.end())
		return;
	Claim cl;
	cl.gen = e.gen;
	cl.by = e.by;
	cl.at = c.now + c.beats(CLAIM_BEATS);
	claims.insert_or_assign(q, std::move(cl));
}

// the earlier candidates asked whether they would claim seat q: the next of them, going back from
// this node, EARLIER first and then as many as were asked so far (a row of nodes gone is passed in
// few questions' time); false if none are left
bool Membership::ask_earlier(int q, Claim &cl)
{
	const std::vector<int> cand = candidates(q);
	const size_t me = std::find(cand.begin(), cand.end(), c.id) - cand.begin();
	if (me >= cand.size() || cl.back >= me)
		return false;
	const size_t hi = me - cl.back, many = std::max<size_t>(EARLIER, cl.back), lo = hi > many ? hi - many : 0;
	cl.earlier = prober.poll(std::vector<int>(cand.begin() + lo, cand.begin() + hi), q, c.beats(PROBE_BEATS));
	cl.back = me - lo;
	return true;
}

// the claims whose time came, while this node is free to claim. The seat is looked at: a member doing
// it, the claim goes; it cannot be told, later. Found lost: the earlier candidates are asked, and (not
// storing its share) the nodes storing it. An earlier one that would claim it: asked again later. Else
// claimed, from storage, or copied from a node storing it that answered (none answering: later).
void Membership::claims_due()
{
	const bool free = may_claim();
	for (auto it = claims.begin(); it != claims.end();) {
		const int q = it->first;
		Claim &cl = it->second;
		const Entry &e = view.seat[q];
		if (!e.is(cl.gen, cl.by) || q == role.held()) {	// claimed by another, or changed
			it = claims.erase(it);
			continue;
		}
		auto later = [&] {
			cl.asking = false;
			cl.at = c.now + c.beats(CLAIM_STEP_BEATS);
			++it;
		};
		if (!free) {			// kept: claimed once this node is free
			cl.asking = false;
			++it;
			continue;
		}
		if (c.now < cl.at) {
			++it;
			continue;
		}
		if (!cl.asking) {
			look(q);
			const Found *f = found(q);
			if (!f)
				++it;		// being looked at
			else if (f->what == Found::wait)
				later();
			else if (f->what != Found::lost)
				it = claims.erase(it);
			else {
				cl.asking = true;
				cl.back = 0;
				ask_earlier(q, cl);
				std::vector<int> st;
				if (!storing(q))
					st = view.storers(q);
				cl.sources = prober.poll(st, q, c.beats(PROBE_BEATS));
				++it;
			}
			continue;
		}
		prober.collect(cl.earlier);
		prober.collect(cl.sources);
		bool earlier = false;
		for (const auto &[n, a] : cl.earlier.got)
			earlier = earlier || a.claiming;
		if (earlier) {
			later();
			continue;
		}
		if (!prober.over(cl.earlier) || ask_earlier(q, cl)) {	// none of these: the ones before them
			++it;
			continue;
		}
		int from = -1;
		if (!storing(q)) {
			if (!prober.over(cl.sources)) {
				++it;
				continue;
			}
			if (cl.sources.got.empty()) {
				c.logf("seat %d: no node storing it answers: claimed later", q);
				later();
				continue;
			}
			auto src = cl.sources.got.begin();	// spread over those that answered: the copies
			std::advance(src, mixq(q, c.id) % cl.sources.got.size());	// share their links
			from = src->first;
		}
		it = claims.erase(it);
		claim(q, from);
	}
}

// claim seat q: written loading (the other candidates are told too: they hold claims for it), its
// share read (from storage, or copied from `from` first), then written loaded (Membership::loaded);
// with the share in memory already (this node did the seat before), written loaded at once. The
// primary of the seat this node was a copy of is to look at it (this node answers that it does
// something else, and is dropped)
void Membership::claim(int q, int from)
{
	if (!may_claim())
		return;
	const int old = role.held();
	const bool ready = c.share == q && role.kind == Role::idle;
	Entry ne = view.seat[q];
	ne.members = { c.id };
	ne.loading = !ready;
	write(q, ne, ready ? "claims, its share in memory" : "claims", candidates(q));	// those told it was
	if (view.seat[q].primary() != c.id)					// lost are told it is claimed
		return;
	if (join)
		c.logf("gives up joining seat %d: seat %d has no primary", join->q, q);
	join.reset();
	if (ready) {
		set_role(Role{ Role::primary, q });
		return;
	}
	set_role(Role{ Role::loading, q });
	if (old >= 0)
		hint(old, { view.seat[old].primary() });
	if (from >= 0) {
		c.logf("copies seat %d's share from node %d", q, from);
		make_room();
	}
	c.load(q, from);
}
