// Recovery (the design notes, sections 2.1, 2.3-6): entries written, announced and taken in;
// what taking one in does here (becoming a seat's primary, stepping down to a copy or to idle:
// demotion, a new owner telling its client); a copy taking a seat over from a gone primary (L1), a
// primary dropping a gone copy, a node storing a lost seat claiming it (L2).
//
// No votes: any change is written as gen + 1 by its writer and taken by whoever sees it to be greater
// than the entry it has (View::adopt). Two writers of one generation are settled by the writer's
// number; the one that loses steps down and keeps its state.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

// a change of seat q by this node: generation + 1, taken here, announced
void Core::write(int q, Entry ne, const char *what)
{
	const Entry before = view.seat[q];
	ne.gen = before.gen + 1;
	ne.by = id;
	logf("%s: %s", what, (view.describe(q) + " -> gen " + std::to_string(ne.gen)).c_str());
	if (!apply_view(q, ne))
		return;
	announce(q, ne, before.members);
}

// an entry to the nodes the seat concerns, its old members and its new ones
void Core::announce(int q, const Entry &e, const std::vector<int> &also)
{
	std::set<int> to(also.begin(), also.end());
	for (int n : interest(q))
		to.insert(n);
	for (int n : e.members)
		to.insert(n);
	to.erase(id);
	Msg v = msg(MSG_VIEW);
	v.data = pack_entry(q, e);
	for (int n : to)
		send(n, Msg(v));
}

// e for seat q, taken if greater (View::adopt), and what follows from it here: this node's own seat
// changing hands; the nodes that sent this seat messages send its new primary the last ones again
bool Core::apply_view(int q, const Entry &e)
{
	if (q < 0 || q >= view.S)
		return false;
	const Entry before = view.seat[q];
	if (!view.adopt(q, e))
		return false;
	logf("%s", view.describe(q).c_str());
	for (int n : before.members)		// checks of nodes no longer in it
		if (!e.has(n) && q == seat)
			checks.erase(n);
	if (q == join_seat && e.has(id) && seat < 0) {	// joined
		seat = q;
		lk = lay.links[q];
		join_seat = -1;
		logf("joins %s", view.describe(q).c_str());
	} else if (q == seat && is_primary())
		for (int n : e.members)
			joining.erase(n);
	if (q == seat) {
		if (!e.has(id)) {		// not a member any more: idle, its share kept (it may join again)
			if (before.primary() == id)
				stop_primary();
			for (auto &[s, sq] : seqs)
				if (sq.has_state) {
					io.forget(s);
					sq.has_state = false;
				}
			logf("steps down from seat %d: idle", q);
			seat = -1;
		} else if (e.primary() == id && before.primary() != id && !e.loading)
			become_primary(e.by == before.primary() && e.by >= 0);
		else if (before.primary() == id && e.primary() != id) {
			stop_primary();
			logf("steps down to a copy of seat %d", q);
		}
	}
	const int np = e.primary();
	if (np != before.primary() && np >= 0 && np != id) {	// its new primary: the last steps sent it
		for (const auto &[key, d] : kept)
			if (key.first == q) {
				auto it = seqs.find(key.second);
				for (const Msg &m2 : d)
					if (it == seqs.end() || m2.h.round == it->second.round) {
						Msg again(m2);
						again.h.from = -1;
						send(np, std::move(again));
					}
			}
	}
	return true;
}

// this node is its seat's primary from now on. handover: its primary gave it the seat between two
// steps: its last step is applied; else (took over) the step waiting is dropped and computed again
// from what the others send it again
void Core::become_primary(bool handover)
{
	for (auto &[s, sq] : seqs) {
		if (handover && sq.has_pending) {
			sq.has_pending = false;
			apply(sq, s, std::move(sq.pending));
		}
		sq.has_pending = false;
	}
	if (!handover)
		catching = 2;
	logf("primary of %s", view.describe(seat).c_str());
	if (seat == 0 && now - started > lay.beat_ns())
		new_owner();
}

// not this seat's primary any more: the step being computed is left; the state stays (a copy now)
void Core::stop_primary()
{
	if (busy)
		io.abort(busy->seq);
	wait.reset();
	catching = 0;
}

// this node became the owner after the start: the clients it knows of are told (MSG_HERE), and its
// sequences wait for what each says it has (MSG_RESUME)
void Core::new_owner()
{
	for (auto &[s, sq] : seqs)
		if (!sq.client_ip.empty() || sq.client_port) {
			awaiting.insert(s);
			sq.progress_at = now;
			Msg here = msg(MSG_HERE);
			here.h.seq = s;
			if (io.to_client(sq.client_ip, sq.client_port, std::move(here)))
				client_ok_at = now;
		}
}

// L1: this copy takes its seat over from its primary, which a probe and a witness found gone
void Core::take_over()
{
	const Entry &b = view.seat[seat];
	if (b.primary() == id || b.loading)
		return;
	Entry ne = b;
	ne.members = { id };
	for (int n : b.members)
		if (n != id && n != b.primary())
			ne.members.push_back(n);
	write(seat, ne, "takes over");
}

// the primary drops a copy found gone
void Core::drop_copy(int n)
{
	Entry ne = view.seat[seat];
	ne.members.erase(std::remove(ne.members.begin(), ne.members.end(), n), ne.members.end());
	write(seat, ne, "drops a copy");
}

// the candidates for a lost seat q, in order: the nodes storing it that may leave what they do (idle
// ones first, then copies of seats with another member), by a hash of (seat, node) within each; the
// same order on every node whose view is the same
std::vector<int> Core::candidates(int q) const
{
	std::vector<std::pair<uint64_t, int>> c;
	for (int n = 0; n < lay.N; n++) {
		if (!view.stores[n].count(q) || view.seat[q].has(n))
			continue;
		const int p = view.where[n];
		const bool idle = p < 0;
		if (!idle && (view.seat[p].primary() == n || view.seat[p].members.size() < 2))
			continue;
		uint64_t h = ((uint64_t)q * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)n * 0xc2b2ae3d27d4eb4fULL);
		h ^= h >> 29;
		c.push_back({ (idle ? 0 : 1ULL << 63) | (h >> 1), n });
	}
	std::sort(c.begin(), c.end());
	std::vector<int> out;
	for (const auto &[k, n] : c)
		out.push_back(n);
	// then idle nodes that do not store it: they copy the share from a node that does first
	std::vector<std::pair<uint64_t, int>> f;
	for (int n = 0; n < lay.N; n++)
		if (!view.stores[n].count(q) && view.where[n] < 0) {
			uint64_t h = ((uint64_t)q * 0x2545f4914f6cdd1dULL) ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL);
			f.push_back({ h ^ (h >> 33), n });
		}
	std::sort(f.begin(), f.end());
	for (size_t i = 0; i < f.size() && i < 16; i++)
		out.push_back(f[i].second);
	return out;
}

// seat q's members all fail to answer (of its generation gen): if this node is a candidate, it
// claims it after its turn (the k-th waits CLAIM_BEATS + k CLAIM_STEP_BEATS)
void Core::lost(int q, uint32_t gen)
{
	if (q < 0 || q >= view.S || view.seat[q].gen != gen || (claim_at.count(q) && claim_gen[q] == gen) ||
	    loading >= 0 || q == seat)
		return;
	const std::vector<int> c = candidates(q);
	auto me = std::find(c.begin(), c.end(), id);
	if (me == c.end())
		return;
	const uint64_t k = me - c.begin();
	claim_at[q] = now + (CLAIM_BEATS + k * CLAIM_STEP_BEATS) * lay.beat_ns();
	claim_gen[q] = gen;
	claim_tries[q] = 0;
}

// claims whose turn came: every member of the seat checked (probed, then through witnesses), and the
// earlier candidates probed. A member there: not lost; one not settled (no witness answers this
// node): tried again later; an earlier candidate answering: its turn (waited for once more, at most
// twice); else claimed
void Core::claims_due()
{
	const uint64_t fresh = 4 * PROBE_BEATS * lay.beat_ns();
	for (auto it = claim_at.begin(); it != claim_at.end();) {
		const int q = it->first;
		if (view.seat[q].gen != claim_gen[q] || loading >= 0) {	// claimed by another, or changed
			claim_gen.erase(q);
			claim_tries.erase(q);
			it = claim_at.erase(it);
			continue;
		}
		if (now < it->second || claim_checks.count(q)) {
			++it;
			continue;
		}
		ClaimCheck c;
		for (int n : view.seat[q].members) {
			auto v = verdicts.find(n);
			if (!checks.count(n) && (v == verdicts.end() || now - v->second.at > fresh))
				check(n);
		}
		const std::vector<int> cand = candidates(q);
		const size_t me = std::find(cand.begin(), cand.end(), id) - cand.begin();
		for (size_t i = me > 8 ? me - 8 : 0; i < me && i < cand.size(); i++)
			c.asked[ping(cand[i], q)] = cand[i];
		if (!view.stores[id].count(q)) {	// a source for the share
			auto &sp = source_pings[q];
			sp.clear();
			for (int n : view.storers(q))
				if (n != id && !view.seat[q].has(n))
					sp[ping(n, -1)] = n;
		}
		c.deadline = now + 3 * PROBE_BEATS * lay.beat_ns();
		claim_checks[q] = c;
		++it;
	}
	for (auto it = claim_checks.begin(); it != claim_checks.end();) {
		const int q = it->first;
		bool pending = now < it->second.deadline, member = false, unsettled = false, earlier = false;
		for (int n : view.seat[q].members) {
			auto v = verdicts.find(n);
			if (checks.count(n))
				pending = true;
			else if (v == verdicts.end() || v->second.v < 0)
				unsettled = true;
			else if (v->second.v == 0)
				member = true;
		}
		if (pending && !member) {
			++it;
			continue;
		}
		for (const auto &[k, n] : it->second.asked) {
			auto p = pings.find(k);
			earlier = earlier || (p != pings.end() && p->second.acked);
		}
		it = claim_checks.erase(it);
		if (!claim_at.count(q))
			continue;
		if (member || view.seat[q].gen != claim_gen[q]) {
			claim_at.erase(q);
			claim_gen.erase(q);
			claim_tries.erase(q);
			continue;
		}
		if (unsettled || (earlier && claim_tries[q] < 2)) {
			claim_tries[q]++;
			claim_at[q] = now + CLAIM_STEP_BEATS * lay.beat_ns();
			continue;
		}
		claim_at.erase(q);
		claim_gen.erase(q);
		claim_tries.erase(q);
		claim_from.erase(q);
		if (!view.stores[id].count(q)) {	// copied from a node storing it that answered
			for (const auto &[k, n] : source_pings[q]) {
				auto p = pings.find(k);
				if (p != pings.end() && p->second.acked) {
					claim_from[q] = n;
					break;
				}
			}
			source_pings.erase(q);
			if (!claim_from.count(q)) {
				logf("seat %d: no node storing it answers: it cannot be claimed from here", q);
				continue;
			}
		}
		claim(q);
	}
}

// claim seat q: written loading, its share read from storage, then written loaded (Core::loaded);
// the seat this node was a copy of lets it go
void Core::claim(int q)
{
	const int old = seat;
	if (loading >= 0 || (old >= 0 && is_primary()))
		return;
	Entry ne = view.seat[q];
	ne.members = { id };
	ne.loading = true;
	write(q, ne, "claims");
	if (view.seat[q].primary() != id)
		return;
	if (old >= 0) {
		Msg lv = msg(MSG_LEAVE);
		send_seat(old, std::move(lv));
	}
	for (auto &[s, sq] : seqs)
		sq.has_state = false;
	seqs.clear();
	parts.clear();
	summed.clear();
	kept.clear();
	later.clear();
	wait.reset();
	busy.reset();
	seat = q;
	lk = lay.links[q];
	loading = q;
	join_seat = -1;
	auto f = claim_from.find(q);
	if (f != claim_from.end()) {
		logf("copies seat %d's share from node %d", q, f->second);
		io.fetch(q, f->second);
		claim_from.erase(f);
	} else
		io.load(q);
}

void Core::loaded(uint64_t t, int q, bool ok)
{
	now = t;
	if (join_loading && q == join_seat) {	// joining: loaded, the snapshots next
		join_loading = false;
		if (!ok) {
			join_seat = -1;
			return;
		}
		share = q;
		view.stores[id].insert(q);	// (copied: stored here from now on; told when it is written in)
		send(join_from, [&] {
			Msg j = msg(MSG_JOIN);
			const int32_t w[2] = { q, 2 };
			j.data.assign((const char *)w, (const char *)w + sizeof(w));
			return j;
		}());
		drain();
		return;
	}
	if (loading != q)
		return;
	loading = -1;
	if (!ok) {			// the copy failed (its source went): the seat left empty, lost again
		logf("could not copy seat %d's share", q);
		share = -1;
		if (view.seat[q].primary() == id) {
			Entry ne = view.seat[q];
			ne.members.clear();
			ne.loading = false;
			write(q, ne, "gives up");
		}
		seat = -1;
		drain();
		return;
	}
	share = q;
	if (!view.stores[id].count(q)) {	// copied: stored here from now on
		view.stores[id].insert(q);
		Msg st = msg(MSG_STORED);
		const int32_t w = q;
		st.data.assign((const char *)&w, (const char *)&w + sizeof(w));
		for (int n : interest(q))
			send(n, Msg(st));
	}
	const Entry &e = view.seat[q];
	if (e.primary() != id || !e.loading) {	// another claim won meanwhile: idle (or its copy, if listed)
		logf("loaded seat %d, but %s", q, view.describe(q).c_str());
		if (!e.has(id))
			seat = -1;
		return;
	}
	Entry ne = e;
	ne.loading = false;
	write(q, ne, "loaded");
	if (q != 0)			// the sequences' state on q is lost: every one computed again
		send_seat(0, msg(MSG_RESTART));
	// q == 0: no record of any sequence here; the client comes with what it has
	drain();
}

// a member that claimed another seat: this seat's primary drops it
void Core::leave(const Msg &m)
{
	const int n = m.h.src;
	if (!is_primary() || !view.seat[seat].has(n) || n == id)
		return;
	drop_copy(n);
}

// a node that sent this node a message for a seat it does not hold: told the seat's entry (once
// for each generation)
void Core::correct(int node, int q)
{
	if (node < 0 || node >= lay.N || q < 0 || q >= view.S)
		return;
	if (!corrected.insert({ node, ((uint64_t)q << 32) | view.seat[q].gen }).second)
		return;
	Msg v = msg(MSG_VIEW);
	v.data = pack_entry(q, view.seat[q]);
	send(node, std::move(v));
}
