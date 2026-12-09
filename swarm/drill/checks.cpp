// The drill's checks after a run (world.h): the seats converged, the entries saying what the nodes
// do, the storage records what the storage holds; and, of a run that did not finish, where each
// sequence waits.
#include <algorithm>

#include "swarm/drill/world.h"

std::vector<std::string> World::converged(bool redundancy) const
{
	std::vector<std::string> bad;
	// the nodes that count: on, running, and on the client's side (a node cut off cannot know)
	auto up = [&](int n) { return nodes[n].power == Power::up && path(n, lay.N); };
	int n_up = 0;
	for (int n = 0; n < lay.N; n++)
		n_up += up(n);
	const int want = std::min(lay.target, n_up / lay.S);	// the copies the nodes left allow
	for (int q = 0; q < lay.S; q++) {
		int p = -1;
		for (int n = 0; n < lay.N; n++) {
			const Core &c = *nodes[n].core;
			if (up(n) && c.seat() == q && c.is_primary() && !c.m.view.seat[q].loading) {
				if (p >= 0)
					bad.push_back("seat " + std::to_string(q) + ": two primaries, " + std::to_string(p) + " and " +
						      std::to_string(n));
				p = n;
			}
		}
		if (p < 0) {
			bad.push_back("seat " + std::to_string(q) + ": no primary up");
			continue;
		}
		const Entry &e = nodes[p].core->m.view.seat[q];
		int alive = 0;
		for (int m : e.members)
			alive += up(m);
		if (alive < want && redundancy)
			bad.push_back("seat " + std::to_string(q) + ": " + std::to_string(alive) + " of " +
				      std::to_string(want) + " members up: " + nodes[p].core->m.view.describe(q));
		for (int m : e.members)
			if (m != p && up(m) && !(nodes[m].core->m.view.seat[q] == e))
				bad.push_back("seat " + std::to_string(q) + ": member " + std::to_string(m) + " has " +
					      nodes[m].core->m.view.describe(q) + ", the primary " + nodes[p].core->m.view.describe(q));
		// the entry says what the nodes do: every member up does the seat, every node doing it is a member
		for (int m : e.members)
			if (m != p && up(m) && nodes[m].core->m.role.held() != q)
				bad.push_back("seat " + std::to_string(q) + ": member " + std::to_string(m) + " is " +
					      nodes[m].core->m.role.name() + " " + std::to_string(nodes[m].core->m.role.q) + ": " +
					      nodes[p].core->m.view.describe(q));
		for (int n = 0; n < lay.N; n++)
			if (up(n) && nodes[n].core->m.role.held() == q && !e.has(n))
				bad.push_back("seat " + std::to_string(q) + ": node " + std::to_string(n) + " is " +
					      nodes[n].core->m.role.name() + " of it, not a member: " + nodes[p].core->m.view.describe(q));
		std::vector<int> senders;	// the seats that send to q: its group, the seat before
		const int g0 = q - q % lay.P;
		for (int s = g0; s < g0 + lay.P; s++)
			if (s != q)
				senders.push_back(s);
		if (q - lay.P >= 0)
			senders.push_back(q - lay.P);
		for (int s : senders)
			for (int n = 0; n < lay.N; n++) {
				const Core &c = *nodes[n].core;
				if (up(n) && c.seat() == s && c.is_primary() && c.m.view.seat[q].primary() != p)
					bad.push_back("seat " + std::to_string(q) + ": node " + std::to_string(n) + " (seat " +
						      std::to_string(s) + ") sends to " + std::to_string(c.m.view.seat[q].primary()) +
						      ", its primary is " + std::to_string(p));
			}
	}
	// every node's storage record is what its storage holds, and every node up has it
	int wrong_records = 0, old_records = 0;
	std::string first;
	for (int n = 0; n < lay.N; n++) {
		if (!up(n))
			continue;
		const View &own = nodes[n].core->m.view;
		if (own.stores[n] != stored[n]) {
			if (!wrong_records++)
				first = "node " + std::to_string(n) + "'s storage record is not what it stores";
		}
		for (int m = 0; m < lay.N; m++)
			if (m != n && up(m) && nodes[m].core->m.view.stores[n] != own.stores[n] && !old_records++ && first.empty())
				first = "node " + std::to_string(m) + " has an old storage record of node " + std::to_string(n);
	}
	if (wrong_records || old_records)
		bad.push_back("storage records: " + std::to_string(wrong_records) + " wrong, " + std::to_string(old_records) +
			      " old (" + first + ")");
	return bad;
}

// A run that did not finish: where each sequence waits. The owner's word of it, then the seats that
// are not where the furthest one is, each with what its primary has of the sequence and what it is
// doing (the first `most` of them: the ones behind the first are usually waiting on it).
std::vector<std::string> World::waiting(size_t most) const
{
	std::vector<std::string> out;
	auto up = [&](int n) { return nodes[n].power == Power::up; };
	std::vector<int> prim(lay.S, -1);
	for (int q = 0; q < lay.S; q++)
		for (int n = 0; n < lay.N; n++)
			if (up(n) && nodes[n].core->is_primary() && nodes[n].core->seat() == q && path(n, lay.N))
				prim[q] = n;
	auto num = [](long long x) { return std::to_string(x); };
	if (prim[0] < 0) {
		out.push_back("no owner up: " + nodes[0].core->m.view.describe(0));
		return out;
	}
	const Data &od = nodes[prim[0]].core->d;
	for (const auto &[seq, os] : od.seqs) {
		if (os.prompt.empty())
			continue;
		out.push_back("sequence " + num(seq) + ": the owner (node " + num(prim[0]) + ") round " + num((long long)os.round) +
			      ", " + num(os.generated) + " of " + num(os.n_gen) + " tokens, at " + num(os.n_past) +
			      (od.own.awaiting.count(seq) ? ", waits for its client's RESUME" : "") +
			      (od.own.restart.count(seq) ? ", to be computed again" : "") + (os.unsynced ? ", out of step" : "") +
			      (od.client_gone() ? ", no client" : "") +
			      (od.busy ? ", computing sequence " + num(od.busy->seq) : ""));
		// how far each seat is: (round, position); the furthest
		std::pair<uint64_t, int32_t> far{ 0, 0 };
		std::vector<std::pair<uint64_t, int32_t>> at(lay.S, { 0, -1 });
		for (int q = 0; q < lay.S; q++) {
			if (prim[q] < 0 || !lay.links[q].layers)
				continue;
			const Data &d = nodes[prim[q]].core->d;
			auto it = d.seqs.find(seq);
			if (it != d.seqs.end())
				at[q] = { it->second.round, it->second.unsynced ? -1 : it->second.n_past };
			far = std::max(far, at[q]);
		}
		size_t shown = 0, behind = 0;
		for (int q = 0; q < lay.S; q++) {
			if (!lay.links[q].layers)
				continue;
			const bool works = prim[q] >= 0 && nodes[prim[q]].core->d.busy && nodes[prim[q]].core->d.busy->seq == seq;
			if (prim[q] >= 0 && at[q] == far && !works)
				continue;
			behind++;
			if (shown >= most)
				continue;
			shown++;
			if (prim[q] < 0) {
				out.push_back("  seat " + num(q) + ": no primary up: " + nodes[prim[0]].core->m.view.describe(q));
				continue;
			}
			const Core &c = *nodes[prim[q]].core;
			const Data &d = c.d;
			auto it = d.seqs.find(seq);
			std::string l = "  seat " + num(q) + " (node " + num(prim[q]) + "): ";
			if (it == d.seqs.end())
				l += d.ended.count(seq) ? "ended" : "nothing of it";
			else
				l += "round " + num((long long)it->second.round) + " at " + num(it->second.n_past) +
				     (it->second.unsynced ? ", out of step" : "") + (it->second.has_state ? "" : ", no state") +
				     (it->second.todo.empty() ? "" : ", pieces to compute");
			if (d.busy)
				l += "; computing sequence " + num(d.busy->seq) + " at " + num(d.busy->pos);
			if (d.sync.wait) {
				l += "; waits for a sync's parts, of seats";
				const Links &lk = lay.links[q];
				auto pt = d.sync.parts.find(std::make_tuple(d.sync.wait->seq, d.sync.wait->pos, d.sync.wait->sync));
				for (int k = 0; k < lk.P; k++)
					if (k != lk.rank && (pt == d.sync.parts.end() || pt->second[k].data.empty()))
						l += " " + num(q - lk.rank + k);
			}
			if (!d.later.empty())
				l += "; " + num((long long)d.later.size()) + " messages held";
			if (c.m.view.seat[q].primary() != prim[q])
				l += "; " + c.m.view.describe(q);
			for (int src : lay.sources(q)) {
				const int sp = prim[src];
				if (sp < 0) {
					l += "; seat " + num(src) + " before it has no primary";
					continue;
				}
				auto k = nodes[sp].core->d.kept.find({ q, seq });
				const int thinks = nodes[sp].core->m.view.seat[q].primary();
				l += "; seat " + num(src) + " keeps " +
				     num(k == nodes[sp].core->d.kept.end() ? 0 : (long long)k->second.size()) + " for it";
				if (k != nodes[sp].core->d.kept.end() && !k->second.empty())
					l += " (round " + num((long long)k->second.front().m.h.round) + " at " +
					     num(k->second.front().m.h.pos) + " to round " + num((long long)k->second.back().m.h.round) +
					     " at " + num(k->second.back().m.h.pos) + ")";
				if (thinks != prim[q])
					l += ", sends to node " + num(thinks);
			}
			out.push_back(l);
		}
		if (behind > shown)
			out.push_back("  ... and " + num((long long)(behind - shown)) + " more seats behind");
	}
	return out;
}
