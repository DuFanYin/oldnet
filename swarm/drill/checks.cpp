// The drill's checks after a run (world.h): the seats converged, the entries saying what the nodes
// do, the storage records what the storage holds.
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
