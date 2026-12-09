// The control plane's events and this node's role (membership.h): entries written and taken in, and
// what taking one in does to the role (the only place it changes, set_role, which tells Data); this
// node's storage record; the share it asked for read.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

void Membership::start()
{
	view.init(c.lay);
	prober.rng = 0x5eed0000ULL + (uint64_t)c.id * 0x9e3779b97f4a7c15ULL;
	const int q = c.lay.start[c.id];
	if (q >= 0)
		role = Role{ view.seat[q].primary() == c.id ? Role::primary : Role::copy, q };
	c.logf("starts in %s", q >= 0 ? view.describe(q).c_str() : "no seat (idle)");
}

bool Membership::storing(int q) const
{
	return view.stores[c.id].count(q) > 0;
}

bool Membership::leads() const
{
	return role.kind == Role::primary && view.seat[role.q].primary() == c.id;
}

// The owner's question before it starts a round: is every seat there? Every token passes every seat,
// so the owner waits on all of them, and asks them itself: the view is what it was told, and after a
// mass loss a seat nobody was waiting on is in it as it was. A seat is there when a look at its entry
// (look.cpp), finished within `within`, found its members saying what the entry says, the primary not
// reading its share. The others are looked at (again, at that rate): one found lost is claimed, one
// with members out is written by its member doing it, like any seat looked at.
bool Membership::seats_there(uint64_t within)
{
	bool all = true;
	for (int q = 0; q < view.S; q++) {
		if (q == role.q)
			continue;
		const Entry &e = view.seat[q];
		auto it = looks.find(q);
		const bool fresh = it != looks.end() && e.is(it->second.gen, it->second.by) && it->second.at &&
				   c.now - it->second.at < within;
		if (!fresh)
			look(q);
		all = all && fresh && it->second.found.what == Found::same && !e.loading && !e.members.empty();
	}
	return all;
}

// the role changes here only; Data is told
void Membership::set_role(Role r)
{
	if (r == role)
		return;
	const Role old = role;
	role = r;
	c.logf("%s %d -> %s %d", old.name(), old.q, r.name(), r.q);
	c.d.on_role(old, r);
}

// every message: its sender is there; a seat's newer entry it shows (a heartbeat's, a header's) is
// pulled
void Membership::heard(const Msg &m)
{
	const int n = m.h.src;
	if (n < 0 || n >= c.lay.N || n == c.id)
		return;
	prober.heard_from(n);
	if (m.h.type == MSG_BEAT && m.data.size() >= 3 * sizeof(int32_t)) {
		int32_t w[3];
		memcpy(w, m.data.data(), sizeof(w));
		if (w[0] >= 0 && w[0] < view.S) {
			Entry e;
			e.gen = (uint32_t)w[1];
			e.by = w[2];
			if (e.newer_than(view.seat[w[0]]))
				stale(w[0], n);
		}
	} else if (m.h.from >= 0 && m.h.from < view.S && m.h.gen > view.seat[m.h.from].gen)
		stale(m.h.from, n);
}

void Membership::handle(Msg &&m)
{
	switch (m.h.type) {
	case MSG_BEAT:
		return;
	case MSG_PING: {		// is it there? what it is, and about the seat asked
		Msg a = c.msg(MSG_PING_ACK);
		a.h.seq = m.h.seq;
		Answer an;
		an.role = role;
		const bool node = m.h.src >= 0 && m.h.src < c.lay.N;
		if (m.h.to >= 0 && m.h.to < view.S) {
			an.q = m.h.to;
			an.e = view.seat[m.h.to];
			an.claiming = claiming(m.h.to);
			if (node && role.on(an.q))	// for a node doing the same seat (Membership::settle)
				an.state = c.d.have(m.data);
		}
		a.data = pack_answer(an);
		if (node)
			c.send(m.h.src, std::move(a));
		else if (m.data.size() >= sizeof(int32_t)) {	// the client's: its address in the data
			int32_t port;
			memcpy(&port, m.data.data(), sizeof(port));
			a.h.bytes = (uint32_t)a.data.size();
			c.io.to_client(std::string(m.data.begin() + sizeof(port), m.data.end()), port, std::move(a));
		}
		return;
	}
	case MSG_PING_ACK: {
		Answer an;
		if (!unpack_answer(m.data.data(), m.data.size(), an))
			return;
		// asking about a seat settles the two nodes' views of it: the greater entry is taken here,
		// or sent there
		if (an.q >= 0 && an.q < view.S && !apply_view(an.q, an.e) && view.seat[an.q].newer_than(an.e))
			correct(m.h.src, an.q);
		prober.on_ack(m, an);
		return;
	}
	case MSG_PING_REQ:
		prober.on_req(m);
		return;
	case MSG_PING_REQ_ACK:
		prober.on_req_ack(m);
		return;
	case MSG_VIEW: {
		int q;
		Entry e;
		if (unpack_entry(m.data.data(), m.data.size(), q, e))
			apply_view(q, e);
		return;
	}
	case MSG_LOOK:
		hinted(m);
		return;
	case MSG_JOIN:
		join_msg(m);
		return;
	case MSG_STORED:
		stored_msg(m);
		return;
	default:
		return;
	}
}

void Membership::tick()
{
	if (c.now - last_beat >= c.lay.beat_ns()) {
		last_beat = c.now;
		beat();
	}
	pulls();
	prober.due();
	watch_seat();
	watch_stored();
	looks_due();
	claims_due();
	anti_entropy();
	records_due();
	rebalance();
	joins_due();
}

// ---------------------------------------------------------------- entries

// a change of seat q by this node: generation + 1, taken here, announced (to the nodes it concerns,
// its members before, and `also`)
void Membership::write(int q, Entry ne, const char *what, std::vector<int> also)
{
	const Entry before = view.seat[q];
	ne.gen = before.gen + 1;
	ne.by = c.id;
	c.logf("%s: %s -> gen %u", what, view.describe(q).c_str(), ne.gen);
	also.insert(also.end(), before.members.begin(), before.members.end());
	if (apply_view(q, ne))
		announce(q, ne, also);
}

// e for seat q, taken if greater (View::adopt), and what follows from it here: this node's role (a
// copy: its seat's primary, or not a member any more; a seat it joins written with it). A primary
// whose seat's entry names another node goes on as it was and looks at the entry at once: which of
// the two keeps the seat is settled by what the other says itself (Membership::settle), not by the
// order of the entries alone.
bool Membership::apply_view(int q, const Entry &e)
{
	if (q < 0 || q >= view.S)
		return false;
	if (!view.adopt(q, e))
		return false;
	c.logf("%s", view.describe(q).c_str());
	if (role.kind == Role::primary && role.q == q) {
		if (e.primary() != c.id)
			look(q);
	} else if (role.held() == q) {
		if (!e.has(c.id))
			set_role(Role{ Role::idle, -1 });	// its share kept: it may join again
		else if (e.primary() == c.id && !e.loading)
			set_role(Role{ Role::primary, q });
	} else if (role.kind == Role::joining && role.q == q && e.has(c.id)) {
		join.reset();
		set_role(Role{ Role::copy, q });
	}
	if (role.held() == q && role.kind == Role::primary)
		for (int n : e.members)
			recruit.joining.erase(n);
	return true;
}

// every beat, to the other members of this node's seat: its seat and entry (gen, by): it is there (a
// member not heard of is looked at, Membership::watch_seat), and a member behind pulls the newer entry
void Membership::beat()
{
	const int seat = role.held();
	if (seat < 0)
		return;
	const Entry &e = view.seat[seat];
	for (int n : e.members) {
		if (n == c.id)
			continue;
		Msg b = c.msg(MSG_BEAT);
		const int32_t w[3] = { seat, (int32_t)e.gen, e.by };
		b.data.assign((const char *)w, (const char *)w + sizeof(w));
		b.h.bytes = b.data.size();
		c.io.datagram(n, std::move(b));
	}
}

// ---------------------------------------------------------------- storage

// a share is to be copied here: if storage is full, the share most nodes store goes (never the one
// of the seat this node is doing)
void Membership::make_room()
{
	std::set<int> seats = view.stores[c.id];
	if ((int)seats.size() < c.lay.store_cap)
		return;
	int drop = -1;
	size_t most = 0;
	for (int q : seats) {
		const size_t k = view.storers(q).size();
		if (!role.on(q) && (drop < 0 || k > most)) {
			drop = q;
			most = k;
		}
	}
	if (drop < 0)
		return;
	c.logf("drops seat %d's share from its storage (%zu nodes store it)", drop, most);
	c.io.unstore(drop);
	seats.erase(drop);
	set_stored(seats);
}

void Membership::set_stored(const std::set<int> &seats)
{
	view.adopt_stored(c.id, view.stores_ver[c.id] + 1, seats);
	Msg st = c.msg(MSG_STORED);
	st.data = pack_stored(view.stores_ver[c.id], seats);
	for (int n = 0; n < c.lay.N; n++)
		if (n != c.id)
			c.send(n, Msg(st));
}

void Membership::now_stored(int q)
{
	if (q < 0 || q >= view.S || storing(q))
		return;
	std::set<int> seats = view.stores[c.id];
	seats.insert(q);
	set_stored(seats);
}

// ---------------------------------------------------------------- the share read

// the share asked for is read (Core::load): for a claim, the seat written loaded and taken; for a
// join, the snapshots asked for next
void Membership::loaded(bool ok)
{
	if (role.kind != Role::loading)
		return;
	const int q = role.q;
	if (join && join->q == q) {		// joining
		if (!ok) {
			join.reset();
			set_role(Role{ Role::idle, -1 });
			return;
		}
		set_role(Role{ Role::joining, q });
		Msg j = c.msg(MSG_JOIN);
		const int32_t w[2] = { q, 2 };
		j.data.assign((const char *)w, (const char *)w + sizeof(w));
		c.send(join->from, std::move(j));
		return;
	}
	const Entry &e = view.seat[q];		// claiming
	if (!ok || e.primary() != c.id || !e.loading) {
		c.logf("%s seat %d's share, %s", ok ? "read" : "could not copy", q, view.describe(q).c_str());
		const bool gave_up = e.primary() == c.id && e.loading;
		if (gave_up) {		// the copy failed: this node writes itself out, the seat left empty
			Entry ne = e;
			ne.members.clear();
			ne.loading = false;
			write(q, ne, "gives up");
		}
		set_role(e.has(c.id) && ok ? Role{ Role::copy, q } : Role{ Role::idle, -1 });
		if (gave_up)
			look(q);	// lost again: its candidates told now
		return;
	}
	Entry ne = e;
	ne.loading = false;
	write(q, ne, "loaded");
	set_role(Role{ Role::primary, q });	// Data: every sequence computed again
}
