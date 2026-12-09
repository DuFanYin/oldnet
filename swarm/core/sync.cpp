// Split layers' syncs (docs/compute.md): the compute side reaches a sync and gives this node's
// partial sum (Data::part_out); it goes to the group's other primaries, by multicast if they all hang
// off this node's access switch, else over TCP; theirs are kept as they come; a part not in after
// RESEND_NS is asked for again; once every rank's is in, the parts go to the compute side in rank
// order (it adds them, the same way on every node). The parts this node sent are kept for those asks.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

constexpr size_t SENT_KEPT = 4096;	// parts kept for MSG_RESEND (many syncs of the last steps)

void Data::part_out(uint32_t seq, uint64_t round, int32_t pos, uint32_t snc, std::vector<char> &&part)
{
	const int seat = c.seat();
	if (!busy || busy->seq != seq || busy->round != round || seat < 0) {
		c.io.abort(seq);		// not the step being computed: it is not wanted any more
		return;
	}
	const Links &lk = c.lay.links[seat];
	Msg pm = make_msg(MSG_PARTIAL, seq, busy->step, pos, busy->T);
	pm.h.round = round;
	pm.h.from = seat;
	pm.h.gen = c.m.view.seat[seat].gen;
	const int32_t head[2] = { lk.rank, (int32_t)snc };
	pm.data.resize(sizeof(head) + part.size());
	memcpy(pm.data.data(), head, sizeof(head));
	memcpy(pm.data.data() + sizeof(head), part.data(), part.size());
	pm.h.src = c.id;
	pm.h.inc = (uint16_t)c.inc;
	pm.h.bytes = (uint32_t)pm.data.size();
	bool local = c.lay.multicast;	// every peer's primary on this node's access switch
	std::vector<int> to;
	const int g0 = seat - lk.rank;
	for (int p = g0; p < g0 + lk.P; p++) {
		if (p == seat)
			continue;
		const Entry &pe = c.m.view.seat[p];
		const int pp = pe.loading ? -1 : pe.primary();	// a node reading its share takes no part yet
		local = local && pp >= 0 && c.lay.leaf[pp] == c.lay.leaf[c.id];
		to.push_back(pp);
	}
	// kept for asks: a decode step's whole; a prompt piece's (too big) only where it went (flags 1):
	// asked by one of those, it is on its way; asked by another (a primary since), it is not kept
	if (busy->T == 1)
		sync.sent.push_back(pm);
	else {
		Msg stub;
		stub.h = pm.h;
		stub.h.flags = 1;
		stub.data.assign(pm.data.begin(), pm.data.begin() + sizeof(head));
		for (int n : to)
			if (n >= 0)
				stub.data.insert(stub.data.end(), (const char *)&n, (const char *)&n + sizeof(n));
		sync.sent.push_back(std::move(stub));
	}
	while (sync.sent.size() > SENT_KEPT)
		sync.sent.pop_front();
	// a prompt piece's part over TCP: it is not kept, so it must not be lost
	if (busy->T == 1 && local && sizeof(MsgHeader) + pm.data.size() <= MAX_DATAGRAM_BYTES) {
		pm.h.to = seat;		// every seat of the group takes it; `to` is only checked against the group
		c.io.multicast(std::move(pm));
	} else
		for (size_t i = 0, p = g0; i < to.size(); i++, p++) {
			p += p == (size_t)seat;
			if (to[i] >= 0)
				c.send_seat((int)p, Msg(pm));
		}
	// a step this seat was given before (its input came again): the others sent their parts
	// already, to the primary before this one: asked for at once
	const bool again = busy->again;
	sync.wait = Sync::Wait{ seq, round, pos, snc, std::move(part), c.now + (again ? 0 : RESEND_NS), c.now };
	try_sum();
	if (sync.wait && again)
		ask_again();
}

void Data::keep_part(Msg &&m)
{
	const MsgHeader &h = m.h;
	const int seat = c.seat();
	int32_t from, snc;
	if (seat < 0 || m.data.size() < 2 * sizeof(int32_t))
		return;
	const Links &lk = c.lay.links[seat];
	memcpy(&from, m.data.data(), sizeof(from));
	memcpy(&snc, m.data.data() + sizeof(from), sizeof(snc));
	if (from < 0 || from >= lk.P || from == lk.rank || h.from / lk.P != seat / lk.P)
		return;
	auto it = seqs.find(h.seq);
	if (it != seqs.end() && h.round < it->second.round)
		return;
	auto dn = sync.summed.find(h.seq);	// sent again (a resend, a new primary's step)
	if (dn != sync.summed.end() && std::make_tuple(h.round, h.pos, (uint32_t)snc) <= dn->second)
		return;
	auto &v = sync.parts[{ h.seq, h.pos, (uint32_t)snc }];
	v.resize(lk.P);
	if (v[from].data.empty() || v[from].h.round < h.round)	// a newer round's replaces an older one's
		v[from] = std::move(m);
}

// the sync waited on: every rank's part in? then to the compute side, in rank order
void Data::try_sum()
{
	auto &w = sync.wait;
	if (!w)
		return;
	const Links &lk = c.lay.links[c.seat()];
	const auto key = std::make_tuple(w->seq, w->pos, w->sync);
	auto it = sync.parts.find(key);
	for (int r = 0; r < lk.P; r++)
		if (r != lk.rank &&
		    (it == sync.parts.end() || it->second[r].data.empty() || it->second[r].h.round != w->round))
			return;
	std::vector<std::vector<char>> in(lk.P);
	for (int r = 0; r < lk.P; r++)
		in[r] = r == lk.rank ? std::move(w->mine)
				     : std::vector<char>(it->second[r].data.begin() + 2 * sizeof(int32_t), it->second[r].data.end());
	if (it != sync.parts.end())
		sync.parts.erase(it);
	sync.summed[w->seq] = { w->round, w->pos, w->sync };
	const Sync::Wait x = std::move(*w);
	w.reset();
	c.io.sum_in(x.seq, x.round, x.pos, x.sync, std::move(in));
}

// the parts not in, asked for again over TCP from their ranks' primaries
void Data::ask_again()
{
	auto &w = sync.wait;
	const int seat = c.seat();
	const Links &lk = c.lay.links[seat];
	auto it = sync.parts.find(std::make_tuple(w->seq, w->pos, w->sync));
	const int g0 = seat - lk.rank;
	for (int r = 0; r < lk.P; r++) {
		if (r == lk.rank ||
		    (it != sync.parts.end() && !it->second[r].data.empty() && it->second[r].h.round == w->round))
			continue;
		Msg rq = make_msg(MSG_RESEND, w->seq, busy ? busy->step : 0, w->pos, 0);
		rq.h.round = w->round;
		rq.h.from = seat;
		const int32_t ask[2] = { c.id, (int32_t)w->sync };
		rq.data.assign((const char *)ask, (const char *)ask + sizeof(ask));
		c.send_seat(g0 + r, std::move(rq));
	}
	w->ask_at = c.now + RESEND_NS;
}

// a part asked for again: sent over TCP if it went out (else it is on its way, or not computed yet);
// a prompt piece's, not kept: the answer says so (flags 1)
void Data::resend(const Msg &rq)
{
	int32_t asker, snc;
	if (rq.data.size() != 2 * sizeof(int32_t))
		return;
	memcpy(&asker, rq.data.data(), sizeof(asker));
	memcpy(&snc, rq.data.data() + sizeof(asker), sizeof(snc));
	if (asker < 0 || asker >= c.lay.N)
		return;
	for (auto it = sync.sent.rbegin(); it != sync.sent.rend(); ++it) {
		const Msg &p = *it;
		int32_t ps;
		memcpy(&ps, p.data.data() + sizeof(int32_t), sizeof(ps));
		if (p.h.seq != rq.h.seq || p.h.pos != rq.h.pos || p.h.round != rq.h.round || ps != snc)
			continue;
		Msg again(p);
		if (again.h.flags == 1) {	// a stub: on its way to the asker, or not kept (flags 1 stays)
			const int32_t *to = (const int32_t *)(again.data.data() + 2 * sizeof(int32_t));
			const size_t n = again.data.size() / sizeof(int32_t) - 2;
			if (std::find(to, to + n, asker) != to + n)
				return;
			again.data.resize(2 * sizeof(int32_t));
		}
		again.h.type = MSG_RESENT;
		again.h.to = rq.h.from;
		c.send(asker, std::move(again));
		return;
	}
}
