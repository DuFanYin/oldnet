// Split layers' syncs (docs/compute.md): the compute side reaches a sync and gives this node's
// partial sum (Core::part_out); it goes to the group's other primaries, by multicast if they all
// hang off this node's access switch, else over TCP; theirs are kept as they come; a part not in
// after RESEND_NS is asked for again; once every rank's is in, the parts go to the compute side in
// rank order (it adds them, the same way on every node). The parts this node sent are kept for
// those asks.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

constexpr size_t SENT_KEPT = 4096;	// parts kept for MSG_RESEND (many syncs of the last steps)

void Core::part_out(uint64_t t, uint32_t seq, uint64_t round, int32_t pos, uint32_t sync, std::vector<char> &&part)
{
	now = t;
	if (!busy || busy->seq != seq || busy->round != round || seat < 0) {
		io.abort(seq);			// not the step being computed: it is not wanted any more
		return;
	}
	Msg pm = make_msg(MSG_PARTIAL, seq, busy->step, pos, busy->T);
	pm.h.round = round;
	pm.h.from = seat;
	pm.h.gen = view.seat[seat].gen;
	const int32_t head[2] = { lk.rank, (int32_t)sync };
	pm.data.resize(sizeof(head) + part.size());
	memcpy(pm.data.data(), head, sizeof(head));
	memcpy(pm.data.data() + sizeof(head), part.data(), part.size());
	pm.h.src = id;
	pm.h.inc = (uint16_t)inc;
	pm.h.bytes = (uint32_t)pm.data.size();
	bool local = lay.multicast;	// every peer's primary on this node's access switch
	std::vector<int> to;
	const int g0 = seat - lk.rank;
	for (int p = g0; p < g0 + lk.P; p++) {
		if (p == seat)
			continue;
		const int pp = view.seat[p].primary();
		local = local && pp >= 0 && lay.leaf[pp] == lay.leaf[id];
		if (pp >= 0)
			to.push_back(pp);
	}
	// kept for asks: a decode step's whole; a prompt piece's (too big) only where it went (flags 1):
	// asked by one of those, it is on its way; asked by another (a new primary), it is not kept
	if (busy->T == 1)
		sent.push_back(pm);
	else {
		Msg stub;
		stub.h = pm.h;
		stub.h.flags = 1;
		stub.data.assign(pm.data.begin(), pm.data.begin() + sizeof(head));
		for (int n : to)
			stub.data.insert(stub.data.end(), (const char *)&n, (const char *)&n + sizeof(n));
		sent.push_back(std::move(stub));
	}
	while (sent.size() > SENT_KEPT)
		sent.pop_front();
	// a prompt piece's part over TCP: it is not kept, so it must not be lost
	if (busy->T == 1 && local && sizeof(MsgHeader) + pm.data.size() <= MAX_DATAGRAM_BYTES) {
		pm.h.to = seat;		// every seat of the group takes it; `to` is only checked against the group
		io.multicast(std::move(pm));
	} else
		for (int p = g0; p < g0 + lk.P; p++)
			if (p != seat)
				send_seat(p, Msg(pm));
	// a new primary computing steps again asks at once: the others sent theirs already
	wait = Wait{ seq, round, pos, sync, std::move(part), now + (catching ? 0 : RESEND_NS), now };
	try_sum();
	if (wait && catching)
		ask_again();
	drain();
}

void Core::keep_part(Msg &&m)
{
	const MsgHeader &h = m.h;
	int32_t from, sync;
	if (m.data.size() < 2 * sizeof(int32_t))
		return;
	memcpy(&from, m.data.data(), sizeof(from));
	memcpy(&sync, m.data.data() + sizeof(from), sizeof(sync));
	if (seat < 0 || from < 0 || from >= lk.P || from == lk.rank || h.from / lk.P != seat / lk.P)
		return;
	auto it = seqs.find(h.seq);
	if (it != seqs.end() && h.round < it->second.round)
		return;
	auto dn = summed.find(h.seq);		// sent again (a resend, a new primary's step)
	if (dn != summed.end() && std::make_tuple(h.round, h.pos, (uint32_t)sync) <= dn->second)
		return;
	auto &v = parts[{ h.seq, h.pos, (uint32_t)sync }];
	v.resize(lk.P);
	if (v[from].data.empty() || v[from].h.round < h.round)	// a newer round's replaces an older one's
		v[from] = std::move(m);
}

// the sync waited on: every rank's part in? then to the compute side, in rank order
void Core::try_sum()
{
	if (!wait)
		return;
	const auto key = std::make_tuple(wait->seq, wait->pos, wait->sync);
	auto it = parts.find(key);
	for (int r = 0; r < lk.P; r++)
		if (r != lk.rank && (it == parts.end() || it->second[r].data.empty() || it->second[r].h.round != wait->round))
			return;
	std::vector<std::vector<char>> in(lk.P);
	for (int r = 0; r < lk.P; r++)
		in[r] = r == lk.rank ? std::move(wait->mine)
				     : std::vector<char>(it->second[r].data.begin() + 2 * sizeof(int32_t), it->second[r].data.end());
	if (it != parts.end())
		parts.erase(it);
	summed[wait->seq] = { wait->round, wait->pos, wait->sync };
	const Wait w = std::move(*wait);
	wait.reset();
	io.sum_in(w.seq, w.round, w.pos, w.sync, std::move(in));
}

// the parts not in, asked for again over TCP from their ranks' primaries
void Core::ask_again()
{
	const auto key = std::make_tuple(wait->seq, wait->pos, wait->sync);
	auto it = parts.find(key);
	const int g0 = seat - lk.rank;
	for (int r = 0; r < lk.P; r++) {
		if (r == lk.rank || (it != parts.end() && !it->second[r].data.empty() && it->second[r].h.round == wait->round))
			continue;
		Msg rq = make_msg(MSG_RESEND, wait->seq, busy ? busy->step : 0, wait->pos, 0);
		rq.h.round = wait->round;
		rq.h.from = seat;
		const int32_t ask[2] = { id, (int32_t)wait->sync };
		rq.data.assign((const char *)ask, (const char *)ask + sizeof(ask));
		send_seat(g0 + r, std::move(rq));
	}
	wait->ask_at = now + RESEND_NS;
}

// a part asked for again: sent over TCP if it went out (else it is on its way, or not computed yet);
// a prompt piece's, not kept: the answer says so (flags 1)
void Core::resend(const Msg &rq)
{
	int32_t asker, sync;
	if (rq.data.size() != 2 * sizeof(int32_t))
		return;
	memcpy(&asker, rq.data.data(), sizeof(asker));
	memcpy(&sync, rq.data.data() + sizeof(asker), sizeof(sync));
	if (asker < 0 || asker >= lay.N)
		return;
	for (auto it = sent.rbegin(); it != sent.rend(); ++it) {
		const Msg &p = *it;
		int32_t ps;
		memcpy(&ps, p.data.data() + sizeof(int32_t), sizeof(ps));
		if (p.h.seq != rq.h.seq || p.h.pos != rq.h.pos || p.h.round != rq.h.round || ps != sync)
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
		send(asker, std::move(again));
		return;
	}
}
