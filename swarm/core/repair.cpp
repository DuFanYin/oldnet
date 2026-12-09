// Repairs (the design notes, section 2.8): a seat short of hot copies gets one. Its primary
// asks an idle node storing the seat (MSG_JOIN phase 1); the node agrees at once (phase 0: a node
// that does not is skipped soon), reads the share unless it is in memory already, and says so
// (phase 2); the primary sends it every sequence's snapshot, then phase 3; the node, following its
// primary's steps since, answers phase 4, and the primary writes the seat's entry with it. The steps
// computed meanwhile go to the joining node as to the copies.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

static Msg join_msg_of(Core &c, int q, int phase)
{
	Msg j = c.msg(MSG_JOIN);
	const int32_t w[2] = { q, phase };
	j.data.assign((const char *)w, (const char *)w + sizeof(w));
	return j;
}

// the primary, every REPAIR_BEATS: a copy short, an idle node storing the seat asked to join
void Core::rebalance()
{
	if (!is_primary() || loading >= 0 || view.seat[seat].loading || now - last_repair < REPAIR_BEATS * lay.beat_ns())
		return;
	last_repair = now;
	if (asked >= 0) {
		const uint64_t lim = (asked_agreed ? JOIN_BEATS : 2 * PROBE_BEATS) * lay.beat_ns();
		if (now - asked_at < lim)
			return;
		refused.insert(asked);			// silent, or too slow: the next one is asked
		joining.erase(asked);
		snap_wait.erase(asked);
		asked = -1;
	}
	if ((int)(view.seat[seat].members.size() + joining.size()) >= lay.target || asked >= 0)
		return;
	// idle nodes: those storing the seat first, then the others (they copy the share from here)
	std::vector<std::pair<uint64_t, int>> cand;
	for (int n = 0; n < lay.N; n++)
		if (n != id && view.where[n] < 0 && !refused.count(n) && !view.seat[seat].has(n) && !joining.count(n)) {
			uint64_t h = ((uint64_t)seat * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)n * 0xc2b2ae3d27d4eb4fULL);
			h = (h ^ (h >> 31)) >> 1;
			cand.push_back({ (view.stores[n].count(seat) ? 0 : 1ULL << 63) | h, n });
		}
	if (cand.empty()) {
		refused.clear();		// asked again later
		return;
	}
	std::sort(cand.begin(), cand.end());
	asked = cand[0].second;
	asked_at = now;
	asked_agreed = false;
	send(asked, join_msg_of(*this, seat, 1));
}

void Core::join_msg(Msg &&m)
{
	int32_t w[2];
	if (m.data.size() < sizeof(w))
		return;
	memcpy(w, m.data.data(), sizeof(w));
	const int q = w[0], phase = w[1], from = m.h.src;
	if (q < 0 || q >= lay.S || from < 0 || from >= lay.N)
		return;
	switch (phase) {
	case 1: {			// a primary asks this node to join its seat
		const bool free = seat < 0 && loading < 0 && (join_seat < 0 || now - join_since > JOIN_BEATS * lay.beat_ns());
		if (!free) {
			send(from, join_msg_of(*this, q, -1));
			return;
		}
		join_seat = q;
		join_from = from;
		join_since = now;
		send(from, join_msg_of(*this, q, 0));
		if (share == q) {
			send(from, join_msg_of(*this, q, 2));
			return;
		}
		for (auto &[s, sq] : seqs)
			sq.has_state = false;
		seqs.clear();
		join_loading = true;
		if (view.stores[id].count(q))
			io.load(q);
		else
			io.fetch(q, from);	// from the primary's storage
		return;
	}
	case 0:				// agreed: it reads the share
		if (from == asked) {
			asked_at = now;
			asked_agreed = true;
		}
		return;
	case -1:			// will not
		if (from == asked) {
			refused.insert(from);
			asked = -1;
		}
		return;
	case 2: {			// loaded: every sequence's snapshot, then phase 3
		if (!is_primary() || q != seat || from != asked)
			return;
		joining[from] = now;
		std::set<uint32_t> &w2 = snap_wait[from];
		for (auto &[s, sq] : seqs)
			if (sq.has_state && w2.insert(s).second)
				io.snapshot(s);
		if (w2.empty()) {
			snap_wait.erase(from);
			send(from, join_msg_of(*this, q, 3));
		}
		return;
	}
	case 3:				// every snapshot sent: in step from here on
		if (join_seat == q && from == join_from)
			send(from, join_msg_of(*this, q, 4));
		return;
	case 4: {			// the node is in step: written in
		if (!is_primary() || q != seat || !joining.count(from))
			return;
		joining.erase(from);
		if (asked == from)
			asked = -1;
		Entry ne = view.seat[seat];
		if (!ne.has(from))
			ne.members.push_back(from);
		write(seat, ne, "adds a copy");
		return;
	}
	}
}

// a snapshot made: to the nodes joining that wait for it (with the owner's record for seat 0)
void Core::snapshot_ready(uint64_t t, uint32_t seq, int32_t n_past, std::vector<char> &&blob)
{
	now = t;
	auto it = seqs.find(seq);
	for (auto w = snap_wait.begin(); w != snap_wait.end();) {
		const int n = w->first;
		if (!w->second.erase(seq)) {
			++w;
			continue;
		}
		Msg sn = seq_msg(MSG_SNAPSHOT, seq, 0, n_past, 0);
		sn.h.to = seat;
		std::vector<char> rec;		// seat 0: the record (n_gen, client, prompt, tokens given)
		if (seat == 0 && it != seqs.end()) {
			const Seq &s = it->second;
			const int32_t head[4] = { (int32_t)s.n_gen, s.client_port, (int32_t)s.client_ip.size(),
						  (int32_t)s.prompt.size() };
			rec.assign((const char *)head, (const char *)head + sizeof(head));
			rec.insert(rec.end(), s.client_ip.begin(), s.client_ip.end());
			rec.insert(rec.end(), (const char *)s.prompt.data(), (const char *)(s.prompt.data() + s.prompt.size()));
			const int32_t no = (int32_t)s.out.size();
			rec.insert(rec.end(), (const char *)&no, (const char *)&no + sizeof(no));
			rec.insert(rec.end(), (const char *)s.out.data(), (const char *)(s.out.data() + s.out.size()));
		}
		const int32_t rl = (int32_t)rec.size();
		sn.data.assign((const char *)&rl, (const char *)&rl + sizeof(rl));
		sn.data.insert(sn.data.end(), rec.begin(), rec.end());
		sn.data.insert(sn.data.end(), blob.begin(), blob.end());
		send(n, std::move(sn));
		if (w->second.empty()) {
			send(n, join_msg_of(*this, seat, 3));
			w = snap_wait.erase(w);
		} else
			++w;
	}
	drain();
}

// the node joining: one sequence's whole state
void Core::snapshot_msg(Msg &&m)
{
	if (join_seat < 0 || m.h.to != join_seat || m.h.src != join_from)
		return;
	if (m.data.size() < sizeof(int32_t))
		return;
	int32_t rl;
	memcpy(&rl, m.data.data(), sizeof(rl));
	Seq &s = seqs[m.h.seq];
	s.round = m.h.round;
	const char *p = m.data.data() + sizeof(rl);
	if (rl > 0) {
		int32_t head[4];
		memcpy(head, p, sizeof(head));
		s.n_gen = head[0];
		s.client_port = head[1];
		s.client_ip.assign(p + sizeof(head), p + sizeof(head) + head[2]);
		const int32_t *pr = (const int32_t *)(p + sizeof(head) + head[2]);
		s.prompt.assign(pr, pr + head[3]);
		int32_t no;
		memcpy(&no, pr + head[3], sizeof(no));
		const int32_t *o = pr + head[3] + 1;
		s.out.assign(o, o + no);
	}
	std::vector<char> blob(p + rl, (const char *)m.data.data() + m.data.size());
	io.restore(m.h.seq, m.h.pos, std::move(blob));
	s.has_state = true;
	s.n_past = m.h.pos;
	s.unsynced = false;
	s.has_pending = false;
}

// joins that take too long: given up (the node joining, the primary)
void Core::joins_due()
{
	const uint64_t lim = JOIN_BEATS * lay.beat_ns();
	if (join_seat >= 0 && now - join_since > lim) {
		logf("gives up joining seat %d", join_seat);
		join_seat = -1;
		join_loading = false;
	}
	for (auto it = joining.begin(); it != joining.end();) {
		if (now - it->second > lim) {
			snap_wait.erase(it->first);
			if (asked == it->first)
				asked = -1;
			it = joining.erase(it);
		} else
			++it;
	}
}

// node n stores seat q's share now
void Core::stored(int n, int q)
{
	if (n >= 0 && n < lay.N && q >= 0 && q < lay.S)
		view.stores[n].insert(q);
}
