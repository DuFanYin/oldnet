// The pull (data.h; the design notes, section 101): the one rule that keeps a sequence going.
// Whoever waits for something asks the node it waits on, and keeps asking at a fixed rate; the node
// asked answers from what it has. A primary tells the seats it waits on what it has of each sequence
// (MSG_NEED, a list of Have): the seat before it (the owner's seat, for the rest of group 0), and for
// the owner the seats with rows of the head. The primary asked sends again the messages it kept for
// that seat that reach beyond what the asker has (to whom they went before does not count: a message
// delivered to a node that was not the seat's primary yet was not taken); if the oldest it kept is
// already beyond the asker, it says so with that message's header alone (GAP), and the asker has the
// sequence computed again; a sequence the asker lists that ended, or is in a newer round, is told
// too. A follower out of step asks its own primary the same way and gets the state whole.
// When a node asks: when it becomes a primary; when it is given a step beyond its state (the ones
// between may be kept); when the connection to a node it waits on was reset; and every WAIT_BEATS
// it has waited, together with a look at the seat it waits on (Membership::look), so that a seat
// nobody is doing is found by those who need it.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

// ---------------------------------------------------------------- pure

std::vector<char> pack_have(const std::vector<Have> &h)
{
	std::vector<char> d(h.size() * sizeof(Have));
	if (!h.empty())
		memcpy(d.data(), h.data(), d.size());
	return d;
}

std::vector<Have> unpack_have(const char *d, size_t len)
{
	std::vector<Have> h(len / sizeof(Have));
	if (!h.empty())
		memcpy(h.data(), d, h.size() * sizeof(Have));
	return h;
}

bool beyond(const MsgHeader &kept, const Have *h)
{
	if (!h)
		return true;
	if (kept.round != h->round)
		return kept.round > h->round;
	if (h->pos == Have::LOST || h->pos == Have::ENDED)
		return false;
	return kept.step >= h->step && (int64_t)kept.pos + std::max(kept.T, 1) > h->pos;
}

int compare_have(const std::vector<Have> &a, const std::vector<Have> &b)
{
	// how far a side is in a sequence: its round, then its position (a state lost: at the start)
	auto at = [](const Have &h) { return std::make_pair(h.round, h.pos == Have::LOST ? 0 : h.pos); };
	std::map<uint32_t, const Have *> ma, mb;
	for (const Have &h : a)
		ma[h.seq] = &h;
	for (const Have &h : b)
		mb[h.seq] = &h;
	bool a_ahead = false, b_ahead = false;
	for (const auto &[s, ha] : ma) {
		auto ib = mb.find(s);
		if (ib == mb.end())
			a_ahead = a_ahead || at(*ha).second > 0;	// b has not begun it
		else {
			a_ahead = a_ahead || at(*ha) > at(*ib->second);
			b_ahead = b_ahead || at(*ib->second) > at(*ha);
		}
	}
	for (const auto &[s, hb] : mb)
		if (!ma.count(s))
			b_ahead = b_ahead || at(*hb).second > 0;
	return a_ahead == b_ahead ? 0 : a_ahead ? 1 : -1;
}

// ---------------------------------------------------------------- what this node has

// this node's sequences and how far each is; with_ended: and, of those `asked` lists, the ones this
// node saw end
std::vector<Have> Data::mine(bool with_ended, const std::vector<Have> *asked) const
{
	std::vector<Have> out;
	for (const auto &[s, sq] : seqs)
		out.push_back(Have{ s, 0, sq.round, sq.unsynced ? Have::LOST : sq.n_past, 0 });
	if (with_ended && asked)
		for (const Have &h : *asked) {
			auto e = ended.find(h.seq);
			if (e != ended.end() && !seqs.count(h.seq))
				out.push_back(Have{ h.seq, 0, e->second.round, Have::ENDED, 0 });
		}
	return out;
}

std::vector<char> Data::have(const std::vector<char> &asked) const
{
	const std::vector<Have> a = unpack_have(asked.data(), asked.size());
	return pack_have(mine(true, &a));
}

int Data::compare(const std::vector<char> &theirs) const
{
	const std::vector<Have> t = unpack_have(theirs.data(), theirs.size());
	return compare_have(mine(true, &t), t);
}

// ---------------------------------------------------------------- kept

void Data::keep(int q, const Msg &m, int to)
{
	if (!c.lay.survival())
		return;
	std::deque<Kept> &dq = kept[{ q, m.h.seq }];
	if (!dq.empty() && dq.back().m.h.round < m.h.round)
		dq.clear();		// a new round begins at its start: nothing of the one before is of use
	dq.push_back(Kept{ m, to });
	dq.back().m.h.to = q;
	while (dq.size() > KEEP_STEPS)
		dq.pop_front();
}

// to seat q's primary, and kept: sent again to a primary of q that asks for it
void Data::send_kept(int q, const Msg &m)
{
	keep(q, m, c.m.view.seat[q].primary());
	c.send_seat(q, Msg(m));
}

// the connection to a node was reset: what it sent this node may be lost: asked for now, if this
// node waits on it
void Data::peer_closed(int node)
{
	const Role &r = c.m.role;
	bool waits_on = false;
	if (r.kind == Role::primary)
		for (int src : c.lay.sources(r.q))
			waits_on = waits_on || c.m.view.seat[src].primary() == node;
	else if (r.kind == Role::copy)
		waits_on = c.m.view.seat[r.q].primary() == node;
	if (waits_on)
		need();
}

// ---------------------------------------------------------------- asking

// what this node lacks, asked for: a primary, of the seats it waits on; a follower, of its primary
void Data::need()
{
	const Role &r = c.m.role;
	Msg n = c.msg(MSG_NEED);
	if (r.kind == Role::primary) {
		std::vector<Have> h;
		if (r.q == 0) {		// the owner: the tokens of the step each sequence waits at
			for (const auto &[s, sq] : seqs)
				if (!sq.prompt.empty() && !own.awaiting.count(s))
					h.push_back(Have{ s, sq.generated, sq.round, 0, 0 });
		} else
			h = mine(false);
		n.data = pack_have(h);
		for (int src : c.lay.sources(r.q))
			c.send_seat(src, Msg(n));
	} else if (r.kind == Role::copy || r.kind == Role::joining) {
		const int p = r.kind == Role::joining ? c.m.joining_from() : c.m.view.seat[r.q].primary();
		if (p < 0 || p == c.id)
			return;
		n.h.flags = NEED_STATE;
		n.h.to = n.h.from = r.q;
		n.data = pack_have(mine(false));
		c.send(p, std::move(n));
	}
}

// every tick: a primary whose step waits on a sync's parts has the seats of the ranks not in looked
// at; a node with a sequence that has waited WAIT_BEATS asks again (a primary has the seats it
// waits on looked at too, and one whose sequence is out of step asks again for it to be computed
// again; the owner without its client waits for that, not for a seat). A primary out of step whose
// steps went to another node waits for that node's word before it asks the owner (Membership::rival).
void Data::waits()
{
	const Role &r = c.m.role;
	const uint64_t lim = c.beats(WAIT_BEATS);
	if (r.kind == Role::primary && r.q != 0)
		for (auto &[s, sq] : seqs) {
			if (!sq.unsynced || sq.went < 0)
				continue;
			const int has = c.m.rival(sq.went);
			if (has >= 0)
				continue;	// being asked; or it has the seat's state, and takes the seat back
			c.logf("seat %d: sequence %u: node %d, which its steps went to, has not its state: the owner is "
			       "asked", r.q, s, sq.went);
			sq.went = -1;
			sq.heard = c.now;
			c.send_seat(0, seq_msg(MSG_RESTART, s, 0, 0, 0));
		}
	if (r.kind == Role::primary) {
		const Links &lk = c.lay.links[r.q];
		if (sync.wait && c.now - sync.wait->since > lim) {
			const int g0 = r.q - lk.rank;
			auto it = sync.parts.find(std::make_tuple(sync.wait->seq, sync.wait->pos, sync.wait->sync));
			for (int k = 0; k < lk.P; k++)
				if (k != lk.rank && (it == sync.parts.end() || it->second[k].data.empty()))
					c.m.look(g0 + k);
			sync.wait->since = c.now;
		}
		if (busy)
			return;
		bool ask = false;
		for (auto &[s, sq] : seqs) {
			if (c.now - sq.heard < lim)
				continue;
			if (r.q == 0 && (sq.prompt.empty() || own.awaiting.count(s) || client_gone()))
				continue;
			sq.heard = c.now;
			ask = true;
			if (sq.unsynced && r.q != 0 && sq.went < 0)
				c.send_seat(0, seq_msg(MSG_RESTART, s, 0, 0, 0));
		}
		if (!ask)
			return;
		for (int src : c.lay.sources(r.q))
			c.m.look(src);
		need();
	} else if (r.kind == Role::copy || r.kind == Role::joining) {
		bool ask = false;
		for (auto &[s, sq] : seqs)
			if ((sq.unsynced || sq.has_state) && c.now - sq.heard >= lim) {
				sq.heard = c.now;
				ask = true;
			}
		if (ask)
			need();
	}
}

// ---------------------------------------------------------------- asked

static bool is_input(uint16_t t)
{
	return t == MSG_FORWARD || t == MSG_PREFILL || t == MSG_STEP;
}

// a primary of seat `from` says what it has: the messages kept for that seat beyond it are sent
// again
void Data::needed(const Msg &m)
{
	if (m.h.flags & NEED_STATE) {
		state_needed(m);
		return;
	}
	const int a = m.h.from, node = m.h.src;
	if (a < 0 || a >= c.lay.S || node < 0 || node >= c.lay.N || node == c.id)
		return;
	std::map<uint32_t, Have> has;
	for (const Have &h : unpack_have(m.data.data(), m.data.size()))
		has[h.seq] = h;
	std::set<uint32_t> told;
	for (auto &[key, dq] : kept) {
		if (key.first != a || dq.empty())
			continue;
		auto hi = has.find(key.second);
		const Have *h = hi == has.end() ? nullptr : &hi->second;
		// the oldest step kept is beyond where the asker is: what is between is gone
		const MsgHeader &first = dq.front().m.h;
		const int32_t at = h && h->round == first.round ? h->pos : 0;
		if (is_input(first.type) && c.lay.links[a].layers && beyond(first, h) && first.pos > at) {
			Msg gap;
			gap.h = first;
			gap.h.from = -1;
			gap.h.flags = GAP;
			int32_t went = -1;	// the node the last of them went to: it may have the state
			for (auto k = dq.rbegin(); k != dq.rend() && went < 0; ++k)
				if (k->to != node)
					went = k->to;
			gap.data.assign((const char *)&went, (const char *)&went + sizeof(went));
			c.send(node, std::move(gap));
			told.insert(key.second);
			continue;
		}
		for (Kept &k : dq)
			if (beyond(k.m.h, h)) {
				Msg again(k.m);
				again.h.from = -1;
				if (is_input(again.h.type))
					again.h.flags |= AGAIN;
				k.to = node;
				c.send(node, std::move(again));
				told.insert(key.second);
			}
	}
	// a sequence it lists that ended here, or is in a newer round here
	for (const auto &[s, h] : has) {
		if (told.count(s))
			continue;
		auto e = ended.find(s);
		auto it = seqs.find(s);
		Msg x;
		if (e != ended.end() && e->second.round >= h.round) {
			x = make_msg(MSG_END, s, 0, e->second.pos, 0);
			x.h.round = e->second.round;
		} else if (it != seqs.end() && it->second.round > h.round)
			x = seq_msg(MSG_RESET, s, 0, 0, 0);
		else
			continue;
		x.h.to = a;
		c.send(node, std::move(x));
	}
}

// a follower of this node's seat says what it has: a sequence that ended is told; one it is out of
// step with is sent whole (Data::snapshot_ready)
void Data::state_needed(const Msg &m)
{
	const int node = m.h.src, seat = c.seat();
	const std::vector<int> fl = c.m.followers();
	if (!c.is_primary() || m.h.from != seat || std::find(fl.begin(), fl.end(), node) == fl.end())
		return;
	for (const Have &h : unpack_have(m.data.data(), m.data.size())) {
		auto e = ended.find(h.seq);
		if (e != ended.end() && e->second.round >= h.round) {
			Msg x = make_msg(MSG_END, h.seq, 0, e->second.pos, 0);
			x.h.round = e->second.round;
			x.h.to = seat;
			c.send(node, std::move(x));
			continue;
		}
		auto it = seqs.find(h.seq);
		if (h.pos != Have::LOST || it == seqs.end() || !it->second.has_state || it->second.unsynced)
			continue;
		if (snaps[node].insert(h.seq).second)
			c.io.snapshot(h.seq);
	}
	auto w = snaps.find(node);
	if (w != snaps.end() && w->second.empty())
		snaps.erase(w);
}
