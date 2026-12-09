// A seat's sequences and steps (data.h): every message of a sequence admitted first (its round), a
// step's input given to the compute side when it is at the sequence's position, the outputs sent on
// (and kept, for a primary that asks for them again: pull.cpp), the followers (copies, nodes joining)
// following their primary step by step.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

Msg Data::seq_msg(MsgType t, uint32_t seq, uint32_t step, int32_t pos, int32_t T)
{
	Msg m = make_msg(t, seq, step, pos, T);
	auto it = seqs.find(seq);
	m.h.round = it != seqs.end() ? it->second.round : 0;
	return m;
}

// The round: every message of a sequence is admitted first. An older round than the sequence's:
// dropped; a newer one: the older rounds forgotten, the sequence in that round now; one of a sequence
// that ended in that round or later: dropped. The same round: each kind checks the position itself.
bool Data::admit(const Msg &m)
{
	auto it = seqs.find(m.h.seq);
	if (it == seqs.end()) {
		auto e = ended.find(m.h.seq);
		if (e != ended.end() && m.h.round <= e->second.round)
			return false;
		Seq &fresh = seqs[m.h.seq];
		fresh.round = m.h.round;
		fresh.heard = c.now;
		return true;
	}
	Seq &s = it->second;
	if (m.h.round < s.round)
		return false;
	if (m.h.round > s.round) {		// its reset has not come yet: the old round is over
		forget_seq(m.h.seq, m.h.round);
		s.round = m.h.round;
	}
	return true;
}

// a sequence's rounds before `upto`: its state, a copy's pending step, the last sum done, and the
// parts, kept messages and messages waiting of those rounds; a step of it being computed is left.
// A newer round's stay; so do the owner's record and the round.
void Data::forget_seq(uint32_t seq, uint64_t upto)
{
	auto it = seqs.find(seq);
	if (it == seqs.end())
		return;
	Seq &s = it->second;
	if (busy && busy->seq == seq && busy->round < upto)
		c.io.abort(seq);		// Data::done comes with left
	if (s.has_state) {
		c.io.forget(seq);
		s.has_state = false;
	}
	s.n_past = 0;
	s.has_pending = false;
	s.unsynced = false;
	s.went = -1;
	s.todo.clear();
	sync.summed.erase(seq);
	auto old = [&](const Msg &x) { return x.h.seq == seq && x.h.round < upto; };
	for (auto i = sync.parts.begin(); i != sync.parts.end();) {
		bool any = false;
		if (std::get<0>(i->first) == seq)
			for (Msg &x : i->second) {
				if (!x.data.empty() && old(x))
					x = Msg();
				any = any || !x.data.empty();
			}
		i = std::get<0>(i->first) == seq && !any ? sync.parts.erase(i) : std::next(i);
	}
	for (auto i = kept.begin(); i != kept.end();) {
		if (i->first.second == seq)
			i->second.erase(std::remove_if(i->second.begin(), i->second.end(),
						       [&](const Kept &k) { return old(k.m); }),
					i->second.end());
		i = i->second.empty() ? kept.erase(i) : std::next(i);
	}
	later.erase(std::remove_if(later.begin(), later.end(), old), later.end());
}

// the end of a sequence at position end_pos (where every seat's state ends: the prompt and the tokens
// given, the last one not fed): the members log their state (the compute side; they must agree, bit
// for bit). The end is passed on, and remembered: a node that asks about the sequence later is told.
void Data::end_seq(uint32_t seq, bool forward, int32_t end_pos)
{
	auto it = seqs.find(seq);
	if (it == seqs.end())
		return;
	const uint64_t rd = it->second.round;
	auto e = ended.find(seq);
	if (e != ended.end() && e->second.round >= rd)
		return;
	ended[seq] = Ended{ rd, end_pos };
	if (c.seat() >= 0 && it->second.has_state) {
		c.io.finish(seq, rd, end_pos);	// logs where its state ends and the state's hash, then drops it
		it->second.has_state = false;
	}
	const Msg end = seq_msg(MSG_END, seq, 0, end_pos, 0);
	forget_seq(seq, UINT64_MAX);
	if (forward)
		edges(end);
	seqs.erase(seq);
}

// on along the edges an end takes: the owner to group 0's other seats, each seat to the next
// group's same rank (a pipeline: the next seat), and to its followers
void Data::edges(const Msg &m)
{
	const int seat = c.seat();
	if (seat < 0)
		return;
	const Links &lk = c.lay.links[seat];
	if (seat == 0)
		for (int f : lk.followers)
			c.send_seat(f, Msg(m));
	if (lk.next >= 0)
		c.send_seat(lk.next, Msg(m));
	for (int h : lk.heads)
		c.send_seat(h, Msg(m));
	for (int n : c.m.followers())
		c.send(n, Msg(m));
}

// the end of a sequence: a copy applies its last step first; a primary passes it on
void Data::end_msg(const Msg &m)
{
	if (!admit(m))
		return;
	auto it = seqs.find(m.h.seq);
	if (!c.is_primary() && it != seqs.end() && it->second.has_pending) {
		it->second.has_pending = false;
		apply(it->second, m.h.seq, std::move(it->second.pending));
	}
	end_seq(m.h.seq, c.is_primary(), m.h.pos);
}

// the owner computes a sequence again in a newer round: the older rounds forgotten (a step of it
// being computed is left), and passed on along the edges of an end
void Data::reset(const Msg &m)
{
	const MsgHeader &h = m.h;
	auto it = seqs.find(h.seq);
	auto e = ended.find(h.seq);
	const bool news = it != seqs.end() ? h.round > it->second.round : (e == ended.end() || h.round > e->second.round);
	if (!news)
		return;
	admit(m);			// the older rounds forgotten
	if (c.is_primary())
		edges(m);
}

// a step's input for this node's seat (a pass, a prompt's piece, the owner's next token): computed
// if it is at the sequence's position; an older one was done. One beyond it: the steps between may be
// kept by the seat it came from, which is asked (Data::need); if that seat says they are not (GAP:
// the header alone of the oldest step it kept; or what it sent again does not reach back to this
// node's state), more was lost than is kept, or this seat was claimed and its state is gone: the
// sequence is out of step, and computed again from its start.
void Data::compute_input(const Msg &m)
{
	if (!admit(m))
		return;
	Seq &s = seqs[m.h.seq];
	s.heard = c.now;
	const bool final = m.h.type != MSG_PREFILL, gap = m.h.flags & GAP, again = m.h.flags & AGAIN;
	const int32_t *tokens = (const int32_t *)m.data.data();
	const size_t tb = (size_t)m.h.T * sizeof(int32_t);
	if (!c.lay.links[c.seat()].layers) {	// a pipeline's seat with rows of the head only: no state
		if (!gap)
			start_step(m.h.seq, m.h.step, tokens, m.h.T, m.data.data() + tb, m.data.size() - tb, final, again);
		return;
	}
	if (m.h.pos < s.n_past || s.unsynced)
		return;			// done before; or waiting for the round to change
	if (m.h.pos > s.n_past) {
		if (!gap && !again) {
			need();
			return;
		}
		int32_t went = -1;
		if (gap && m.data.size() >= sizeof(went))
			memcpy(&went, m.data.data(), sizeof(went));
		c.logf("seat %d: sequence %u at %d, the oldest step kept for it at %d (they went to node %d): out of step",
		       c.seat(), m.h.seq, s.n_past, m.h.pos, went);
		lost_state(m.h.seq, went);
		return;
	}
	if (gap)
		return;
	if (m.h.type == MSG_STEP)
		start_step(m.h.seq, m.h.step, tokens, 1, nullptr, 0, true, again);
	else
		start_step(m.h.seq, m.h.step, tokens, m.h.T, m.data.data() + tb, m.data.size() - tb, final, again);
}

// a step to the compute side; the core waits for it (Data::done) before the next data message
void Data::start_step(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, const char *hidden, size_t hb,
		      bool final, bool again)
{
	if (!c.is_primary())
		return;
	if (busy) {
		c.logf("BUG: a step of sequence %u while one of %u is computed", seq, busy->seq);
		return;
	}
	const Links &lk = c.lay.links[c.seat()];
	Seq &s = seqs[seq];
	Job j;
	j.seq = seq;
	j.round = s.round;
	j.step = stepno;
	j.pos = lk.layers ? s.n_past : 0;
	j.T = T;
	j.tokens.assign(tokens, tokens + T);
	if (hidden)
		j.hidden.assign(hidden, hidden + hb);
	j.final = final;
	j.again = again;
	j.head_only = !lk.layers;
	j.pack = c.lay.survival() && !c.m.followers().empty();
	if (lk.layers)
		s.has_state = true;
	Job meta = j;			// what the core keeps of it: all but the hidden state
	meta.hidden.clear();
	busy = std::move(meta);
	c.io.compute(std::move(j));
}

// group 0's primaries: the prompt's next piece, if the one before is done in this round
void Data::next_piece(uint32_t seq)
{
	auto it = seqs.find(seq);
	if (it == seqs.end() || it->second.todo.empty() || busy)
		return;
	Seq &s = it->second;
	const int T = (int)s.todo.size(), b0 = s.n_past;
	if (b0 % UBATCH_TOKENS || b0 >= T) {	// out of step (a new primary with pieces of it already)
		s.todo.clear();
		return;
	}
	const int n = std::min(UBATCH_TOKENS, T - b0);
	const std::vector<int32_t> todo = s.todo;
	if (b0 + n == T)
		s.todo.clear();
	start_step(seq, 0, todo.data() + b0, n, nullptr, 0, b0 + n == T, false);
}

void Data::outputs(const Job &j, const Done &d)
{
	const Links &lk = c.lay.links[c.seat()];
	if (lk.head) {			// this seat's best token of its rows, to the owner
		if (!j.final || !d.has_token)
			return;
		Msg tk = seq_msg(MSG_TOKEN, j.seq, j.step, j.pos + j.T, 1);
		tk.data.resize(sizeof(int32_t) + sizeof(float));
		memcpy(tk.data.data(), &d.token, sizeof(int32_t));
		memcpy(tk.data.data() + sizeof(int32_t), &d.logit, sizeof(float));
		send_kept(0, tk);
		return;
	}
	const size_t tb = (size_t)j.T * sizeof(int32_t);
	if (lk.next >= 0) {
		Msg fw = seq_msg(j.final ? MSG_FORWARD : MSG_PREFILL, j.seq, j.step, j.pos, j.T);
		fw.data.resize(tb + d.hidden.size());
		memcpy(fw.data.data(), j.tokens.data(), tb);
		memcpy(fw.data.data() + tb, d.hidden.data(), d.hidden.size());
		send_kept(lk.next, fw);
		return;
	}
	if (!j.final)			// a prompt's piece before the last: nothing for the head
		return;
	const size_t col = d.hidden.size() / j.T;	// a pipeline's head seats need the last position only
	for (int h : lk.heads) {
		Msg fw = seq_msg(MSG_FORWARD, j.seq, j.step, j.pos + j.T - 1, 1);
		fw.data.resize(sizeof(int32_t) + col);
		memcpy(fw.data.data(), &j.tokens[j.T - 1], sizeof(int32_t));
		memcpy(fw.data.data() + sizeof(int32_t), d.hidden.data() + col * (j.T - 1), col);
		send_kept(h, fw);
	}
}

// the step just computed, for the followers (copies, nodes joining); the owner's first step of a
// round also gives them the record
void Data::to_followers(const Job &j, const Done &d)
{
	if (!j.pack)
		return;
	const std::vector<int> to = c.m.followers();
	if (to.empty())
		return;
	const int seat = c.seat();
	Seq &s = seqs[j.seq];
	if (seat == 0 && j.pos == 0) {		// the record: client, prompt, tokens to give
		Msg rec = seq_msg(MSG_STATE, j.seq, j.step, 0, 0);
		rec.h.flags = 2;
		rec.h.to = seat;
		const int32_t head[3] = { (int32_t)s.n_gen, s.client_port, (int32_t)s.client_ip.size() };
		rec.data.assign((const char *)head, (const char *)head + sizeof(head));
		rec.data.insert(rec.data.end(), s.client_ip.begin(), s.client_ip.end());
		const int32_t pl = (int32_t)s.prompt.size();
		rec.data.insert(rec.data.end(), (const char *)&pl, (const char *)&pl + sizeof(pl));
		rec.data.insert(rec.data.end(), (const char *)s.prompt.data(), (const char *)(s.prompt.data() + pl));
		for (int n : to)
			c.send(n, Msg(rec));
	}
	Msg sm = seq_msg(MSG_STATE, j.seq, j.step, j.pos, j.T);
	sm.h.to = seat;
	sm.data = d.packed;
	for (int n : to)
		c.send(n, Msg(sm));
}

// a follower: its primary's step. One step waits: the next applies it, a step at the same position
// replaces it (computed again by a new primary, the same bits), an older one is dropped, a gap leaves
// the sequence out of step.
void Data::follow(Msg &&m)
{
	if (!admit(m))
		return;
	Seq &s = seqs[m.h.seq];
	s.heard = c.now;
	if (m.h.flags == 2) {			// the owner's record
		const char *p = m.data.data();
		int32_t head[3], pl;
		memcpy(head, p, sizeof(head));
		s.n_gen = head[0];
		s.client_port = head[1];
		s.client_ip.assign(p + sizeof(head), p + sizeof(head) + head[2]);
		memcpy(&pl, p + sizeof(head) + head[2], sizeof(pl));
		const int32_t *pr = (const int32_t *)(p + sizeof(head) + head[2] + sizeof(pl));
		s.prompt.assign(pr, pr + pl);
		return;
	}
	if (s.unsynced)
		return;
	if (!s.has_pending) {
		if (m.h.pos == s.n_past) {
			s.pending = std::move(m);
			s.has_pending = true;
		} else if (m.h.pos > s.n_past)
			s.unsynced = true;
		return;
	}
	const MsgHeader ph = s.pending.h;
	if (m.h.pos == ph.pos)
		s.pending = std::move(m);
	else if (m.h.pos == ph.pos + ph.T) {
		const uint32_t seq = m.h.seq;
		Msg p = std::move(s.pending);
		s.pending = std::move(m);
		apply(s, seq, std::move(p));
	} else if (m.h.pos > ph.pos + ph.T) {
		s.has_pending = false;
		s.unsynced = true;
	}
}

// a follower applies its primary's step (the compute side replays it, or refuses it as out of step)
void Data::apply(Seq &s, uint32_t seq, Msg &&m)
{
	const int32_t pos = m.h.pos, T = m.h.T;
	if (c.m.role.q == 0 && !s.prompt.empty()) {	// the record's tokens given: the steps' inputs
		const int plen = (int)s.prompt.size();
		const int32_t *tok = (const int32_t *)m.data.data();
		for (int i = 0; i < T; i++) {
			const int p = pos + i - plen;
			if (p >= 0 && p == (int)s.out.size())
				s.out.push_back(tok[i]);
		}
	}
	s.has_state = true;
	s.n_past = pos + T;
	c.io.replay(seq, pos, T, std::move(m.data));
}
