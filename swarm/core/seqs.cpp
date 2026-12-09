// A seat's sequences and steps (the design notes): every message of a sequence admitted first
// (its round), a step's input given to the compute side when it is at the sequence's position, the
// outputs sent on (kept for a new primary), and the copies following their primary step by step.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

Msg Core::seq_msg(MsgType t, uint32_t seq, uint32_t step, int32_t pos, int32_t T)
{
	Msg m = make_msg(t, seq, step, pos, T);
	auto it = seqs.find(seq);
	m.h.round = it != seqs.end() ? it->second.round : 0;
	return m;
}

// The round: every message of a sequence is admitted first. An older round than the sequence's:
// dropped; a newer one: the older rounds forgotten, the sequence in that round now; one of a sequence
// that ended in that round or later: dropped. The same round: each kind checks the position itself.
bool Core::admit(const Msg &m)
{
	auto it = seqs.find(m.h.seq);
	if (it == seqs.end()) {
		auto e = ended.find(m.h.seq);
		if (e != ended.end() && m.h.round <= e->second)
			return false;
		seqs[m.h.seq].round = m.h.round;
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
void Core::forget_seq(uint32_t seq, uint64_t upto)
{
	auto it = seqs.find(seq);
	if (it == seqs.end())
		return;
	Seq &s = it->second;
	if (busy && busy->seq == seq && busy->round < upto)
		io.abort(seq);			// Core::done comes with left
	if (s.has_state) {
		io.forget(seq);
		s.has_state = false;
	}
	s.n_past = 0;
	s.has_pending = false;
	s.unsynced = false;
	s.todo.clear();
	summed.erase(seq);
	auto old = [&](const Msg &x) { return x.h.seq == seq && x.h.round < upto; };
	for (auto i = parts.begin(); i != parts.end();) {
		bool any = false;
		if (std::get<0>(i->first) == seq)
			for (Msg &x : i->second) {
				if (!x.data.empty() && old(x))
					x = Msg();
				any = any || !x.data.empty();
			}
		i = std::get<0>(i->first) == seq && !any ? parts.erase(i) : std::next(i);
	}
	for (auto i = kept.begin(); i != kept.end();) {
		if (i->first.second == seq)
			i->second.erase(std::remove_if(i->second.begin(), i->second.end(), old), i->second.end());
		i = i->second.empty() ? kept.erase(i) : std::next(i);
	}
	later.erase(std::remove_if(later.begin(), later.end(), old), later.end());
}

// the end of a sequence at position end_pos (where every seat's state ends: the prompt and the tokens
// given, the last one not fed): the members log their state (the compute side; they must agree, bit
// for bit). The end is passed on (and kept: a new primary of the next seat gets it).
void Core::end_seq(uint32_t seq, bool forward, int32_t end_pos)
{
	auto it = seqs.find(seq);
	if (it == seqs.end())
		return;
	const uint64_t rd = it->second.round;
	auto e = ended.find(seq);
	if (e != ended.end() && e->second >= rd)
		return;
	ended[seq] = rd;
	if (seat >= 0 && view.seat[seat].has(id) && it->second.has_state) {
		io.finish(seq, rd, end_pos);	// logs where its state ends and the state's hash, then drops it
		it->second.has_state = false;
	}
	const Msg end = seq_msg(MSG_END, seq, 0, end_pos, 0);
	forget_seq(seq, UINT64_MAX);
	if (forward)
		edges(end);		// after forgetting: the end stays kept
	seqs.erase(seq);
}

// on along the edges an end takes: the owner to group 0's other seats, each seat to the next
// group's same rank (a pipeline: the next seat), and to its copies
void Core::edges(const Msg &m)
{
	if (seat < 0)
		return;
	if (seat == 0)
		for (int f : lk.followers)
			send_kept(f, m);
	if (lk.next >= 0)
		send_kept(lk.next, m);
	for (int h : lk.heads)
		send_kept(h, m);
	for (int c : view.seat[seat].members)
		if (c != id)
			send(c, Msg(m));
	for (const auto &[n, since] : joining)
		send(n, Msg(m));
}

// the end of a sequence: a copy applies its last step first; a primary passes it on
void Core::end_msg(const Msg &m)
{
	if (!admit(m))
		return;
	auto it = seqs.find(m.h.seq);
	if (!is_primary() && it != seqs.end() && it->second.has_pending) {
		it->second.has_pending = false;
		apply(it->second, m.h.seq, std::move(it->second.pending));
	}
	end_seq(m.h.seq, is_primary(), m.h.pos);
}

// the owner computes a sequence again in a newer round: the older rounds forgotten (a step of it
// being computed is left), and passed on along the edges of an end
void Core::reset(const Msg &m)
{
	const MsgHeader &h = m.h;
	auto it = seqs.find(h.seq);
	auto e = ended.find(h.seq);
	const bool news = it != seqs.end() ? h.round > it->second.round : (e == ended.end() || h.round > e->second);
	if (!news)
		return;
	admit(m);			// the older rounds forgotten
	if (is_primary())
		edges(m);
}

// a step's input for this node's seat (a pass, a prompt's piece, the owner's next token): computed
// if it is at the sequence's position; an older one was done; a gap (a piece lost with a primary,
// more than was kept) means the sequence starts again
void Core::compute_input(const Msg &m)
{
	if (!admit(m))
		return;
	Seq &s = seqs[m.h.seq];
	s.heard = now;
	const bool final = m.h.type != MSG_PREFILL;
	const int32_t *tokens = (const int32_t *)m.data.data();
	const size_t tb = (size_t)m.h.T * sizeof(int32_t);
	if (!lk.layers) {		// a pipeline's seat with rows of the head only: no state, no position
		start_step(m.h.seq, m.h.step, tokens, m.h.T, m.data.data() + tb, m.data.size() - tb, final);
		return;
	}
	if (m.h.pos < s.n_past)
		return;
	if (m.h.pos > s.n_past || s.unsynced) {
		logf("seat %d: sequence %u at %d, a step at %d: computed again from its start", seat, m.h.seq, s.n_past,
		     m.h.pos);
		if (seat == 0)
			restart.insert(m.h.seq);
		else
			send_seat(0, seq_msg(MSG_RESTART, m.h.seq, 0, 0, 0));
		return;
	}
	if (m.h.type == MSG_STEP) {
		start_step(m.h.seq, m.h.step, tokens, 1, nullptr, 0, true);
		return;
	}
	start_step(m.h.seq, m.h.step, tokens, m.h.T, m.data.data() + tb, m.data.size() - tb, final);
}

// a step to the compute side; the core waits for it (Core::done) before the next data message
void Core::start_step(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, const char *hidden, size_t hb,
		      bool final)
{
	if (!is_primary() || loading >= 0)
		return;
	if (busy) {
		logf("BUG: a step of sequence %u while one of %u is computed", seq, busy->seq);
		return;
	}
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
	j.head_only = !lk.layers;
	j.pack = lay.survival() && (view.seat[seat].members.size() > 1 || !joining.empty());
	if (lk.layers)
		s.has_state = true;
	Job meta = j;			// what the core keeps of it: all but the hidden state
	meta.hidden.clear();
	busy = std::move(meta);
	io.compute(std::move(j));
}

// group 0's primaries: the prompt's next piece, if the one before is done in this round
void Core::next_piece(uint32_t seq)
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
	start_step(seq, 0, todo.data() + b0, n, nullptr, 0, b0 + n == T);
}

void Core::done(uint64_t t, Done &&d)
{
	now = t;
	if (!busy)
		return;
	const Job j = std::move(*busy);
	busy.reset();
	wait.reset();
	auto it = seqs.find(j.seq);
	if (d.left || it == seqs.end() || it->second.round != j.round) {
		// its round is over (a reset came, or it is to be computed again): the step half done,
		// the state is of no use
		if (it != seqs.end())
			forget_seq(j.seq, std::max(it->second.round, j.round + 1));
	} else {
		Seq &s = it->second;
		if (lk.layers)
			s.n_past = j.pos + j.T;
		progress++;
		s.heard = s.progress_at = now;
		if (catching > 0)
			catching--;
		if (is_primary()) {	// stepped down meanwhile: the state is there, the outputs are the new primary's
			outputs(j, d);
			to_copies(j, d);
			if (j.step == 0 && !s.todo.empty())
				next_piece(j.seq);
		}
	}
	between_steps();
	drain();
}

void Core::outputs(const Job &j, const Done &d)
{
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

// the step just computed, for the seat's copies; the owner's first step of a round also gives them
// the record
void Core::to_copies(const Job &j, const Done &d)
{
	if (!j.pack || seat < 0)
		return;
	std::vector<int> to;
	for (int c : view.seat[seat].members)
		if (c != id)
			to.push_back(c);
	for (const auto &[n, since] : joining)
		to.push_back(n);
	if (to.empty())
		return;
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
		for (int c : to)
			send(c, Msg(rec));
	}
	Msg sm = seq_msg(MSG_STATE, j.seq, j.step, j.pos, j.T);
	sm.h.to = seat;
	sm.data = d.packed;
	for (int c : to)
		send(c, Msg(sm));
}

// a copy: its primary's step. One step waits: the next applies it, a step at the same position
// replaces it (computed again by a new primary, the same bits), an older one is dropped, a gap leaves
// the sequence out of step.
void Core::follow(Msg &&m)
{
	if (!admit(m))
		return;
	Seq &s = seqs[m.h.seq];
	s.heard = now;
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

// a copy applies its primary's step (the compute side replays it)
void Core::apply(Seq &s, uint32_t seq, Msg &&m)
{
	const int32_t pos = m.h.pos, T = m.h.T;
	if (seat == 0 && !s.prompt.empty()) {	// the record's tokens given: the steps' inputs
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
	progress++;
	io.replay(seq, pos, T, std::move(m.data));
}
