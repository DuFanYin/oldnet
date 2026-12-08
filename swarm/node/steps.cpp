// A seat's sequences and steps (docs/survival.md): every message of a sequence admitted first
// (its round: the epoch), a step's input computed when it is at the sequence's position, the outputs
// sent on (kept for a new primary), and the copies following their primary step by step.
#include <algorithm>
#include <cstring>

#include "model/util.h"
#include "swarm/node/node_impl.h"

Msg Node::seq_msg(MsgType t, uint32_t seq, uint32_t step, int32_t pos, int32_t T)
{
	Msg m = make_msg(t, seq, step, pos, T);
	auto it = seqs.find(seq);
	m.h.round = it != seqs.end() ? it->second.round : 0;
	return m;
}

Seq &Node::seq_of(uint32_t s)
{
	return seqs[s];
}

State &Node::state(uint32_t s)
{
	Seq &q = seqs[s];
	if (!q.st) {
		q.st = std::make_unique<State>();
		q.st->init(m, be, plan.ctx);
	}
	return *q.st;
}

// The epoch: every message of a sequence is admitted first. An older round than the sequence's:
// dropped; a newer one: the older rounds forgotten, the sequence in that round now; one of a sequence that
// ended in that round or later: dropped. The same round: each kind checks the position itself.
bool Node::admit(const Msg &msg)
{
	auto it = seqs.find(msg.h.seq);
	if (it == seqs.end()) {
		auto e = ended.find(msg.h.seq);
		if (e != ended.end() && msg.h.round <= e->second)
			return false;
		seqs[msg.h.seq].round = msg.h.round;
		return true;
	}
	Seq &s = it->second;
	if (msg.h.round < s.round)
		return false;
	if (msg.h.round > s.round) {		// its reset has not come yet: the old round is over
		forget_seq(msg.h.seq, msg.h.round);
		s.round = msg.h.round;
	}
	return true;
}

// a sequence's rounds before `upto`: its state, a copy's pending step, the last sum done, and the
// parts, kept messages and messages waiting of those rounds. A newer round's (they may come before
// the reset, or while a step waits) stay; so do the owner's record and the round.
void Node::forget_seq(uint32_t seq, uint32_t upto)
{
	auto it = seqs.find(seq);
	if (it == seqs.end())
		return;
	Seq &s = it->second;
	if (s.st) {
		if (r)
			r->forget(*s.st);
		s.st.reset();
	}
	s.has_pending = false;
	s.unsynced = false;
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
// given, the last one not fed): the members that got there log their state (they must agree, bit for
// bit); a new primary that dropped its last step when it took over, its inputs gone with the end,
// logs that it is behind. The end is passed on (and kept: a new primary of the next seat gets it).
void Node::end_seq(uint32_t seq, bool forward, int32_t end_pos)
{
	auto it = seqs.find(seq);
	if (it == seqs.end())
		return;
	const uint32_t rd = it->second.round;
	auto e = ended.find(seq);
	if (e != ended.end() && e->second >= rd)
		return;
	ended[seq] = rd;
	if (it->second.st && seat >= 0 && view.seat[seat].has(id)) {
		const State &st = *it->second.st;
		if (end_pos < 0 || st.n_past == end_pos)
			fprintf(stderr, "node %d: seat %d: sequence %u round %u ends at %d, state %016llx\n", id, seat, seq, rd,
				st.n_past, (unsigned long long)st.hash());
		else
			fprintf(stderr, "node %d: seat %d: sequence %u round %u ends behind, at %d of %d\n", id, seat, seq, rd,
				st.n_past, end_pos);
	}
	const Msg end = seq_msg(MSG_END, seq, 0, end_pos, 0);
	forget_seq(seq, UINT32_MAX);
	if (forward)
		edges(end);		// after forgetting: the end stays kept
	seqs.erase(seq);
}

// on along the edges an end takes: the owner to group 0's other seats, each seat to the next
// group's same rank (a pipeline: the next node), and to its copies and joining nodes
void Node::edges(const Msg &msg)
{
	if (seat < 0)
		return;
	if (seat == 0)
		for (int f : lk.followers)
			send_kept(f, msg);
	if (lk.next >= 0)
		send_kept(lk.next, msg);
	for (int c : view.seat[seat].members)
		if (c != id && !view.dead(c))
			send(c, Msg(msg));
	for (const auto &[n, since] : joining)
		send(n, Msg(msg));
}

// the end of a sequence: a copy applies its last step first; a primary passes it on
void Node::end_msg(const Msg &msg)
{
	if (!admit(msg))
		return;
	auto it = seqs.find(msg.h.seq);
	if (!is_primary() && it != seqs.end() && it->second.has_pending) {
		replay(it->second, it->second.pending);
		it->second.has_pending = false;
	}
	end_seq(msg.h.seq, is_primary(), msg.h.pos);
}

// the owner computes a sequence again in a newer round: the older rounds forgotten (a step waiting
// for partial sums of it is left first), and passed on along the edges of an end
void Node::reset(Msg &msg)
{
	const MsgHeader &h = msg.h;
	auto it = seqs.find(h.seq);
	auto e = ended.find(h.seq);
	const bool news = it != seqs.end() ? h.round > it->second.round : (e == ended.end() || h.round > e->second);
	if (!news)
		return;
	if (exch_seq == h.seq && it != seqs.end()) {
		leave_step = true;	// forgotten when the step is left (Node::step)
		it->second.round = h.round;
	} else
		admit(msg);		// the older rounds forgotten
	if (is_primary())
		edges(msg);
}

// a step's input for this node's seat (a pass, a prompt's piece, the owner's next token): computed
// if it is at the sequence's position; an older one was done; a gap (a piece lost with a primary,
// more than was kept) means the sequence starts again
void Node::compute_input(Msg &msg)
{
	if (!admit(msg))
		return;
	Seq &s = seq_of(msg.h.seq);
	s.heard = now_ns();
	State &st = state(msg.h.seq);
	if (msg.h.pos < st.n_past)
		return;
	if (msg.h.pos > st.n_past || s.unsynced) {
		fprintf(stderr, "node %d: seat %d: sequence %u at %d, a step at %d: computed again from its start\n", id, seat,
			msg.h.seq, st.n_past, msg.h.pos);
		if (seat == 0)
			restart.insert(msg.h.seq);
		else
			send_seat(0, seq_msg(MSG_RESTART, msg.h.seq, 0, 0, 0));
		return;
	}
	if (msg.h.type == MSG_STEP) {
		int32_t tok;
		memcpy(&tok, msg.data.data(), sizeof(tok));
		step(msg.h.seq, msg.h.step, &tok, 1, nullptr);
		return;
	}
	const bool final = msg.h.type == MSG_FORWARD;
	const int32_t *tokens = (const int32_t *)msg.data.data();
	const float *hidden = (const float *)(msg.data.data() + (size_t)msg.h.T * sizeof(int32_t));
	if (!m.has_layers()) {	// a pipeline's head rows only
		StepOut res;
		const uint64_t t = now_ns();
		r->head(hidden, msg.h.T, res);
		trace.add(EV_STEP, msg.h.seq, msg.h.step, (uint32_t)(r->times.build / 1000), r->times.compute, t);
		best_token(msg.h.seq, msg.h.step, msg.h.pos + msg.h.T, res.logits);
		return;
	}
	step(msg.h.seq, msg.h.step, tokens, msg.h.T, hidden, final);
}

void Node::step(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, const float *hidden, bool final)
{
	if (!is_primary())
		return;
	Seq &s = seq_of(seq);
	const uint32_t rd = s.round;
	State &st = state(seq);
	const int pos = st.n_past;
	StepOut res;
	const uint64_t t = now_ns();
	StepIn in{ tokens, hidden, T, false };
	in.skip_head = !final;
	NetExchange ex(*this, seq, rd, stepno, pos, T);
	r->step(st, in, res, lk.P > 1 ? &ex : nullptr);
	exch_seq = 0;
	if (res.left) {			// its round is over (a reset came, or it is to be computed again):
		leave_step = false;	// the step half done, the state is of no use
		auto it = seqs.find(seq);
		if (it != seqs.end())
			forget_seq(seq, std::max(it->second.round, rd + 1));
		return;
	}
	const StepTimes &x = r->times;
	trace.add(EV_STEP, seq, stepno, (uint32_t)(x.build / 1000), x.compute, t);
	trace.add(EV_SYNC, seq, stepno, x.graphs, x.wait, t);
	if (r->pad.on())
		trace.add(EV_CPU, seq, stepno, (uint32_t)(x.pad / 1000), x.mem, t);
	progress++;
	s.heard = s.progress_at = now_ns();
	if (catching > 0)
		catching--;
	outputs(seq, stepno, tokens, T, pos, final, res);
	to_copies(seq, stepno, pos, T);	// after the outputs
}

void Node::outputs(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, int pos, bool final,
		   const StepOut &res)
{
	if (m.has_head) {
		if (final)
			best_token(seq, stepno, pos + T, res.logits);
		return;
	}
	const size_t col = res.hidden.size() / T;	// one position's state
	if (lk.next >= 0) {
		Msg fw = seq_msg(final ? MSG_FORWARD : MSG_PREFILL, seq, stepno, pos, T);
		const size_t tb = (size_t)T * sizeof(int32_t), hb = res.hidden.size() * sizeof(float);
		fw.data.resize(tb + hb);
		memcpy(fw.data.data(), tokens, tb);
		memcpy(fw.data.data() + tb, res.hidden.data(), hb);
		send_kept(lk.next, fw);
		return;
	}
	if (!final)		// a prompt's piece before the last: nothing for the head
		return;
	for (int h : lk.heads) {	// a pipeline's head nodes need the last position only
		Msg fw = seq_msg(MSG_FORWARD, seq, stepno, pos + T - 1, 1);
		fw.data.resize(sizeof(int32_t) + col * sizeof(float));
		memcpy(fw.data.data(), &tokens[T - 1], sizeof(int32_t));
		memcpy(fw.data.data() + sizeof(int32_t), res.hidden.data() + col * (T - 1), col * sizeof(float));
		send_kept(h, fw);
	}
}

// this node's best token of its rows, to the owner
void Node::best_token(uint32_t seq, uint32_t stepno, int32_t pos, const std::vector<float> &logits)
{
	const int32_t best = greedy(logits.data(), (int)logits.size());
	const int32_t tok = (int32_t)m.head_lo + best;
	Msg tk = seq_msg(MSG_TOKEN, seq, stepno, pos, 1);
	tk.data.resize(sizeof(int32_t) + sizeof(float));
	memcpy(tk.data.data(), &tok, sizeof(int32_t));
	memcpy(tk.data.data() + sizeof(int32_t), &logits[best], sizeof(float));
	send_kept(0, tk);
}

// the step just computed, for the seat's copies and the nodes joining it; the owner's
// first step of a round also gives them the record
void Node::to_copies(uint32_t seq, uint32_t stepno, int pos, int T)
{
	if (!survival || seat < 0)
		return;
	std::vector<int> to;
	for (int c : view.seat[seat].members)
		if (c != id && !view.dead(c))
			to.push_back(c);
	for (const auto &[n, since] : joining)
		to.push_back(n);
	if (to.empty())
		return;
	Seq &s = seq_of(seq);
	if (seat == 0 && pos == 0) {		// the record: client, prompt, tokens to give
		Msg rec = seq_msg(MSG_STATE, seq, stepno, 0, 0);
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
	const uint64_t t = now_ns();
	Msg sm = seq_msg(MSG_STATE, seq, stepno, pos, T);
	sm.h.to = seat;
	r->pack(*s.st, pos, T, sm.data);
	trace.add(EV_PACK, seq, stepno, (uint32_t)sm.data.size(), now_ns() - t, t);
	for (int c : to)
		send(c, Msg(sm));
}

// a copy: its primary's step. One step waits: the next applies it, a step at the same
// position replaces it (computed again by a new primary, the same bits), an older one is dropped,
// a gap leaves the sequence out of step.
void Node::follow(Msg &&msg)
{
	if (!admit(msg))
		return;
	Seq &s = seq_of(msg.h.seq);
	s.heard = now_ns();
	if (msg.h.flags == 2) {			// the owner's record
		const char *p = msg.data.data();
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
	State &st = state(msg.h.seq);
	if (!s.has_pending) {
		if (msg.h.pos == st.n_past) {
			s.pending = std::move(msg);
			s.has_pending = true;
		} else if (msg.h.pos > st.n_past)
			s.unsynced = true;
		return;
	}
	const MsgHeader ph = s.pending.h;
	if (msg.h.pos == ph.pos)
		s.pending = std::move(msg);
	else if (msg.h.pos == ph.pos + ph.T) {
		replay(s, s.pending);
		s.pending = std::move(msg);
	} else if (msg.h.pos > ph.pos + ph.T) {
		s.has_pending = false;
		s.unsynced = true;
	}
}

void Node::replay(Seq &s, const Msg &msg)
{
	State &st = state(msg.h.seq);
	const uint64_t t = now_ns();
	r->replay(st, msg.data.data(), msg.data.size(), msg.h.T);
	trace.add(EV_REPLAY, msg.h.seq, msg.h.step, (uint32_t)((now_ns() - t) / 1000), r->times.compute, t);
	progress++;
	if (seat == 0 && !s.prompt.empty()) {	// the record's tokens given: the steps' inputs
		const int plen = (int)s.prompt.size();
		const int32_t *tok = (const int32_t *)msg.data.data();
		for (int i = 0; i < msg.h.T; i++) {
			const int p = msg.h.pos + i - plen;
			if (p >= 0 && p == (int)s.out.size())
				s.out.push_back(tok[i]);
		}
	}
}
