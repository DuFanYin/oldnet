// A node of a run: the seat it holds (layers, rows of the output head, or both), its sequences'
// state, and the messages between nodes (the design notes, -split.md, -sync.md).
// Seat 0's primary is the owner: it takes the client's requests, picks each token from the head's
// answers, orders group 0's steps and pushes the tokens to the client. Rank r of a split group
// passes the hidden state to rank r of the next; the last group's seats send their best token to
// the owner. A seat may have copies standing by and the nodes may store other seats' shares: who
// holds what, and what happens when nodes go, is the design notes (view.h,
// failover.cpp). This file: the main loop, computing, data messages (their checks for an old
// round or a step already done, passing them on to a seat's primary, keeping the last ones sent
// to send a new primary), the copies following their primary, the owner and its client.
#include "node.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>

#include "ggml-cpu.h"
#include "node_impl.h"
#include "util.h"

void Inbox::push(Msg &&m, bool front)
{
	{
		std::lock_guard<std::mutex> g(mu);
		if (front)
			q.push_front(std::move(m));
		else
			q.push_back(std::move(m));
	}
	cv.notify_one();
}

bool Inbox::pop_for(uint64_t ns, Msg &m)
{
	std::unique_lock<std::mutex> g(mu);
	if (!cv.wait_for(g, std::chrono::nanoseconds(ns), [this] { return !q.empty(); }))
		return false;
	m = std::move(q.front());
	q.pop_front();
	return true;
}

// ---------------------------------------------------------------- sending

Msg Node::seq_msg(MsgType t, uint32_t seq, uint32_t step, int32_t pos, int32_t T)
{
	Msg m = make_msg(t, seq, step, pos, T);
	auto it = seqs.find(seq);
	m.h.round = it != seqs.end() ? it->second.round : 0;
	return m;
}

void Node::send(int to, Msg &&msg)
{
	if (msg.h.src < 0) {
		msg.h.src = id;
		msg.h.inc = inc;
	}
	if (msg.h.from < 0 && seat >= 0) {
		msg.h.from = seat;
		msg.h.gen = view.seat[seat].gen;
	}
	if (to == id) {
		inbox.push(std::move(msg), true);	// to itself (a single node is its own ring)
		return;
	}
	if (to < 0)
		return;
	deliver(to, std::move(msg));
}

void Node::send_seat(int q, Msg &&msg)
{
	msg.h.to = q;
	const int p = view.seat[q].primary();
	if (p >= 0 && !view.dead(p))
		send(p, std::move(msg));	// else it waits in kept, if it is kept, for the next primary
}

void Node::send_kept(int q, const Msg &msg)
{
	if (!failover) {		// nothing to send a new primary again
		send_seat(q, Msg(msg));
		return;
	}
	std::deque<Msg> &d = kept[{ q, msg.h.seq }];
	d.push_back(msg);
	d.back().h.to = q;
	while (d.size() > KEEP_STEPS)
		d.pop_front();
	send_seat(q, Msg(msg));
}

// msg queued on the connection to node `to`, made on first use by its sender thread (Sender::
// start_to): no thread of this node ever waits for a connect. A connection that failed (never
// made, or a write failed) is made again only after CONNECT_BEATS; meanwhile messages to that
// node are dropped (the watchdog, the kept messages and anti-entropy cover what is lost). The
// main thread and the receiver thread (resend) both send: the map is under out_mu.
bool Node::deliver(int to, Msg &&msg)
{
	std::lock_guard<std::mutex> g(out_mu);
	if (gone.count(to))
		return false;
	auto it = out.find(to);
	if (it != out.end()) {
		if (!it->second->dead) {
			it->second->send(std::move(msg));
			return true;
		}
		if (now_ns() - it->second->dead_at < CONNECT_BEATS * (uint64_t)(plan.beat_ms * 1e6))
			return false;
		it->second->stop();	// its thread is done connecting (it failed): no wait
		out.erase(it);
	}
	const NodeSpec &nx = plan.nodes[to];
	auto s = std::make_unique<Sender>();
	s->pad = plan.pad_sw;
	Msg hello = make_msg(MSG_HELLO, 0, ROLE_UPSTREAM, id, 0);
	hello.h.src = id;
	hello.h.inc = inc;
	s->send(std::move(hello));
	s->send(std::move(msg));
	s->start_to(nx.ip, nx.port, 2000, &trace);
	out[to] = std::move(s);
	return true;
}

// a message for a seat this node does not do the work of: on to the seat's primary (the sender's
// view was old), and the sender told the seat's entry
void Node::pass_on(const Msg &msg)
{
	const int q = msg.h.to, p = q >= 0 ? view.seat[q].primary() : -1;
	if (p >= 0 && p != id && !view.dead(p))
		send(p, Msg(msg));
	if (msg.h.src >= 0 && msg.h.src != id && q >= 0)
		correct(msg.h.src, q);
}

void Node::correct(int node, int q)
{
	if (!corrected.insert({ node, q * 65536 + (int)(view.seat[q].gen & 0xffff) }).second)
		return;
	Msg v = make_msg(MSG_VIEW, 0, 0, 0, 0);
	v.data = pack_entry(q, view.seat[q]);
	send(node, std::move(v));
}

// ---------------------------------------------------------------- sequences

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

// section 7.5: every message of a sequence first. An older round than the sequence's: dropped; a
// newer one: the older rounds forgotten, the sequence in that round now; one of a sequence that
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

void Node::end_seq(uint32_t seq, bool forward)
{
	auto it = seqs.find(seq);
	if (it == seqs.end())
		return;
	const uint32_t rd = it->second.round;
	auto e = ended.find(seq);
	if (e != ended.end() && e->second >= rd)
		return;
	ended[seq] = rd;
	if (it->second.st) {		// the members of a seat must end with the same state, bit for bit
		const State &st = *it->second.st;
		fprintf(stderr, "node %d: seat %d: sequence %u round %u ends at %d, state %016llx\n", id, seat, seq, rd,
			st.n_past, (unsigned long long)st.hash());
	}
	if (forward) {
		Msg e = seq_msg(MSG_END, seq, 0, 0, 0);
		edges(e);
	}
	forget_seq(seq, UINT32_MAX);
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

// ---------------------------------------------------------------- computing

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
	to_copies(seq, stepno, pos, T);	// after the outputs (section 8)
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

// the step just computed, for the seat's copies and the nodes joining it (section 8); the owner's
// first step of a round also gives them the record
void Node::to_copies(uint32_t seq, uint32_t stepno, int pos, int T)
{
	if (!failover || seat < 0)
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

// a copy: its primary's step (section 8). One step waits: the next applies it, a step at the same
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
	if (!stage) {		// a pipeline's head rows only
		StepOut res;
		const uint64_t t = now_ns();
		r->head(hidden, msg.h.T, res);
		trace.add(EV_STEP, msg.h.seq, msg.h.step, (uint32_t)(r->times.build / 1000), r->times.compute, t);
		best_token(msg.h.seq, msg.h.step, msg.h.pos + msg.h.T, res.logits);
		return;
	}
	step(msg.h.seq, msg.h.step, tokens, msg.h.T, hidden, final);
}

// ---------------------------------------------------------------- partial results

void Node::keep_part(Msg &&msg)
{
	const MsgHeader &h = msg.h;
	int32_t from, sync;
	if (h.type == MSG_RESENT && h.flags == 1)
		return;		// "not kept": only of use to the step that asked (NetExchange::sum)
	if (msg.data.size() < 2 * sizeof(int32_t))
		die("node %d: a partial result of %zu bytes", id, msg.data.size());
	memcpy(&from, msg.data.data(), sizeof(from));
	memcpy(&sync, msg.data.data() + sizeof(from), sizeof(sync));
	if (from < 0 || from >= lk.P || from == lk.rank)
		return;
	auto it = seqs.find(h.seq);
	if (it != seqs.end() && h.round < it->second.round)
		return;
	auto done = summed.find(h.seq);		// sent again (a resend, a new primary's step)
	if (done != summed.end() && std::make_tuple(h.round, h.pos, (uint32_t)sync) <= done->second)
		return;
	auto &v = parts[{ h.seq, h.pos, (uint32_t)sync }];
	v.resize(lk.P);
	if (v[from].data.empty() || v[from].h.round < h.round)	// a newer round's replaces an older one's
		v[from] = std::move(msg);
}

// a part sent, kept for MSG_RESEND: a decode step's, of the last three steps (a new primary computes
// again the step its primary was in and the one before). A prompt piece's part is too big to keep:
// only that it went out over TCP and to which nodes (flags 1). Asked by one of them, it is on its
// way; asked by another (a new primary: it went to the old one), the answer is that it is not kept,
// and the asker has the sequence computed again (7.6)
void Node::remember(const Msg &pm, const std::vector<int> &to)
{
	std::lock_guard<std::mutex> g(sent_mu);
	if (pm.h.T == 1)
		sent.push_back(pm);
	else {
		Msg stub;
		stub.h = pm.h;
		stub.h.flags = 1;
		stub.data.assign(pm.data.begin(), pm.data.begin() + 2 * sizeof(int32_t));
		for (int n : to)
			stub.data.insert(stub.data.end(), (const char *)&n, (const char *)&n + sizeof(n));
		stub.h.bytes = stub.data.size();
		sent.push_back(std::move(stub));
	}
	while (sent.size() > 6 * (size_t)(m.last - m.first + 1) + 16)
		sent.pop_front();
}

void Node::multicast_part(Msg &&pm)
{
	pm.h.src = id;
	pm.h.inc = inc;
	pm.h.to = seat;		// every seat of the group takes it; `to` is only checked against the group
	mtx->send(std::move(pm));
}

// the receiver thread: a part asked for again; sent over TCP if it went out (else it is on its way,
// or not computed yet); a prompt piece's, not kept: the answer says so (flags 1)
void Node::resend(const Msg &rq)
{
	int32_t asker, sync;
	if (rq.data.size() != 2 * sizeof(int32_t))
		return;
	memcpy(&asker, rq.data.data(), sizeof(asker));
	memcpy(&sync, rq.data.data() + sizeof(asker), sizeof(sync));
	if (asker < 0 || asker >= (int)plan.nodes.size())
		return;
	Msg again;
	{
		std::lock_guard<std::mutex> g(sent_mu);
		auto it = std::find_if(sent.begin(), sent.end(), [&](const Msg &pm) {
			int32_t s;
			memcpy(&s, pm.data.data() + sizeof(int32_t), sizeof(s));
			return pm.h.seq == rq.h.seq && pm.h.pos == rq.h.pos && s == sync && pm.h.round == rq.h.round;
		});
		if (it == sent.end())
			return;
		again = *it;
	}
	if (again.h.flags == 1) {	// a stub: on its way to the asker, or not kept (flags 1 stays)
		const int32_t *to = (const int32_t *)(again.data.data() + 2 * sizeof(int32_t));
		const size_t n = again.data.size() / sizeof(int32_t) - 2;
		if (std::find(to, to + n, asker) != to + n)
			return;
		again.data.resize(2 * sizeof(int32_t));
		again.h.bytes = again.data.size();
	}
	again.h.type = MSG_RESENT;
	again.h.src = id;
	again.h.inc = inc;
	again.h.to = rq.h.from;
	deliver(asker, std::move(again));
}

bool NetExchange::sum(int il, int k, std::vector<float> &part)
{
	const uint32_t sync = 2 * il + k;
	const auto key = std::make_tuple(seq, pos, sync);
	Msg pm = make_msg(MSG_PARTIAL, seq, stepno, pos, T);
	pm.h.round = round;
	pm.h.from = n.seat;
	pm.h.gen = n.view.seat[n.seat].gen;
	const int32_t head[2] = { n.lk.rank, (int32_t)sync };
	pm.data.resize(sizeof(head) + part.size() * sizeof(float));
	memcpy(pm.data.data(), head, sizeof(head));
	memcpy(pm.data.data() + sizeof(head), part.data(), part.size() * sizeof(float));
	const std::vector<int> peers = n.view.peers(n.seat);
	bool local = true;		// every peer's primary off this node's access switch
	std::vector<int> to;
	for (int p : peers) {
		const int pp = n.view.seat[p].primary();
		local = local && pp >= 0 && n.view.leaf[pp] == n.view.leaf[n.id];
		if (pp >= 0 && !n.view.dead(pp))
			to.push_back(pp);
	}
	n.remember(pm, to);
	// a prompt piece's part over TCP: it is not kept (remember), so it must not be lost
	if (T == 1 && n.mtx && n.mjoined && local && sizeof(MsgHeader) + pm.data.size() <= MAX_DATAGRAM)
		n.multicast_part(std::move(pm));
	else
		for (int p : peers)
			n.send_seat(p, Msg(pm));
	auto missing = [&] {		// ranks whose part has not come
		std::vector<int> r;
		auto it = n.parts.find(key);
		for (int i = 0; i < n.lk.P; i++)
			if (i != n.lk.rank && (it == n.parts.end() || it->second[i].data.empty() ||
					       it->second[i].h.round != round))
				r.push_back(i);
		return r;
	};
	// a part not in after RESEND_NS is asked for again over TCP from its rank's current primary (at
	// once by a new primary computing steps again: the others sent theirs already)
	// by deadline: messages that come meanwhile (heartbeats too) do not put the asking off
	uint64_t ask_at = now_ns() + (n.catching ? 0 : RESEND_NS);
	n.exch_seq = seq;
	n.waiting_since = now_ns();
	for (std::vector<int> miss = missing(); !miss.empty(); miss = missing()) {
		n.waiting.clear();
		for (int r : miss)
			n.waiting.push_back(n.seat - n.lk.rank + r);
		n.tick(true);		// at most every half beat (Node::tick)
		if (n.leave_step) {
			n.waiting.clear();
			return false;
		}
		Msg msg;
		const uint64_t now = now_ns();
		if (now >= ask_at || !n.inbox.pop_for(ask_at - now, msg)) {
			for (int r : miss) {
				Msg rq = make_msg(MSG_RESEND, seq, stepno, pos, 0);
				rq.h.round = round;
				rq.h.from = n.seat;
				const int32_t ask[2] = { n.id, (int32_t)sync };
				rq.data.assign((const char *)ask, (const char *)ask + sizeof(ask));
				n.send_seat(n.seat - n.lk.rank + r, std::move(rq));
			}
			ask_at = now_ns() + RESEND_NS;
			continue;
		}
		if (n.control(msg)) {
			if (n.leave_step) {
				n.waiting.clear();
				return false;
			}
			continue;
		}
		if (msg.h.type == MSG_RESENT && msg.h.flags == 1) {
			// a prompt piece's part, not kept by its rank: this new primary cannot compute the
			// step; the sequence is computed again from its start (7.6)
			if (msg.h.seq != seq || msg.h.round != round || msg.h.pos != pos)
				continue;
			fprintf(stderr, "node %d: seat %d: sequence %u, a part of the step at %d is not kept: computed again from "
				"its start\n", n.id, n.seat, seq, pos);
			if (n.seat == 0)
				n.restart.insert(seq);
			else {
				Msg rs = make_msg(MSG_RESTART, seq, 0, 0, 0);
				rs.h.round = round;
				n.send_seat(0, std::move(rs));
			}
			n.waiting.clear();
			n.leave_step = true;
			return false;
		}
		if (msg.h.type == MSG_PARTIAL || msg.h.type == MSG_RESENT)
			n.keep_part(std::move(msg));
		else
			n.later.push_back(std::move(msg));
	}
	n.waiting.clear();
	// the parts in rank order, the same on every node: this node's, and the others' in the messages
	std::vector<Msg> &v = n.parts[key];
	std::vector<const float *> p(n.lk.P);
	for (int r = 0; r < n.lk.P; r++) {
		if (r == n.lk.rank) {
			p[r] = part.data();
			continue;
		}
		const size_t len = (v[r].data.size() - 2 * sizeof(int32_t)) / sizeof(float);
		if (len != part.size())
			die("node %d: partial results of %zu and %zu values", n.id, len, part.size());
		p[r] = (const float *)(v[r].data.data() + 2 * sizeof(int32_t));
	}
	std::vector<float> s(p[0], p[0] + part.size());
	for (int r = 1; r < n.lk.P; r++)
		for (size_t i = 0; i < s.size(); i++)
			s[i] += p[r][i];
	part = std::move(s);
	n.parts.erase(key);
	n.summed[seq] = { round, pos, sync };
	return true;
}

// ---------------------------------------------------------------- the owner

// a request: the owner starts it (a node that is not passes it on); its prompt goes to group 0's
// other seats, which compute it with the owner
void Node::request(Msg &msg)
{
	const bool owner = seat == 0 && is_primary();
	if (!owner && !(lk.follower && is_primary() && msg.h.to == seat)) {
		msg.h.to = 0;
		pass_on(msg);
		return;
	}
	if (!admit(msg))
		return;
	Seq &s = seq_of(msg.h.seq);
	const int32_t *prompt = (const int32_t *)msg.data.data();
	if (owner) {
		if (!s.prompt.empty() && msg.h.src != id)	// sent again
			return;
		if (s.prompt.empty()) {
			s.prompt.assign(prompt, prompt + msg.h.T);
			s.n_gen = msg.h.step;
			const char *a = msg.data.data() + (size_t)msg.h.T * sizeof(int32_t);
			if (msg.data.size() >= (size_t)msg.h.T * sizeof(int32_t) + sizeof(int32_t)) {
				int32_t port;
				memcpy(&port, a, sizeof(port));
				s.client_port = port;
				s.client_ip.assign(a + sizeof(port), (const char *)msg.data.data() + msg.data.size());
			}
			connect_client(s);
		}
		if (s.n_gen == 0)
			die("request %u asks for no tokens", msg.h.seq);
		Msg fw = msg;
		fw.h.round = s.round;
		fw.h.src = -1;
		fw.h.from = -1;
		for (int f : lk.followers)	// group 0 computes it together
			send_kept(f, fw);
	}
	const uint32_t rd = s.round;
	const int have = s.st ? s.st->n_past : 0;	// a new primary may have pieces already
	for (int b0 = 0; b0 < msg.h.T; b0 += UBATCH) {	// in pieces, as llama.cpp; they flow on at once
		const int n = std::min(UBATCH, msg.h.T - b0);
		if (b0 + n <= have)
			continue;
		auto it = seqs.find(msg.h.seq);
		if (b0 < have || it == seqs.end() || it->second.round != rd ||
		    (it->second.st ? it->second.st->n_past : 0) != b0)
			return;		// out of step, or the sequence started again (or its step was left) meanwhile
		step(msg.h.seq, 0, prompt + b0, n, nullptr, b0 + n == msg.h.T);
	}
}

// the owner: one seat's best token of the head's rows it holds; the best of them all, once every
// head seat answered this step
void Node::token(Msg &msg)
{
	if (!admit(msg))
		return;
	Seq &s = seq_of(msg.h.seq);
	if (awaiting.count(msg.h.seq) || s.prompt.empty()) {
		// a new owner: kept for after the client's RESUME (section 9); none of a sequence it has
		// no record of (claimed seat 0) either: the client comes with it
		held[msg.h.seq].push_back(msg);
		return;
	}
	int32_t tok;
	float logit;
	memcpy(&tok, msg.data.data(), sizeof(tok));
	memcpy(&logit, msg.data.data() + sizeof(tok), sizeof(logit));
	if (msg.h.step != s.generated || !s.got.insert(msg.h.from).second)
		return;			// a step done, or an answer in: sent again
	if (s.got.size() == 1 || logit > s.best_logit || (logit == s.best_logit && tok < s.best)) {
		s.best = tok;	// the first maximum
		s.best_logit = logit;
	}
	s.heard = now_ns();
	if ((int)s.got.size() < lk.n_heads)
		return;
	s.got.clear();
	decide(msg.h.seq, s, s.best);
}

void Node::decide(uint32_t seq, Seq &s, int32_t tok)
{
	if (s.generated < s.out.size()) {	// computed again (a restart, a resume): given before
		if (tok != s.out[s.generated])
			die("sequence %u round %u, computed again: token %u is %d, it was %d", seq, s.round, s.generated, tok,
			    s.out[s.generated]);
	} else
		s.out.push_back(tok);
	s.generated++;
	s.progress_at = now_ns();
	give(seq, s);
	if (s.generated >= s.n_gen) {
		end_seq(seq, true);
		return;
	}
	owner_steps(seq, s);
}

// the owner's next step: the last token in, group 0 with it in the owner's order
void Node::owner_steps(uint32_t seq, Seq &s)
{
	const int32_t tok = s.out[s.generated - 1];
	State &st = state(seq);
	Msg sm = seq_msg(MSG_STEP, seq, s.generated, st.n_past, 1);
	sm.data.assign((const char *)&tok, (const char *)&tok + sizeof(tok));
	for (int f : lk.followers)
		send_kept(f, sm);
	step(seq, s.generated, &tok, 1, nullptr);
}

// the tokens the client has not had, pushed to it
void Node::give(uint32_t seq, Seq &s)
{
	connect_client(s);
	std::lock_guard<std::mutex> g(client_mu);
	while (s.pushed < s.out.size() && s.pushed < s.generated) {
		if (!client || client->dead)
			break;		// pushed when the client is back (or tells what it has: MSG_RESUME)
		const int32_t tok = s.out[s.pushed];
		s.pushed++;
		Msg o = make_msg(MSG_OUTPUT, seq, s.pushed, 0, s.pushed >= s.n_gen ? 1 : 0);
		o.h.src = id;
		o.data.assign((const char *)&tok, (const char *)&tok + sizeof(tok));
		client->send(std::move(o));
	}
}

void Node::connect_client(Seq &s)
{
	if (s.client_ip.empty())
		return;
	std::lock_guard<std::mutex> g(client_mu);
	if (client && !client->dead && client_ip == s.client_ip && client_port == s.client_port)
		return;
	if (client) {
		if (client->dead && now_ns() - client->dead_at < CONNECT_BEATS * (uint64_t)(plan.beat_ms * 1e6))
			return;		// failed lately: tried again later
		client->stop();
		client.reset();
	}
	client = std::make_unique<Sender>();	// connected by its own thread: the owner never waits
	Msg hello = make_msg(MSG_HELLO, 0, ROLE_OWNER, id, 0);
	hello.h.src = id;
	client->send(std::move(hello));
	client->start_to(s.client_ip, s.client_port, 2000, &trace);
	client_ip = s.client_ip;
	client_port = s.client_port;
}

// the owner: sequence seq again from its start, in a new round (section 7.6): every node drops the
// old round; the steps are the first time's, so the tokens are the same (decide() checks them)
void Node::restart_seq(uint32_t seq)
{
	auto it = seqs.find(seq);
	if (it == seqs.end() || it->second.prompt.empty() || seat != 0 || !is_primary())
		return;
	Seq &s = it->second;
	const uint32_t old = s.round;
	// the new round above every older one, a former owner's too: (seat 0's generation, count)
	const uint32_t nr = std::max(old + 1, (view.seat[0].gen & 0xffff) << 16);
	forget_seq(seq, nr);
	s.round = nr;
	s.generated = 0;
	s.got.clear();
	s.progress_at = now_ns();
	awaiting.erase(seq);
	held.erase(seq);
	Msg rs = seq_msg(MSG_RESET, seq, 0, 0, 0);
	edges(rs);
	trace.add(EV_RESTART, seq, 0, old, s.out.size(), now_ns());
	fprintf(stderr, "node %d: sequence %u round %u computed again from its start as round %u: %zu prompt tokens, %zu "
		"tokens given\n", id, seq, old, s.round, s.prompt.size(), s.out.size());
	Msg rq = make_msg(MSG_REQUEST, seq, s.n_gen, 0, (int32_t)s.prompt.size());
	rq.h.round = s.round;
	rq.h.src = id;
	rq.data.assign((const char *)s.prompt.data(), (const char *)(s.prompt.data() + s.prompt.size()));
	request(rq);
}

// the owner, new (section 9): the client says what it has; go on from this node's state if it fits,
// else compute the sequence again with the client's tokens
void Node::resume(Msg &msg)
{
	const char *p = msg.data.data();
	const int32_t *prompt = (const int32_t *)p;
	const char *q = p + (size_t)msg.h.T * sizeof(int32_t);
	int32_t k, port;
	memcpy(&k, q, sizeof(k));
	const int32_t *got = (const int32_t *)(q + sizeof(k));
	const char *a = q + sizeof(k) + (size_t)k * sizeof(int32_t);
	memcpy(&port, a, sizeof(port));
	Seq &s = seq_of(msg.h.seq);
	s.prompt.assign(prompt, prompt + msg.h.T);
	s.n_gen = msg.h.step;
	s.client_port = port;
	s.client_ip.assign(a + sizeof(port), p + msg.data.size());
	const std::vector<int32_t> rec = s.out;
	s.progress_at = now_ns();
	s.out.assign(got, got + k);
	s.pushed = k;
	connect_client(s);
	const int plen = (int)s.prompt.size();
	const int applied = s.st ? s.st->n_past : -1;
	const int i = applied - plen;
	bool fits = s.st && !s.unsynced && i >= 0 && i <= k;
	for (size_t j = 0; fits && j < rec.size() && j < (size_t)k; j++)
		fits = rec[j] == got[j];
	fprintf(stderr, "node %d: the client resumes sequence %u: %d prompt tokens, %d had; this node at %d: %s\n", id,
		msg.h.seq, plen, k, applied, fits ? "goes on" : "computes it again");
	if (k >= (int)s.n_gen) {
		end_seq(msg.h.seq, true);
		return;
	}
	if (!fits) {
		restart_seq(msg.h.seq);
		return;
	}
	catching = 2;
	s.got.clear();
	if (i < k) {			// the next input is a token the client has
		s.generated = i + 1;
		owner_steps(msg.h.seq, s);
	} else
		s.generated = k;	// its token comes from the head's seats (sent again to this node)
	std::vector<Msg> h = std::move(held[msg.h.seq]);
	held.erase(msg.h.seq);
	for (Msg &t : h)
		token(t);
}

// ---------------------------------------------------------------- dispatch

void Node::dispatch(Msg &msg)
{
	if (control(msg))
		return;
	handle(msg);
}

void Node::handle(Msg &msg)
{
	const MsgHeader &h = msg.h;
	const bool mine = h.to < 0 || h.to == seat;
	switch (h.type) {
	case MSG_REQUEST:
		request(msg);
		break;
	case MSG_RESUME:
		if (seat == 0 && is_primary()) {
			// this owner going on with it (lately in progress, no RESUME awaited): only the outputs
			// the client does not have (a client stalled while this node was busy, a RESUME late)
			auto it = seqs.find(msg.h.seq);
			const size_t at = (size_t)std::max(msg.h.T, 0) * sizeof(int32_t);
			if (it != seqs.end() && !awaiting.count(msg.h.seq) && it->second.st && !it->second.unsynced &&
			    now_ns() - it->second.progress_at < 10 * (uint64_t)(plan.beat_ms * 1e6) &&
			    msg.data.size() >= at + sizeof(int32_t)) {
				int32_t k;
				memcpy(&k, msg.data.data() + at, sizeof(k));
				if (k >= 0 && (uint32_t)k < it->second.pushed)
					it->second.pushed = k;
				give(msg.h.seq, it->second);
				break;
			}
			awaiting.erase(msg.h.seq);
			resume(msg);
		} else {
			msg.h.to = 0;
			pass_on(msg);
		}
		break;
	case MSG_FORWARD:
	case MSG_PREFILL:
	case MSG_STEP:
		if (!mine || !is_primary())
			pass_on(msg);
		else
			compute_input(msg);
		break;
	case MSG_TOKEN:
		if (seat != 0 || !is_primary())
			pass_on(msg);
		else
			token(msg);
		break;
	case MSG_END: {
		if (!admit(msg))
			break;
		auto it = seqs.find(h.seq);
		if (!is_primary() && it != seqs.end() && it->second.has_pending) {
			replay(it->second, it->second.pending);	// a copy applies its last step first
			it->second.has_pending = false;
		}
		end_seq(h.seq, is_primary());
		break;
	}
	case MSG_STATE:
		if (mine && !is_primary())
			follow(std::move(msg));
		break;
	case MSG_SNAPSHOT:
		join(msg);
		break;
	case MSG_PARTIAL:
	case MSG_RESENT:
		if (is_primary())
			keep_part(std::move(msg));
		break;
	case MSG_SHUTDOWN:
		if (h.flags == 1) {		// from the client: the owner ends the run
			if (seat == 0 && is_primary())
				msg.h.flags = 0;
			else {
				msg.h.to = 0;
				pass_on(msg);
				break;
			}
		}
		if (is_primary()) {
			Msg sd = make_msg(MSG_SHUTDOWN, 0, 0, 0, 0);
			edges(sd);
			if (seat == 0)		// and the nodes holding no seat
				for (int n = 0; n < view.N; n++)
					if (n != id && view.where[n] < 0 && !view.dead(n))
						send(n, make_msg(MSG_SHUTDOWN, 0, 0, 0, 0));
		}
		shutting = true;
		break;
	default:
		break;
	}
}

// ---------------------------------------------------------------- receiver

// The receiver thread: accepts connections and reads whole messages as they arrive (the trace
// records when), for the main thread to take from the inbox; answers probes, heartbeats and resend
// requests itself; returns when woken.
void Node::receive(int lfd, int wake_fd)
{
	prctl(PR_SET_TIMERSLACK, 1UL);	// waits of microseconds (pad), not the default 50 us more
	std::vector<pollfd> fds = { { lfd, POLLIN, 0 }, { wake_fd, POLLIN, 0 } };
	if (mrx >= 0)
		fds.push_back({ mrx, POLLIN, 0 });
	if (beat_rx >= 0)
		fds.push_back({ beat_rx, POLLIN, 0 });
	const size_t first = fds.size();	// the first connection's
	std::map<int, int> from;		// a connection's fd -> the node it comes from
	std::set<int> leaving;			// ... that said bye
	for (;;) {
		if (poll(fds.data(), fds.size(), -1) < 0) {
			if (errno == EINTR)
				continue;
			die("poll: %s", strerror(errno));
		}
		if (fds[1].revents)
			return;
		for (size_t i = 0; i < fds.size(); i++) {
			if (i == 1 || !(fds[i].revents & (POLLIN | POLLHUP | POLLERR)))
				continue;
			const int fd = fds[i].fd;
			if (i == 0) {
				int c = accept_one(lfd);
				Msg hello;
				if (!read_msg(c, hello) || hello.h.type != MSG_HELLO) {
					close(c);
					continue;
				}
				if (hello.h.step == ROLE_PROBE) {	// is it there? yes, and the entry asked for
					Msg pong = make_msg(MSG_PONG, 0, 0, id, 0);
					const uint64_t pr = progress;
					pong.data.assign((const char *)&pr, (const char *)&pr + sizeof(pr));
					{
						std::lock_guard<std::mutex> g(view_mu);
						const int32_t at = seat;
						pong.data.insert(pong.data.end(), (const char *)&at, (const char *)&at + sizeof(at));
						if (hello.h.to >= 0 && hello.h.to < view.S) {
							const std::vector<char> e = pack_entry(hello.h.to, view.seat[hello.h.to]);
							pong.data.insert(pong.data.end(), e.begin(), e.end());
						}
					}
					pong.h.bytes = pong.data.size();
					pong.h.src = id;
					pong.h.inc = inc;
					std::vector<char> w(sizeof(pong.h) + pong.data.size());
					memcpy(w.data(), &pong.h, sizeof(pong.h));
					memcpy(w.data() + sizeof(pong.h), pong.data.data(), pong.data.size());
					if (write(c, w.data(), w.size()) != (ssize_t)w.size()) {}
					close(c);
					continue;
				}
				if (hello.h.step == ROLE_PREPARE || hello.h.step == ROLE_ACCEPT) {	// a vote (vote.cpp)
					Msg a = vote_answer(hello);
					std::vector<char> w(sizeof(a.h) + a.data.size());
					memcpy(w.data(), &a.h, sizeof(a.h));
					memcpy(w.data() + sizeof(a.h), a.data.data(), a.data.size());
					if (write(c, w.data(), w.size()) != (ssize_t)w.size()) {}
					close(c);
					continue;
				}
				if (hello.h.step == ROLE_UPSTREAM)
					from[c] = hello.h.pos;
				fds.push_back({ c, POLLIN, 0 });
				continue;
			}
			Msg msg;
			const uint64_t c0 = thread_cpu_ns();
			if (i < first) {		// the multicast socket, the heartbeats'
				if (!read_datagram(fd, msg))
					continue;
				if (fd == beat_rx) {
					if (msg.h.type == MSG_BEAT) {
						{
							std::lock_guard<std::mutex> g(beat_mu);
							last_beat[msg.h.pos] = now_ns();
							if (msg.h.from >= 0) {
								uint32_t &hg = heard_gen[msg.h.from];
								hg = std::max(hg, msg.h.gen);
							}
						}
						// the main thread sees it too (Node::control): a node a view change called
						// dead, back from a cut, is told to stop; one only believed dead here is not
						msg.h.src = msg.h.pos;
						inbox.push(std::move(msg));
					} else if (msg.h.type == MSG_VIEW)	// a primary's entry (anti-entropy)
						inbox.push(std::move(msg));
					continue;
				}
				if (msg.h.type != MSG_PARTIAL || standby_rx)
					continue;
			} else if (!read_msg(fd, msg)) {	// the peer closed
				auto f = from.find(fd);
				if (f != from.end() && !leaving.count(fd)) {	// without a bye: it may be gone
					Msg d = make_msg(MSG_DOWN, 0, 0, 0, 0);
					const int32_t who = f->second;
					d.data.assign((const char *)&who, (const char *)&who + sizeof(who));
					inbox.push(std::move(d));
				}
				close(fd);
				from.erase(fd);
				leaving.erase(fd);
				fds.erase(fds.begin() + i);
				i--;
				continue;
			}
			if (msg.h.type == MSG_BYE) {
				leaving.insert(fd);
				continue;
			}
			if (plan.pad_sw > 0)	// the slower machine reads it on another core: later, not busier
				sleep_ns((uint64_t)(plan.pad_sw * (thread_cpu_ns() - c0)));
			trace.add(EV_RECV, msg.h.seq, msg.h.step, msg.h.type, msg.h.sent_ns);
			if (msg.h.type == MSG_RESEND) {
				resend(msg);
				msg.data.clear();	// and the main thread sees the asker is there (Node::control)
				inbox.push(std::move(msg));
			} else
				inbox.push(std::move(msg));
		}
	}
}

// ---------------------------------------------------------------- the seat

void Node::links()
{
	lk = plan_links(plan, seat, m.hp.n_layer, m.hp.n_vocab, stage, m.has_head);
}

// the multicast group of this node's seat: bound (a socket the receiver thread polls), and joined
// only while this node is its primary
void Node::set_multicast(bool join)
{
	if (!plan.multicast_port || lk.P < 2 || seat < 0)
		return;
	const NodeSpec &me = plan.nodes[id];
	const int g = view.group(seat);
	const std::string grp = multicast_group(g);
	if (mgroup != g) {
		const int nfd = multicast_rx(grp, plan.multicast_port, me.ip, false);
		if (mrx >= 0) {		// the receiver thread polls the same fd, now the new group's
			if (mjoined)
				multicast_leave(mrx, multicast_group(mgroup), me.ip);
			dup2(nfd, mrx);
			close(nfd);
		} else
			mrx = nfd;
		mgroup = g;
		mjoined = false;
	}
	if (join && !mjoined) {
		multicast_join(mrx, grp, me.ip);
		mjoined = true;
	} else if (!join && mjoined) {
		multicast_leave(mrx, grp, me.ip);
		mjoined = false;
	}
	if (join && !mtx) {
		mtx = std::make_unique<Sender>();
		mtx->pad = plan.pad_sw;
		mtx->lossy = true;
		mtx->start(multicast_tx(grp, plan.multicast_port, me.ip), &trace);
	} else if (!join && mtx) {
		mtx->stop();
		mtx.reset();
	}
}

// this node takes seat q's share: the old one's memory back first, then q's weights from storage
// (no faster than plan.storage_mbs); its sequences' state goes
void Node::load_seat(int q)
{
	const uint64_t t0 = now_ns();
	const bool again = r != nullptr;
	if (again) {
		for (auto &[s, sq] : seqs)
			if (sq.st)
				r->forget(*sq.st);
		seqs.clear();
		parts.clear();
		summed.clear();
		kept.clear();
		later.clear();
		r.reset();
		set_multicast(false);
		m.~Model();
		new (&m) Model();
	}
	m.load(plan.model, plan.nodes[q].part, true);
	if (again && plan.storage_mbs > 0) {	// not the first load: from the device's storage
		const uint64_t want = (uint64_t)(m.w.bytes / (plan.storage_mbs * 1e6) * 1e9), took = now_ns() - t0;
		if (want > took)
			sleep_ns(want - took);
	}
	stage = m.has_layers();
	seat = q;
	links();
	r = std::make_unique<Runner>(m, be);
	r->pad.ops = plan.pad_ops;
	r->pad.sw = plan.pad_sw;
	r->pad.bw = plan.pad_bw;	// GB/s = bytes per ns
	r->record = failover;
	set_multicast(false);
	trace.add(EV_LOAD, 0, 0, (uint32_t)q, now_ns() - t0, t0);
}

// ---------------------------------------------------------------- run

int Node::run()
{
	const NodeSpec &me = plan.nodes[id];
	trace.node = id;
	failover = plan.copies > 1 || plan.store > 1;
	view.init(plan);
	votes.assign(view.S, Vote{});
	be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, plan.threads);
	load_seat(view.where[id]);
	if ((seat == 0 || lk.follower) != m.has_embd)
		die("node %d: the owner's seat (split: group 0) must hold layer 0", id);
	std::string what = stage ? strf("layers %d-%d", m.first, m.last) : std::string("");
	if (m.has_head)
		what += strf("%shead rows %lld-%lld", stage ? ", " : "", (long long)m.head_lo, (long long)m.head_hi);
	fprintf(stderr, "node %d: seat %d (%s), %.2f GiB (%.2f repacked, %.2f private)\n", id, seat, what.c_str(),
		m.w.bytes / 1073741824.0, m.w.repacked / 1073741824.0, m.w.priv / 1073741824.0);
	if (failover) {
		beat_rx = udp_bind(me.ip, me.port);
		beat_tx = udp_socket();
	}
	const int lfd = listen_on(me.ip, me.port);
	int wake[2];
	if (pipe2(wake, O_CLOEXEC) != 0)
		die("pipe: %s", strerror(errno));
	if (is_primary())
		become_primary(true);
	else
		standby_rx = true;
	update_beats();
	std::thread rx([&] { receive(lfd, wake[0]); });
	printf("ready\n");
	fflush(stdout);
	start_beats();

	while (!shutting) {
		Msg msg;
		if (!later.empty()) {
			msg = std::move(later.front());
			later.pop_front();
		} else if (!inbox.pop_for((uint64_t)(plan.beat_ms * 1e6), msg)) {
			tick(false);
			if (to_fence)
				do_fence();
			continue;
		}
		dispatch(msg);
		if (to_fence)
			do_fence();
		tick(false);
		if (to_fence)
			do_fence();
		while (!restart.empty()) {
			const uint32_t s = *restart.begin();
			restart.erase(restart.begin());
			restart_seq(s);
		}
	}
	beating = false;
	if (beater.joinable())
		beater.join();
	if (write(wake[1], "x", 1) != 1)
		die("cannot wake the receiver");
	rx.join();
	close(wake[0]);
	close(wake[1]);
	if (!plan.trace_dir.empty())
		trace.write(strf("%s/node%d.trace", plan.trace_dir.c_str(), id));
	{
		std::lock_guard<std::mutex> g(out_mu);
		for (auto &[to, s] : out) {	// done: not gone
			Msg bye = make_msg(MSG_BYE, 0, 0, id, 0);
			bye.h.src = id;
			s->send(std::move(bye));
			s->stop();
		}
	}
	{
		std::lock_guard<std::mutex> g(client_mu);
		if (client)
			client->stop();
	}
	if (mtx) {
		mtx->stop();
		if (mtx->dropped)
			fprintf(stderr, "node %d: %lu multicast partial results not sent (asked for again over TCP)\n", id,
				(unsigned long)mtx->dropped);
	}
	for (int fd : { mrx, beat_rx, beat_tx })
		if (fd >= 0)
			close(fd);
	close(lfd);
	if (r)
		fprintf(stderr, "node %d: %s\n", id, r->memory().c_str());
	fprintf(stderr, "node %d: done\n", id);
	return 0;
}

int run_node(const Plan &plan, int id)
{
	if (id < 0 || id >= (int)plan.nodes.size())
		die("node %d is not in the plan", id);
	signal(SIGPIPE, SIG_IGN);	// a write to a node that is gone fails, it does not end this one
	Node n(plan, id);
	return n.run();
}
