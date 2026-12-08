// The owner, seat 0's primary (docs/survival.md): it takes the client's requests, picks each token
// from the head's answers, orders group 0's steps and pushes the tokens to the client; it computes a
// sequence again from its start when it has to (a restart, its watchdog), and a new owner goes on
// from what the client says it has.
#include <algorithm>
#include <cstring>

#include "model/util.h"
#include "swarm/node/node_impl.h"

// a request: the owner starts it (a node that is not passes it on); its prompt goes to group 0's
// other seats, which compute it with the owner
void Node::request(Msg &msg)
{
	const bool owner = is_owner();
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
		// a new owner: kept for after the client's RESUME; none of a sequence it has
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
		end_seq(seq, true, (int32_t)(s.prompt.size() + s.n_gen) - 1);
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

// the tokens the client has not had, pushed to it (when it is not connected: when it is back, or
// tells what it has with MSG_RESUME)
void Node::give(uint32_t seq, Seq &s)
{
	connect_client(s);
	while (s.pushed < s.out.size() && s.pushed < s.generated) {
		const int32_t tok = s.out[s.pushed];
		Msg o = make_msg(MSG_OUTPUT, seq, s.pushed + 1, 0, s.pushed + 1 >= s.n_gen ? 1 : 0);
		o.h.src = id;
		o.data.assign((const char *)&tok, (const char *)&tok + sizeof(tok));
		if (!client.push(std::move(o)))
			break;
		s.pushed++;
	}
}

void Node::connect_client(Seq &s)
{
	if (!s.client_ip.empty())
		client.connect(s.client_ip, s.client_port, id, CONNECT_BEATS * beat_ns(), &trace);
}

// the owner: sequence seq again from its start, in a new round: every node drops the
// old round; the steps are the first time's, so the tokens are the same (decide() checks them)
void Node::restart_seq(uint32_t seq)
{
	auto it = seqs.find(seq);
	if (it == seqs.end() || it->second.prompt.empty() || !is_owner())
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

// MSG_RESUME: the client tells what it has. A new owner waits for it (resume); an owner that has
// been going on with the sequence lately (no RESUME awaited) pushes only the outputs the client does
// not have (a client stalled while this node was busy, a RESUME late). Another node passes it on.
void Node::client_resume(Msg &msg)
{
	if (!is_owner()) {
		msg.h.to = 0;
		pass_on(msg);
		return;
	}
	auto it = seqs.find(msg.h.seq);
	const size_t at = (size_t)std::max(msg.h.T, 0) * sizeof(int32_t);
	if (it != seqs.end() && !awaiting.count(msg.h.seq) && it->second.st && !it->second.unsynced &&
	    now_ns() - it->second.progress_at < 10 * beat_ns() && msg.data.size() >= at + sizeof(int32_t)) {
		int32_t k;
		memcpy(&k, msg.data.data() + at, sizeof(k));
		if (k >= 0 && (uint32_t)k < it->second.pushed)
			it->second.pushed = k;
		give(msg.h.seq, it->second);
		return;
	}
	awaiting.erase(msg.h.seq);
	resume(msg);
}

// MSG_RESTART: a node asks for sequence seq (of round `round`; seq 0: every sequence) to be computed
// again from its start; a step waiting for partial sums of it is left
void Node::restart_msg(Msg &msg)
{
	const MsgHeader &h = msg.h;
	if (!is_owner()) {
		msg.h.to = 0;
		pass_on(msg);
		return;
	}
	for (auto &[s, sq] : seqs)
		if (!sq.prompt.empty() && (h.seq == 0 || (s == h.seq && sq.round == h.round)))
			restart.insert(s);
	if (exch_seq && restart.count(exch_seq))
		leave_step = true;
}

// this node became the owner after the start: the clients it knows of are told (MSG_HERE), and its
// sequences wait for what each says it has (MSG_RESUME)
void Node::new_owner()
{
	for (auto &[s, sq] : seqs)
		if (!sq.client_ip.empty()) {
			awaiting.insert(s);
			sq.progress_at = now_ns();
			connect_client(sq);
			Msg here = make_msg(MSG_HERE, s, 0, id, 0);
			here.h.src = id;
			client.push(std::move(here));
		}
}

// the owner, new: the client says what it has; go on from this node's state if it fits,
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
		end_seq(msg.h.seq, true, plen + (int32_t)s.n_gen - 1);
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

// the owner, between steps: a sequence that made no progress for its watchdog time is computed
// again (a lost message, a node gone and nobody noticing: slower, never stuck); the time doubles
// each time, so that a long prompt gets the time it takes
void Node::watchdog()
{
	if (!is_owner())
		return;
	const uint64_t now = now_ns(), beat = beat_ns();
	for (auto &[s, sq] : seqs) {
		if (sq.prompt.empty() || sq.n_gen == 0 || sq.generated >= sq.n_gen)
			continue;
		if (!sq.watchdog)
			sq.watchdog = WATCHDOG_BEATS;
		if (!sq.progress_at)
			sq.progress_at = now;
		if (now - sq.progress_at < sq.watchdog * beat)
			continue;
		fprintf(stderr, "node %d: sequence %u: no progress for %llu beats: computed again from its start\n", id, s,
			(unsigned long long)sq.watchdog);
		sq.watchdog *= 2;
		sq.progress_at = now;
		restart.insert(s);
	}
}
