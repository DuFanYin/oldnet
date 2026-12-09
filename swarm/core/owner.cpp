// The owner, seat 0's primary (the design notes): it takes the client's requests, picks each
// token from the head's answers, orders group 0's steps and pushes the tokens to the client; it
// computes a sequence again from its start when a seat asks for it (MSG_RESTART), and a new owner
// goes on from what the client says it has. Without its client it starts nothing: no new step, no
// new round (the client is where the demand comes from); what it owes is done when the client is back.
// And it starts a round, a request's first or one computed again, only when every seat has a primary
// to compute it, as the seats say themselves (a seat being claimed has none until its share is
// read): the owner waits on every seat, so it asks every seat (Membership::seats_there); until then
// the sequence waits.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

// a request: the owner starts it (a node that is not passes it on); its prompt goes to group 0's
// other seats, which compute it with the owner
void Data::request(Msg &m)
{
	const bool owner = c.is_owner();
	const int seat = c.seat();
	if (!owner && !(seat >= 0 && c.lay.links[seat].follower && c.is_primary() && m.h.to == seat)) {
		m.h.to = 0;
		pass_on(m);
		return;
	}
	if (!admit(m))
		return;
	Seq &s = seqs[m.h.seq];
	const int32_t *prompt = (const int32_t *)m.data.data();
	if (owner) {
		if (!s.prompt.empty() && m.h.src != c.id)	// sent again
			return;
		if (s.prompt.empty()) {
			s.prompt.assign(prompt, prompt + m.h.T);
			s.n_gen = m.h.step;
			const char *a = m.data.data() + (size_t)m.h.T * sizeof(int32_t);
			if (m.data.size() >= (size_t)m.h.T * sizeof(int32_t) + sizeof(int32_t)) {
				int32_t port;
				memcpy(&port, a, sizeof(port));
				s.client_port = port;
				s.client_ip.assign(a + sizeof(port), (const char *)m.data.data() + m.data.size());
			}
		}
		if (s.n_gen == 0) {
			c.logf("request %u asks for no tokens", m.h.seq);
			return;
		}
		if (m.h.src != c.id && !c.m.seats_there(c.beats(WAIT_BEATS))) {
			own.restart.insert(m.h.seq);	// started when every seat says it has a primary
			return;
		}
		Msg fw = m;
		fw.h.round = s.round;
		fw.h.from = -1;
		for (int f : c.lay.links[0].followers)	// group 0 computes it together
			send_kept(f, fw);
	}
	s.todo.assign(prompt, prompt + m.h.T);
	next_piece(m.h.seq);
}

// the owner: one seat's best token of the head's rows it holds; the best of them all, once every
// head seat answered this step
void Data::token(const Msg &m)
{
	if (!admit(m))
		return;
	Seq &s = seqs[m.h.seq];
	if (own.awaiting.count(m.h.seq) || s.prompt.empty()) {
		// a new owner: kept for after the client's RESUME; none of a sequence it has no record of
		// (a claimed seat 0) either: the client comes with it
		own.held[m.h.seq].push_back(m);
		return;
	}
	int32_t tok;
	float logit;
	memcpy(&tok, m.data.data(), sizeof(tok));
	memcpy(&logit, m.data.data() + sizeof(tok), sizeof(logit));
	if (m.h.step != s.generated || !s.got.insert(m.h.from).second)
		return;			// a step done, or an answer in: sent again
	if (s.got.size() == 1 || logit > s.best_logit || (logit == s.best_logit && tok < s.best)) {
		s.best = tok;		// the first maximum
		s.best_logit = logit;
	}
	s.heard = c.now;
	if ((int)s.got.size() < c.lay.links[0].n_heads)
		return;
	s.got.clear();
	decide(m.h.seq, s, s.best);
}

void Data::decide(uint32_t seq, Seq &s, int32_t tok)
{
	if (s.generated < s.out.size()) {	// computed again (a own.restart, a resume): given before
		if (tok != s.out[s.generated])
			c.logf("WRONG: sequence %u round %llu, computed again: token %u is %d, it was %d", seq,
			     (unsigned long long)s.round, s.generated, tok, s.out[s.generated]);
	} else
		s.out.push_back(tok);
	s.generated++;
	give(seq, s);
	if (s.generated >= s.n_gen) {
		end_seq(seq, true, (int32_t)(s.prompt.size() + s.n_gen) - 1);
		return;
	}
	owner_steps(seq, s, false);
}

// step j of a sequence for group 0's other seats: the token given before it, at its position (a
// function of the record)
Msg Data::step_msg(uint32_t seq, const Seq &s, uint32_t j) const
{
	const int32_t tok = s.out[j - 1];
	Msg sm = make_msg(MSG_STEP, seq, j, (int32_t)(s.prompt.size() + j) - 1, 1);
	sm.h.round = s.round;
	sm.data.assign((const char *)&tok, (const char *)&tok + sizeof(tok));
	return sm;
}

// the owner's next step: the last token in, group 0 with it in the owner's order (again: a step the
// group was given before, by the owner before this one)
void Data::owner_steps(uint32_t seq, Seq &s, bool again)
{
	if (client_gone()) {
		// no client for a while: no new steps (a side of a partition without the client does not
		// compute on); the step is owed, and given when the client is back (Data::owed)
		c.logf("sequence %u: no word from its client for %llu beats: no new steps", seq,
		     (unsigned long long)((c.now - own.client_ok_at) / c.lay.beat_ns()));
		return;
	}
	const Msg sm = step_msg(seq, s, s.generated);
	const int32_t tok = s.out[s.generated - 1];
	for (int f : c.lay.links[0].followers)
		send_kept(f, sm);
	start_step(seq, s.generated, &tok, 1, nullptr, 0, true, again);
}

// a sequence whose last token is decided and whose next step was not given (the client was not
// there then): given now. True if a step is being computed.
bool Data::owed()
{
	for (auto &[s, sq] : seqs) {
		if (sq.prompt.empty() || own.awaiting.count(s) || !sq.has_state || sq.unsynced || !sq.todo.empty())
			continue;
		if (sq.generated == 0 || sq.generated >= sq.n_gen || sq.generated > sq.out.size())
			continue;
		if (sq.n_past != (int32_t)(sq.prompt.size() + sq.generated) - 1)
			continue;		// that step is done, or not this node's to give yet
		owner_steps(s, sq, false);
		return busy.has_value();
	}
	return false;
}

// the tokens the client has not had, pushed to it (when it is not connected: when it is back, or
// tells what it has with MSG_RESUME)
void Data::give(uint32_t seq, Seq &s)
{
	while (s.pushed < s.out.size() && s.pushed < s.generated) {
		const int32_t tok = s.out[s.pushed];
		Msg o = c.msg(MSG_OUTPUT);
		o.h.seq = seq;
		o.h.step = s.pushed + 1;
		o.h.pos = 0;
		o.h.T = s.pushed + 1 >= s.n_gen ? 1 : 0;
		o.data.assign((const char *)&tok, (const char *)&tok + sizeof(tok));
		o.h.bytes = (uint32_t)o.data.size();
		if (!c.io.to_client(s.client_ip, s.client_port, std::move(o)))
			break;
		client_there();
		s.pushed++;
	}
}

// a round greater than old and than every round an owner before this one started: (seat 0's
// generation, its writer, a count), the same order as seat 0's entries
uint64_t Data::new_round(uint64_t old)
{
	const Entry &e = c.m.view.seat[0];
	const uint64_t r = ((uint64_t)(e.gen & 0xffffff) << 40) | ((uint64_t)((e.by + 1) & 0xffff) << 24) |
			   (++own.round_count & 0xffffff);
	return std::max(old + 1, r);
}

// the owner: sequence seq from its start, in a new round: every node drops the old round; the steps
// of a sequence computed again are the first time's, so the tokens are the same (decide() checks
// them). A request that waited for the seats starts this way too.
void Data::restart_seq(uint32_t seq)
{
	auto it = seqs.find(seq);
	if (it == seqs.end() || it->second.prompt.empty() || !c.is_owner())
		return;
	Seq &s = it->second;
	const uint64_t old = s.round, nr = new_round(old);
	const bool first = !s.has_state && s.out.empty() && s.todo.empty();	// nothing of it was computed
	forget_seq(seq, nr);
	s.round = nr;
	s.generated = 0;
	s.got.clear();
	s.heard = c.now;
	own.awaiting.erase(seq);
	own.held.erase(seq);
	edges(seq_msg(MSG_RESET, seq, 0, 0, 0));
	if (first)
		c.logf("sequence %u starts, as round %llu: every seat says it has a primary now", seq, (unsigned long long)s.round);
	else
		c.logf("sequence %u round %llu computed again from its start as round %llu: %zu prompt tokens, %zu tokens "
		       "given", seq, (unsigned long long)old, (unsigned long long)s.round, s.prompt.size(), s.out.size());
	Msg rq = make_msg(MSG_REQUEST, seq, s.n_gen, 0, (int32_t)s.prompt.size());
	rq.h.round = s.round;
	rq.h.src = c.id;
	rq.data.assign((const char *)s.prompt.data(), (const char *)(s.prompt.data() + s.prompt.size()));
	request(rq);
}

// MSG_RESTART: a seat's primary cannot go on with sequence seq of round `round` from its state, and
// asks for it to be computed again from its start (it asks until the round changes). The owner does
// so once for a round, between two steps, when every seat has a primary; a step of the sequence being
// computed is left. An owner without the sequence's record waits for its client, which has it.
void Data::restart_msg(const Msg &m)
{
	const MsgHeader &h = m.h;
	if (!c.is_owner()) {
		Msg again(m);
		again.h.to = 0;
		pass_on(again);
		return;
	}
	auto it = seqs.find(h.seq);
	if (it == seqs.end() || it->second.prompt.empty() || it->second.round != h.round)
		return;
	own.restart.insert(h.seq);
	if (busy && busy->seq == h.seq && !client_gone())
		c.io.abort(busy->seq);
}

// MSG_RESUME: the client tells what it has. A new owner waits for it (resume), and so does one
// without the sequence's record or state; an owner that has both goes on as it was, and pushes the
// outputs the client does not have (a client that stalled while the sequence was being recovered).
// Another node passes it on.
void Data::client_resume(Msg &m)
{
	if (!c.is_owner()) {
		m.h.to = 0;
		pass_on(m);
		return;
	}
	auto it = seqs.find(m.h.seq);
	const size_t at = (size_t)std::max(m.h.T, 0) * sizeof(int32_t);
	if (it != seqs.end() && !own.awaiting.count(m.h.seq) && !it->second.prompt.empty() && it->second.has_state &&
	    !it->second.unsynced && m.data.size() >= at + sizeof(int32_t)) {
		int32_t k;
		memcpy(&k, m.data.data() + at, sizeof(k));
		if (k >= 0 && (uint32_t)k < it->second.pushed)
			it->second.pushed = k;
		give(m.h.seq, it->second);
		return;
	}
	own.awaiting.erase(m.h.seq);
	resume(m);
}

// the owner, new: the client says what it has; go on from this node's state if it fits, else
// compute the sequence again with the client's tokens
void Data::resume(const Msg &m)
{
	const char *p = m.data.data();
	const int32_t *prompt = (const int32_t *)p;
	const char *q = p + (size_t)m.h.T * sizeof(int32_t);
	int32_t k, port;
	memcpy(&k, q, sizeof(k));
	const int32_t *got = (const int32_t *)(q + sizeof(k));
	const char *a = q + sizeof(k) + (size_t)k * sizeof(int32_t);
	memcpy(&port, a, sizeof(port));
	Seq &s = seqs[m.h.seq];
	s.prompt.assign(prompt, prompt + m.h.T);
	s.n_gen = m.h.step;
	s.client_port = port;
	s.client_ip.assign(a + sizeof(port), p + m.data.size());
	const std::vector<int32_t> rec = s.out;
	s.heard = c.now;
	s.out.assign(got, got + k);
	s.pushed = k;
	const int plen = (int)s.prompt.size();
	const int applied = s.has_state ? s.n_past : -1;
	const int i = applied - plen;
	bool fits = s.has_state && !s.unsynced && i >= 0 && i <= k;
	for (size_t j = 0; fits && j < rec.size() && j < (size_t)k; j++)
		fits = rec[j] == got[j];
	c.logf("the client resumes sequence %u: %d prompt tokens, %d had; this node at %d: %s", m.h.seq, plen, k, applied,
	     fits ? "goes on" : "computes it again");
	if (k >= (int)s.n_gen) {
		end_seq(m.h.seq, true, plen + (int32_t)s.n_gen - 1);
		return;
	}
	if (!fits) {
		restart_seq(m.h.seq);
		return;
	}
	// what group 0's other seats may ask for again (the owner before this one kept it): the
	// prompt and the last steps, from the record
	Msg rq = make_msg(MSG_REQUEST, m.h.seq, s.n_gen, 0, plen);
	rq.h.round = s.round;
	rq.data.assign((const char *)s.prompt.data(), (const char *)(s.prompt.data() + plen));
	for (int f : c.lay.links[0].followers) {
		kept.erase({ f, m.h.seq });
		keep(f, rq, -1);
		for (int j = std::max(1, i - (int)KEEP_STEPS + 2); j <= i; j++)
			keep(f, step_msg(m.h.seq, s, j), -1);
	}
	s.got.clear();
	if (i < k) {			// the next input is a token the client has: a step given before
		s.generated = i + 1;
		owner_steps(m.h.seq, s, true);
	} else
		s.generated = k;	// its token comes from the head's seats (sent again to this node)
	std::vector<Msg> h = std::move(own.held[m.h.seq]);
	own.held.erase(m.h.seq);
	for (Msg &t : h)
		token(t);
}

// every KEEPALIVE_BEATS, the owner to the clients of its sequences (with copies or stored shares:
// the client goes looking for another owner when it hears nothing)
void Data::keepalive()
{
	if (!c.is_owner() || !c.lay.survival() || c.now - own.last_keepalive < c.beats(KEEPALIVE_BEATS))
		return;
	own.last_keepalive = c.now;
	std::set<std::pair<std::string, int>> to;
	for (const auto &[s, sq] : seqs)
		if (!sq.client_ip.empty() || sq.client_port)
			to.insert({ sq.client_ip, sq.client_port });
	for (const auto &[ip, port] : to)
		if (c.io.to_client(ip, port, c.msg(MSG_KEEPALIVE)))
			client_there();
}

// this node became the owner after the start: the clients it knows of are told (MSG_HERE), and its
// sequences wait for what each says it has (MSG_RESUME)
void Data::new_owner()
{
	for (auto &[s, sq] : seqs)
		if (!sq.client_ip.empty() || sq.client_port) {
			own.awaiting.insert(s);
			Msg here = c.msg(MSG_HERE);
			here.h.seq = s;
			if (c.io.to_client(sq.client_ip, sq.client_port, std::move(here)))
				client_there();
		}
}
