// The protocol core's entry points (events in) and its tables: what each message does, sending to a
// node, to a seat's primary, kept for a new primary. The rules themselves are in files of their own:
//
//   detect.cpp   heartbeats and who is suspected
//   seqs.cpp     a seat's sequences and steps: admitting messages (the round), the steps given to the
//                compute side, the outputs, the copies following their primary
//   sync.cpp     split layers' partial sums: sent, kept, asked for again, handed to the compute side
//   owner.cpp    the owner (seat 0's primary) and its client: requests, tokens, rounds, the watchdog
#include "swarm/core/core.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>

void Core::start(uint64_t t)
{
	now = started = client_ok_at = t;
	rng = 0x5eed0000ULL + (uint64_t)id * 0x9e3779b97f4a7c15ULL;
	view.init(lay);
	seat = share = lay.start[id];
	if (seat >= 0)
		lk = lay.links[seat];
	logf("starts in %s", seat >= 0 ? view.describe(seat).c_str() : "no seat (idle)");
}

void Core::message(uint64_t t, Msg &&m)
{
	receive(t, std::move(m));
	drain();
}

// the messages this node sent itself while handling an event
void Core::drain()
{
	while (!selfq.empty()) {
		Msg m = std::move(selfq.front());
		selfq.pop_front();
		receive(now, std::move(m));
	}
}

void Core::receive(uint64_t t, Msg &&m)
{
	now = t;
	heard_from(m);
	if (m.h.src >= lay.N)		// the client's: it is there
		client_ok_at = now;
	switch (m.h.type) {
	case MSG_BEAT:
	case MSG_KEEPALIVE:
		return;
	case MSG_PING_ACK:
		ping_ack(m);
		return;
	case MSG_PING_REQ:
		ping_req(m);
		return;
	case MSG_PING_REQ_ACK:
		ping_req_ack(m);
		return;
	case MSG_VIEW: {
		int q;
		Entry e;
		if (unpack_entry(m.data.data(), m.data.size(), q, e))
			apply_view(q, e);
		return;
	}
	case MSG_DOWN: {		// a node waiting on this seat cannot reach its primary: checked here too
		int32_t who;
		if (m.data.size() >= sizeof(who)) {
			memcpy(&who, m.data.data(), sizeof(who));
			if (seat >= 0 && view.seat[seat].primary() == who && who != id && !checks.count(who))
				check(who);
		}
		return;
	}
	case MSG_LOST: {
		int32_t w[2];
		if (m.data.size() >= sizeof(w)) {
			memcpy(w, m.data.data(), sizeof(w));
			lost(w[0], (uint32_t)w[1]);
		}
		return;
	}
	case MSG_LEAVE:
		leave(m);
		return;
	case MSG_JOIN:
		join_msg(std::move(m));
		return;
	case MSG_SNAPSHOT:
		snapshot_msg(std::move(m));
		return;
	case MSG_STORED: {
		int32_t q;
		if (m.data.size() >= sizeof(q)) {
			memcpy(&q, m.data.data(), sizeof(q));
			stored(m.h.src, q);
		}
		return;
	}
	case MSG_PING: {		// is it there? its seat, progress and the entry asked for
		Msg a = msg(MSG_PING_ACK);
		a.h.seq = m.h.seq;
		const int32_t at = seat;
		a.data.assign((const char *)&at, (const char *)&at + sizeof(at));
		a.data.insert(a.data.end(), (const char *)&progress, (const char *)&progress + sizeof(progress));
		if (m.h.to >= 0 && m.h.to < view.S) {
			const std::vector<char> e = pack_entry(m.h.to, view.seat[m.h.to]);
			a.data.insert(a.data.end(), e.begin(), e.end());
		}
		if (m.h.src >= 0 && m.h.src < lay.N)
			send(m.h.src, std::move(a));
		else if (m.data.size() >= sizeof(int32_t)) {	// the client's: its address in the data
			int32_t port;
			memcpy(&port, m.data.data(), sizeof(port));
			a.h.bytes = (uint32_t)a.data.size();
			io.to_client(std::string(m.data.begin() + sizeof(port), m.data.end()), port, std::move(a));
		}
		return;
	}
	case MSG_RESET:
		reset(m);
		return;
	case MSG_RESTART:
		restart_msg(m);
		return;
	case MSG_PARTIAL:
	case MSG_RESENT:
		if (m.h.type == MSG_RESENT && m.h.flags == 1) {
			// a prompt piece's part, not kept by its rank: the step waiting on it cannot be computed;
			// the sequence is computed again from its start
			if (wait && m.h.seq == wait->seq && m.h.round == wait->round && m.h.pos == wait->pos) {
				logf("seat %d: sequence %u, a part of the step at %d is not kept: computed again from its start",
				     seat, m.h.seq, m.h.pos);
				if (seat == 0)
					restart.insert(m.h.seq);
				else {
					Msg rs = seq_msg(MSG_RESTART, m.h.seq, 0, 0, 0);
					send_seat(0, std::move(rs));
				}
				io.abort(m.h.seq);
			}
			return;
		}
		if (is_primary()) {
			keep_part(std::move(m));
			try_sum();
		}
		return;
	case MSG_RESEND:
		resend(m);
		return;
	default:
		break;
	}
	if (busy) {			// the data's messages wait for the step being computed
		later.push_back(std::move(m));
		return;
	}
	handle(std::move(m));
	between_steps();
}

// the data's messages: a seat's that is not this node's, or that only its primary takes, go on to
// the primary this node knows (pass_on)
void Core::handle(Msg &&m)
{
	const MsgHeader &h = m.h;
	const bool mine = h.to < 0 || h.to == seat;
	switch (h.type) {
	case MSG_REQUEST:
		request(m);
		break;
	case MSG_RESUME:
		client_resume(m);
		break;
	case MSG_FORWARD:
	case MSG_PREFILL:
	case MSG_STEP:
		if (!mine || !is_primary())
			pass_on(m);
		else
			compute_input(m);
		break;
	case MSG_TOKEN:
		if (!is_owner())
			pass_on(m);
		else
			token(m);
		break;
	case MSG_END:
		end_msg(m);
		break;
	case MSG_STATE:
		if ((mine && !is_primary()) || (join_seat >= 0 && h.to == join_seat))
			follow(std::move(m));
		break;
	case MSG_SHUTDOWN:
		shutdown(m);
		break;
	default:
		logf("message of type %u from %d not handled", h.type, h.src);
	}
}

// the step being computed is over: what waited for it (sequences to compute again, data messages
// that came meanwhile), until a step is being computed again
void Core::between_steps()
{
	while (!busy && !shutting) {
		if (!restart.empty()) {
			const uint32_t s = *restart.begin();
			restart.erase(restart.begin());
			restart_seq(s);
			continue;
		}
		if (later.empty())
			break;
		Msg m = std::move(later.front());
		later.pop_front();
		handle(std::move(m));
	}
}

// the connection to peer was reset: suspected at once
void Core::closed(uint64_t t, int peer)
{
	now = t;
	if (peer >= 0 && peer < lay.N)
		heard[peer] = 0;
}

void Core::tick(uint64_t t)
{
	now = t;
	if (now - last_beat >= lay.beat_ns()) {
		last_beat = now;
		beat();
	}
	if (wait && now >= wait->ask_at)
		ask_again();
	pulls();
	watch_members();
	checks_due();
	watch_inputs();
	seat_checks_due();
	claims_due();
	anti_entropy();
	rebalance();
	joins_due();
	if (!busy) {
		watchdog();
		between_steps();
	}
	keepalive();
	drain();
}

// ---------------------------------------------------------------- sending

void Core::send(int to, Msg &&m)
{
	m.h.src = id;
	m.h.inc = (uint16_t)inc;
	if (m.h.from < 0 && seat >= 0) {
		m.h.from = seat;
		m.h.gen = view.seat[seat].gen;
	}
	m.h.bytes = (uint32_t)m.data.size();
	if (to == id) {			// to itself: after the event being handled
		selfq.push_back(std::move(m));
		return;
	}
	if (to >= 0)
		io.send(to, std::move(m));
}

void Core::send_seat(int q, Msg &&m)
{
	m.h.to = q;
	const int p = view.seat[q].primary();
	if (p >= 0)
		send(p, std::move(m));	// else it waits in kept, if it is kept, for the next primary
}

// to seat q's primary, and kept: a new primary of q gets the last KEEP_STEPS again
void Core::send_kept(int q, const Msg &m)
{
	if (lay.survival()) {
		std::deque<Msg> &d = kept[{ q, m.h.seq }];
		d.push_back(m);
		d.back().h.to = q;
		while (d.size() > KEEP_STEPS)
			d.pop_front();
	}
	send_seat(q, Msg(m));
}

// a message for a seat this node does not do the work of: on to the seat's primary (the sender's
// view was old)
void Core::pass_on(const Msg &m)
{
	const int q = m.h.to, p = q >= 0 ? view.seat[q].primary() : -1;
	if (p >= 0 && p != id) {
		Msg again(m);
		again.h.from = -1;
		send(p, std::move(again));
	}
	if (m.h.src >= 0 && m.h.src < lay.N && m.h.src != id && q >= 0)	// the sender's view was old
		correct(m.h.src, q);
}

// the client's shutdown, through the owner, then along the edges of an end to every node (and the
// idle ones)
void Core::shutdown(Msg &m)
{
	if (m.h.flags == 1) {		// from the client: the owner ends the run
		if (!is_owner()) {
			m.h.to = 0;
			pass_on(m);
			return;
		}
		m.h.flags = 0;
	}
	if (shutting)
		return;
	if (is_primary()) {
		Msg sd = msg(MSG_SHUTDOWN);
		edges(sd);
		if (seat == 0)
			for (int n = 0; n < view.N; n++)
				if (n != id && view.where[n] < 0)
					send(n, msg(MSG_SHUTDOWN));
	}
	shutting = true;
}

Msg Core::msg(MsgType t)
{
	Msg m = make_msg(t, 0, 0, id, 0);
	m.h.src = id;
	m.h.inc = (uint16_t)inc;
	return m;
}

void Core::logf(const char *fmt, ...)
{
	char buf[1024];
	int k = snprintf(buf, sizeof(buf), "node %d: ", id);
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf + k, sizeof(buf) - k, fmt, ap);
	va_end(ap);
	io.log(buf);
}
