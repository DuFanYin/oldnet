// The data plane's seam with the control plane (data.h), its tables and its events: which messages it
// takes even while a step is computed, what a role change, a new primary, a new epoch do to the
// sequences, snapshots for a node joining, sending kept messages, the steps' results.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

// ---------------------------------------------------------------- the seam

// the role changed: becoming the primary (handover: the primary gave it the seat between two steps:
// the last step it got is applied; else the step waiting is dropped and computed again from what the
// others send it again); stepping down from it (the step being computed is left, the state stays);
// not a member any more (the sequences' state goes; the share stays)
void Data::on_role(const Role &old, const Role &now, bool handover)
{
	if (now.kind == Role::primary && old.kind != Role::primary) {
		for (auto &[s, sq] : seqs) {
			if (handover && sq.has_pending) {
				sq.has_pending = false;
				apply(sq, s, std::move(sq.pending));
			}
			sq.has_pending = false;
		}
		if (!handover)
			catching = CATCH_STEPS;
		if (now.q == 0)
			new_owner();
		// a claimed seat's share just read: no sequence's state is here; seat 0 has no record of
		// any either (its client comes with what it has); another seat's are computed again
		if (old.kind == Role::loading && now.q != 0)
			c.send_seat(0, c.msg(MSG_RESTART));
	}
	if (old.kind == Role::primary && now.kind != Role::primary) {
		if (busy)
			c.io.abort(busy->seq);
		sync.wait.reset();
		catching = 0;
	}
	if (now.held() < 0 && now.kind != Role::joining && old.held() >= 0)
		for (auto &[s, sq] : seqs)
			if (sq.has_state) {
				c.io.forget(s);
				sq.has_state = false;
				sq.n_past = 0;
			}
}

// seat q has a new primary: the last messages sent it, sent it again
void Data::new_primary(int q, int node)
{
	for (const auto &[key, dq] : kept)
		if (key.first == q) {
			auto it = seqs.find(key.second);
			for (const Msg &m : dq)
				if (it == seqs.end() || m.h.round == it->second.round) {
					Msg again(m);
					again.h.from = -1;
					c.send(node, std::move(again));
				}
		}
}

// the connection to a node was reset, what it held lost: the seats whose primary it is (in this
// node's view) get the messages kept for them again, as a new primary would (duplicates are dropped
// by their round and position)
void Data::peer_closed(int node)
{
	for (int q = 0; q < c.lay.S; q++)
		if (c.m.view.seat[q].primary() == node)
			new_primary(q, node);
}

// a share is being read: every state goes with the epoch, and with it what the sequences were
void Data::new_epoch()
{
	if (busy)
		c.io.abort(busy->seq);
	busy.reset();
	seqs.clear();
	sync = Sync{};
	kept.clear();
	later.clear();
	snaps.clear();
	catching = 0;
}

// every sequence's snapshot, for a node joining (Data::snapshot_ready sends them)
void Data::snapshots_for(int node)
{
	std::set<uint32_t> &w = snaps[node];
	for (auto &[s, sq] : seqs)
		if (sq.has_state && w.insert(s).second)
			c.io.snapshot(s);
	if (w.empty()) {
		snaps.erase(node);
		c.m.snapshots_sent(node);
	}
}

void Data::client_there()
{
	own.client_ok_at = c.now;
}

bool Data::client_gone() const
{
	return c.now - own.client_ok_at > c.beats(CLIENT_BEATS);
}

// ---------------------------------------------------------------- the tables

bool Data::takes_now(const Msg &m) const
{
	switch (m.h.type) {
	case MSG_RESET:
	case MSG_RESTART:
	case MSG_PARTIAL:
	case MSG_RESENT:
	case MSG_RESEND:
	case MSG_SNAPSHOT:
		return true;
	default:
		return false;
	}
}

void Data::immediate(Msg &&m)
{
	switch (m.h.type) {
	case MSG_RESET:
		reset(m);
		return;
	case MSG_RESTART:
		restart_msg(m);
		return;
	case MSG_RESEND:
		resend(m);
		return;
	case MSG_SNAPSHOT:
		snapshot_msg(std::move(m));
		return;
	case MSG_RESENT:
		if (m.h.flags == 1) {
			// a prompt piece's part, not kept by its rank: the step waiting on it cannot be
			// computed; the sequence is computed again from its start
			const auto &w = sync.wait;
			if (w && m.h.seq == w->seq && m.h.round == w->round && m.h.pos == w->pos) {
				c.logf("seat %d: sequence %u, a part of the step at %d is not kept", c.seat(), m.h.seq, m.h.pos);
				c.io.abort(m.h.seq);
				lost_state(m.h.seq);
			}
			return;
		}
		[[fallthrough]];
	case MSG_PARTIAL:
		if (c.is_primary()) {
			keep_part(std::move(m));
			try_sum();
		}
		return;
	default:
		return;
	}
}

// a data message: one for a seat whose primary this node is not, or that only its primary takes,
// goes on to the primary this node knows (pass_on)
void Data::handle(Msg &&m)
{
	const MsgHeader &h = m.h;
	const int seat = c.seat();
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
		if (!mine || !c.is_primary())
			pass_on(m);
		else
			compute_input(m);
		break;
	case MSG_TOKEN:
		if (!c.is_owner())
			pass_on(m);
		else
			token(m);
		break;
	case MSG_END:
		end_msg(m);
		break;
	case MSG_STATE:
		if ((mine && c.m.role.kind == Role::copy) || (c.m.role.kind == Role::joining && h.to == c.m.role.q))
			follow(std::move(m));
		break;
	case MSG_SHUTDOWN:
		shutdown(m);
		break;
	default:
		c.logf("message of type %u from %d not handled", h.type, h.src);
	}
}

// the step being computed is over: what waited for it (sequences to compute again, data messages
// that came meanwhile), until a step is being computed again
void Data::between_steps()
{
	while (!busy && !c.shutting) {
		if (!own.restart.empty()) {
			const uint32_t s = *own.restart.begin();
			own.restart.erase(own.restart.begin());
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

void Data::tick()
{
	if (sync.wait && c.now >= sync.wait->ask_at)
		ask_again();
	watch_inputs();
	if (!busy) {
		watchdog();
		between_steps();
	}
	keepalive();
}

// ---------------------------------------------------------------- sending

// to seat q's primary, and kept: a new primary of q gets the last KEEP_STEPS again
void Data::send_kept(int q, const Msg &m)
{
	if (c.lay.survival()) {
		std::deque<Msg> &dq = kept[{ q, m.h.seq }];
		dq.push_back(m);
		dq.back().h.to = q;
		while (dq.size() > KEEP_STEPS)
			dq.pop_front();
	}
	c.send_seat(q, Msg(m));
}

// a message for a seat this node does not do the work of: on to the seat's primary (the sender's
// view was old: it is told the seat's entry)
void Data::pass_on(const Msg &m)
{
	const int q = m.h.to, p = q >= 0 ? c.m.view.seat[q].primary() : -1;
	if (p >= 0 && p != c.id) {
		Msg again(m);
		again.h.from = -1;
		c.send(p, std::move(again));
	}
	if (m.h.src >= 0 && m.h.src < c.lay.N && m.h.src != c.id && q >= 0)
		c.m.correct(m.h.src, q);
}

// the client's shutdown, through the owner, then along the edges of an end to every node (and the
// idle ones)
void Data::shutdown(Msg &m)
{
	if (m.h.flags == 1) {		// from the client: the owner ends the run
		if (!c.is_owner()) {
			m.h.to = 0;
			pass_on(m);
			return;
		}
		m.h.flags = 0;
	}
	if (c.shutting)
		return;
	if (c.is_primary()) {
		edges(c.msg(MSG_SHUTDOWN));
		if (c.seat() == 0)
			for (int n = 0; n < c.lay.N; n++)
				if (n != c.id && c.m.view.where[n] < 0)
					c.send(n, c.msg(MSG_SHUTDOWN));
	}
	c.shutting = true;
}

// ---------------------------------------------------------------- the steps' results

void Data::done(Done &&d)
{
	if (!busy)
		return;
	const Job j = std::move(*busy);
	busy.reset();
	sync.wait.reset();
	auto it = seqs.find(j.seq);
	if (d.out_of_step)
		out_of_step(j.seq);
	else if (d.left || it == seqs.end() || it->second.round != j.round) {
		// its round is over (a reset came, or it is to be computed again): the step half done,
		// the state is of no use
		if (it != seqs.end())
			forget_seq(j.seq, std::max(it->second.round, j.round + 1));
	} else {
		Seq &s = it->second;
		if (!j.head_only)
			s.n_past = j.pos + j.T;
		s.heard = s.progress_at = c.now;
		if (catching > 0)
			catching--;
		if (c.is_primary()) {	// stepped down meanwhile: the state is there, the outputs are the new primary's
			outputs(j, d);
			to_followers(j, d);
			if (j.step == 0 && !s.todo.empty())
				next_piece(j.seq);
		}
	}
	between_steps();
}

// the compute side found a sequence's state not where the core thought: it goes, and the sequence is
// computed again (a copy: it waits out of step for a snapshot or the end)
void Data::out_of_step(uint32_t seq)
{
	c.logf("seat %d: sequence %u: the state is not where it was thought to be", c.seat(), seq);
	auto it = seqs.find(seq);
	if (it == seqs.end())
		return;
	Seq &s = it->second;
	if (s.has_state) {
		c.io.forget(seq);
		s.has_state = false;
	}
	s.n_past = 0;
	s.has_pending = false;
	s.unsynced = true;
	if (c.is_primary())
		lost_state(seq);
}

// a primary's sequence that cannot go on from its state: computed again from its start
void Data::lost_state(uint32_t seq)
{
	if (c.seat() == 0)
		own.restart.insert(seq);
	else
		c.send_seat(0, seq_msg(MSG_RESTART, seq, 0, 0, 0));
}

// a snapshot made: to the nodes joining that wait for it (with the owner's record for seat 0)
void Data::snapshot_ready(uint32_t seq, int32_t n_past, std::vector<char> &&blob)
{
	auto it = seqs.find(seq);
	for (auto w = snaps.begin(); w != snaps.end();) {
		const int n = w->first;
		if (!w->second.erase(seq)) {
			++w;
			continue;
		}
		Msg sn = seq_msg(MSG_SNAPSHOT, seq, 0, n_past, 0);
		sn.h.to = c.seat();
		std::vector<char> rec;		// seat 0: the record (n_gen, client, prompt, tokens given)
		if (c.seat() == 0 && it != seqs.end()) {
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
		c.send(n, std::move(sn));
		if (w->second.empty()) {
			w = snaps.erase(w);
			c.m.snapshots_sent(n);
		} else
			++w;
	}
}

// this node joining: one sequence's whole state, from the primary of the seat it joins
void Data::snapshot_msg(Msg &&m)
{
	const Role &r = c.m.role;
	if (r.kind != Role::joining || m.h.to != r.q || m.h.src != c.m.joining_from() || m.data.size() < sizeof(int32_t))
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
	c.io.restore(m.h.seq, m.h.pos, std::move(blob));
	s.has_state = true;
	s.n_past = m.h.pos;
	s.unsynced = false;
	s.has_pending = false;
}

// a primary's sequences waiting for their next input too long, or its step for partial sums: the
// seats they come from looked at (the last group's for the owner, the owner for group 0, else
// the seat before; for a sync, the ranks not in)
void Data::watch_inputs()
{
	if (!c.is_primary())
		return;
	const int seat = c.seat();
	const Links &lk = c.lay.links[seat];
	const uint64_t lim = c.beats(WAIT_BEATS);
	if (sync.wait && c.now - sync.wait->since > lim) {
		const int g0 = seat - lk.rank;
		auto it = sync.parts.find(std::make_tuple(sync.wait->seq, sync.wait->pos, sync.wait->sync));
		for (int r = 0; r < lk.P; r++)
			if (r != lk.rank && (it == sync.parts.end() || it->second[r].data.empty()))
				c.m.look(g0 + r);
		sync.wait->since = c.now;
	}
	if (busy)
		return;
	for (auto &[s, sq] : seqs) {
		if (!sq.has_state || !sq.heard || c.now - sq.heard < lim)
			continue;
		if (seat == 0 && !sq.prompt.empty() && client_gone())
			continue;		// waiting for its client, not for a seat
		sq.heard = c.now;
		if (seat == 0) {
			for (int p = 0; p < c.lay.S; p++)
				if (c.lay.links[p].head)
					c.m.look(p);
		} else if (c.lay.group(seat) == 0)
			c.m.look(0);
		else
			c.m.look(seat - c.lay.P);
	}
}
