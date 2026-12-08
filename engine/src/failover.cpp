// What happens when nodes go (the design notes): heartbeats between a seat's
// members and between its primary and its voters; suspicion, local only, and probes (section 6);
// every change of a seat's entry voted on by its voters (vote.cpp, section 5): taking over from a
// dead primary (7.1), dropping a dead copy (7.2), claiming a seat whose members all died from
// storage (7.3), replacing silent voters; a node declared dead and back is fenced and returns as an
// idle node of a new incarnation (7.8); the owner's watchdog starts a sequence again when nothing
// moves (7.7); ends, resets and restarts on along their edges (7.6); and the repairs in the
// background (section 10): copies added from the nodes storing a seat, stored shares copied again,
// a primary moved back to its group's access switch.
#include <fcntl.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <map>

#include "node_impl.h"
#include "util.h"

// ---------------------------------------------------------------- view changes

// e for seat q, adopted if newer (View::adopt), and what follows from it here: a node it newly
// declares dead is gone (this node itself: fenced); this node's own seat changing hands; the nodes
// that sent this seat messages send its new primary the last ones again (7.4)
bool Node::apply_view(int q, const Entry &e)
{
	const Entry before = view.seat[q];
	std::vector<std::pair<int, uint32_t>> newly;	// deaths not known here before
	{
		std::lock_guard<std::mutex> g(view_mu);
		for (const auto &[n, at] : e.gone)
			if (n >= 0 && n < view.N && at > view.dead_inc[n] && at >= view.inc[n])
				newly.emplace_back(n, at);
		if (!view.adopt(q, e))
			return false;
	}
	trace.add(EV_VIEW, 0, 0, (uint32_t)q, e.gen, now_ns());
	fprintf(stderr, "node %d: %s (by %d)\n", id, view.describe(q).c_str(), e.by);
	for (const auto &[n, at] : newly) {
		if (n == id) {
			if (at >= inc)
				fence("the view calls this node dead");
			continue;
		}
		suspect.erase(n);
		closed.erase(n);
		std::lock_guard<std::mutex> g(out_mu);
		gone.insert(n);
	}
	if (to_fence)
		return true;
	if (q == join_seat && e.has(id))
		join_seat = -1;			// joined
	if (q == seat || e.has(id)) {			// this node's seat's voters: their grace starts
		const uint64_t now = now_ns();
		for (int n : e.acc)
			if (std::find(before.acc.begin(), before.acc.end(), n) == before.acc.end() || !voter_since.count(n))
				voter_since[n] = now;
	}
	if (q == seat) {
		if (!e.has(id) && join_seat != q) {	// let go (to join another seat): idle until told
			if (before.primary() == id)
				stop_primary();
			seat = -1;
		} else if (e.primary() == id && before.primary() != id && !e.loading)
			become_primary(e.by == before.primary() && e.by >= 0 && !view.dead(e.by));
		else if (before.primary() == id && e.primary() != id)
			stop_primary();
	}
	update_beats();				// members, voters: who to beat may have changed
	const int np = e.primary();
	if (np != before.primary() && np >= 0 && np != id) {	// its new primary: the last steps sent it
		for (const auto &[key, d] : kept)
			if (key.first == q) {
				auto it = seqs.find(key.second);
				for (const Msg &m2 : d)
					if (it == seqs.end() || m2.h.round == it->second.round) {
						Msg again(m2);
						again.h.from = -1;
						again.h.src = -1;
						send(np, std::move(again));
					}
			}
	}
	for (const auto &[n, at] : newly)
		if (n != id)
			store_repair(n);
	return true;
}

// this node is its seat's primary from now on. handover: its primary gave it the seat between two
// steps (or the start): its last step is applied; else (took over) the step waiting is dropped and
// computed again from what the others send it again (7.1)
void Node::become_primary(bool handover)
{
	standby_rx = false;
	for (auto &[s, sq] : seqs) {
		if (handover && sq.has_pending)
			replay(sq, sq.pending);
		sq.has_pending = false;
	}
	set_multicast(true);
	if (!handover)
		catching = 2;
	trace.add(EV_TAKEOVER, 0, 0, (uint32_t)seat, (uint64_t)-1, now_ns());
	fprintf(stderr, "node %d: primary of seat %d gen %u\n", id, seat, view.seat[seat].gen);
	if (seat == 0 && started) {		// the owner, new: the client says what it has (section 9)
		for (auto &[s, sq] : seqs)
			if (!sq.client_ip.empty()) {
				awaiting.insert(s);
				sq.progress_at = now_ns();
				connect_client(sq);
				std::lock_guard<std::mutex> g(client_mu);
				if (client) {
					Msg here = make_msg(MSG_HERE, s, 0, id, 0);
					here.h.src = id;
					client->send(std::move(here));
				}
			}
	}
}

void Node::stop_primary()
{
	standby_rx = true;
	set_multicast(false);
	fprintf(stderr, "node %d: no longer primary of seat %d\n", id, seat);
}

// ---------------------------------------------------------------- probes and suspicion

std::vector<Msg> Node::probe(const std::vector<int> &nodes, int ask_seat, uint64_t beats)
{
	std::vector<std::pair<std::string, int>> addrs;
	for (int n : nodes)
		addrs.emplace_back(plan.nodes[n].ip, plan.nodes[n].port);
	Msg hello = make_msg(MSG_HELLO, 0, ROLE_PROBE, id, 0);
	hello.h.to = ask_seat;
	hello.h.src = id;
	hello.h.inc = inc;
	std::vector<Msg> got = probe_many(addrs, hello, (int)(beats * plan.beat_ms));
	for (size_t i = 0; i < got.size(); i++)
		if (got[i].h.type == MSG_PONG) {
			absorb(got[i]);
			suspect.erase(nodes[i]);
			closed.erase(nodes[i]);
		}
	return got;
}

// a probe's answer: the entry it carries, adopted if newer
void Node::absorb(const Msg &pong)
{
	const size_t head = sizeof(uint64_t) + sizeof(int32_t);
	int q;
	Entry e;
	if (pong.data.size() > head && unpack_entry(pong.data.data() + head, pong.data.size() - head, q, e) && q >= 0 &&
	    q < view.S)
		apply_view(q, e);
}

// suspected (section 6): its connection closed without a bye, or no heartbeat for SUSPECT_BEATS
// (a node never heard from: only once it had time to start)
bool Node::suspected(int n) const
{
	if (closed.count(n))
		return true;
	const uint64_t now = now_ns(), beat = (uint64_t)(plan.beat_ms * 1e6);
	std::lock_guard<std::mutex> g(beat_mu);
	auto it = last_beat.find(n);
	if (it == last_beat.end())
		return beat_start && now - beat_start > 3 * WAIT_BEATS * beat;
	return now - it->second > SUSPECT_BEATS * beat;
}

// a voter of this node's seat is replaced only if declared dead, or silent and past its grace: a
// voter just named may not know it yet (nor beat), a node may still be loading (section 5)
bool Node::voter_ok(int n) const
{
	if (n == id)
		return true;
	if (view.dead(n))
		return false;
	auto it = voter_since.find(n);
	const uint64_t since = it != voter_since.end() ? it->second : beat_start;
	return now_ns() - since < 3 * WAIT_BEATS * (uint64_t)(plan.beat_ms * 1e6) || !suspected(n);
}

// a node whose connection closed without a bye (or that a waiter says does not answer)
void Node::node_down(int n)
{
	if (n >= 0 && n < view.N && n != id && !view.dead(n))
		closed.insert(n);
}

// ---------------------------------------------------------------- detection

// heartbeats between a seat's members (section 6): a primary drops a copy that does not answer; a
// copy takes over from a primary that does not answer. Tried again every RETRY_BEATS while the
// suspicion lasts (a change that did not pass, a cut that healed meanwhile).
void Node::watch_members()
{
	if (seat < 0 || join_seat == seat || view.seat[seat].loading)
		return;
	const uint64_t now = now_ns(), beat = (uint64_t)(plan.beat_ms * 1e6);
	const Entry e = view.seat[seat];
	const bool prim = e.primary() == id;
	for (int n : e.members) {
		if (n == id || view.dead(n) || (!prim && n != e.primary()))
			continue;
		bool heard;
		uint64_t lb = 0;
		{
			std::lock_guard<std::mutex> g(beat_mu);
			heard = last_beat.count(n);
			if (heard)
				lb = last_beat[n];
		}
		// a member never heard from has not started yet (nodes load at their own pace)
		if (!closed.count(n) && (!heard || now - lb < SUSPECT_BEATS * beat))
			continue;
		if (tried.count(n) && now - tried[n] < RETRY_BEATS * beat)
			continue;
		tried[n] = now;
		if (probe({ n }, seat)[0].h.type == MSG_PONG) {
			std::lock_guard<std::mutex> g(beat_mu);
			last_beat[n] = now_ns();	// only slow
			continue;
		}
		suspect[n] = now_ns();		// after the probe: take_over does not ask it again
		silent_ms = heard ? (now_ns() - lb) / 1e6 : 0;	// for the log: how long it was silent
		if (prim)
			drop_copy(n);
		else
			take_over(seat);
		return;
	}
}

// the primary: its voters silent (no heartbeat): a change that only replaces them (section 5)
void Node::watch_voters()
{
	if (!is_primary() || view.seat[seat].loading)
		return;
	const uint64_t now = now_ns(), beat = (uint64_t)(plan.beat_ms * 1e6);
	const int key = -1 - seat;
	if (tried.count(key) && now - tried[key] < RETRY_BEATS * beat)
		return;
	std::vector<int> silent;
	for (int n : view.seat[seat].acc)
		if (!voter_ok(n) && !view.dead(n))
			silent.push_back(n);
	bool dead_one = false;
	for (int n : view.seat[seat].acc)
		dead_one = dead_one || view.dead(n);
	if (silent.empty() && !dead_one)
		return;
	tried[key] = now;
	// silent ones asked first: one that answers only does not know it is a voter (it missed the
	// announcement): it is told, and kept
	const std::vector<Msg> got = probe(silent, seat);
	bool due = dead_one;
	for (size_t i = 0; i < silent.size(); i++) {
		if (got[i].h.type != MSG_PONG) {
			due = true;
			continue;
		}
		voter_since[silent[i]] = now_ns();
		Msg v = make_msg(MSG_VIEW, 0, 0, 0, 0);
		v.data = pack_entry(seat, view.seat[seat]);
		send(silent[i], std::move(v));
	}
	if (!due)
		return;
	change(seat, [&](const Entry &b, Entry &ne) {
		bool d = false;
		for (int n : b.acc)
			d = d || !voter_ok(n);
		ne = b;
		ne.gone.clear();
		return d && b.primary() == id;
	}, "replacing voters");
}

// a step or a sequence waiting too long on seats: looked into. A seat whose primary does not answer
// but a copy does: the copies are told. A seat whose members all fail to answer is lost (7.3).
void Node::watch_wait(const std::vector<int> &seats)
{
	for (int q : seats) {
		const std::vector<int> mem = view.alive_members(q);
		if (mem.empty() && view.seat[q].members.empty())
			continue;
		const std::vector<Msg> got = probe(mem, q);
		bool alive = false, prim_silent = false;
		const int prim = view.seat[q].primary();
		for (size_t i = 0; i < got.size(); i++) {
			if (mem[i] == prim && got[i].h.type != MSG_PONG)
				prim_silent = true;
			if (got[i].h.type == MSG_PONG) {
				alive = true;
				uint64_t pr;
				memcpy(&pr, got[i].data.data(), sizeof(pr));
				if (now_ns() - waiting_since > STUCK_BEATS * (uint64_t)(plan.beat_ms * 1e6))
					fprintf(stderr, "node %d: waiting on seat %d's node %d, which answers (%llu steps)\n", id, q,
						mem[i], (unsigned long long)pr);
			}
		}
		if (alive && prim_silent) {
			// its primary does not answer, its copies do: they are told (a copy that never had a
			// heartbeat from it does not suspect it by itself), and probe it and take over (7.1)
			Msg d = make_msg(MSG_DOWN, 0, 0, 0, 0);
			const int32_t who = prim;
			d.data.assign((const char *)&who, (const char *)&who + sizeof(who));
			for (size_t i = 0; i < got.size(); i++)
				if (got[i].h.type == MSG_PONG)
					send(mem[i], Msg(d));
		}
		if (alive || view.seat[q].loading)
			continue;
		for (int n : mem)
			suspect[n] = now_ns();
		fprintf(stderr, "node %d: seat %d lost: %s\n", id, q, view.describe(q).c_str());
		Msg lm = make_msg(MSG_LOST, 0, 0, 0, 0);
		const int32_t w[2] = { q, (int32_t)view.seat[q].gen };
		lm.data.assign((const char *)w, (const char *)w + sizeof(w));
		for (int n : view.interest(q, id))	// not to its members: they are the ones silent
			if (!view.seat[q].has(n))
				send(n, Msg(lm));
		lost(q, view.seat[q].gen);
	}
}

// ---------------------------------------------------------------- recovery

// L1 (7.1): this copy takes seat q over from its primary, if it and the members before it do not
// answer
void Node::take_over(int q)
{
	const uint64_t t0 = now_ns();
	const bool ok = change(q, [&](const Entry &b, Entry &ne) {
		if (!b.has(id) || b.primary() == id || b.loading)
			return false;
		std::vector<int> before, ask;
		const uint64_t now = now_ns(), beat = (uint64_t)(plan.beat_ms * 1e6);
		for (int n : b.members) {
			if (n == id)
				break;
			before.push_back(n);
			auto sp = suspect.find(n);	// a probe just failed: not asked again
			if (sp == suspect.end() || now - sp->second > RETRY_BEATS * beat)
				ask.push_back(n);
		}
		for (const Msg &g : probe(ask, q))
			if (g.h.type == MSG_PONG)
				return false;		// alive after all: it goes on
		ne = b;
		ne.members = { id };
		ne.gone.clear();
		for (int n : b.members)
			if (n != id && std::find(before.begin(), before.end(), n) == before.end())
				ne.members.push_back(n);
		for (int n : before)
			ne.gone.emplace_back(n, view.inc[n]);
		return true;
	}, "taking over");
	if (ok)	// the phases of the pause (section 14): detection, then the vote
		fprintf(stderr, "node %d: takes over seat %d: silent %.0f ms, vote %.0f ms\n", id, q, silent_ms,
			(now_ns() - t0) / 1e6);
}

// 7.2: the primary drops a copy that does not answer
void Node::drop_copy(int n)
{
	const int q = seat;
	const uint64_t t0 = now_ns();
	const bool ok = change(q, [&](const Entry &b, Entry &ne) {
		if (!b.has(n) || b.primary() != id)
			return false;
		ne = b;
		ne.members.erase(std::remove(ne.members.begin(), ne.members.end(), n), ne.members.end());
		ne.gone = { { n, view.inc[n] } };
		return true;
	}, "dropping a copy");
	if (ok)
		fprintf(stderr, "node %d: drops copy %d of seat %d: silent %.0f ms, vote %.0f ms\n", id, n, q, silent_ms,
			(now_ns() - t0) / 1e6);
}

// a seat's members all fail to answer (7.3): if this node stores it and may leave its own seat, it
// claims it after its turn among the candidates (the k-th waits k x CLAIM_BEATS)
void Node::lost(int q, uint32_t gen)
{
	if (view.seat[q].gen > gen || (claim_at.count(q) && claim_gen[q] == gen) || !view.stores[id].count(q) ||
	    q == seat)
		return;
	std::vector<int> cand;
	for (int n : view.storers(q)) {
		if (view.seat[q].has(n))
			continue;
		const int p = view.where[n];
		bool ok = p < 0;		// idle
		if (!ok && view.seat[p].primary() != n)
			for (int o : view.seat[p].members)
				ok = ok || (o != n && !view.dead(o));
		if (ok)
			cand.push_back(n);
	}
	auto me = std::find(cand.begin(), cand.end(), id);
	if (me == cand.end())
		return;
	const uint64_t k = me - cand.begin();
	claim_at[q] = now_ns() + k * CLAIM_BEATS * (uint64_t)(plan.beat_ms * 1e6);
	claim_gen[q] = gen;
}

// 7.3: claim seat q (voted on: two candidates at once, one passes), load it from storage, then
// "loaded" (voted on too), and the sequences are computed again
void Node::claim(int q)
{
	const uint32_t gen = claim_gen[q];
	claim_at.erase(q);
	claim_gen.erase(q);
	if (view.seat[q].gen != gen)
		return;			// someone claimed it (or a member came back)
	const int old = seat;
	if (old >= 0 && is_primary())
		return;			// a primary does not leave its seat
	const uint64_t t0 = now_ns();
	const bool ok = change(q, [&](const Entry &b, Entry &ne) {
		if (b.gen != gen || b.has(id))
			return false;
		for (const Msg &g : probe(b.members, q))	// every member asked again (a cut may have healed)
			if (g.h.type == MSG_PONG)
				return false;
		ne = b;
		ne.members = { id };
		ne.loading = true;
		ne.gone.clear();
		for (int n : b.members)
			ne.gone.emplace_back(n, view.inc[n]);
		return true;
	}, "claiming");
	if (!ok)
		return;
	const uint64_t t1 = now_ns();
	if (old >= 0) {			// its old seat lets it go
		Msg lv = make_msg(MSG_LEAVE, 0, 0, 0, 0);
		send_seat(old, std::move(lv));
	}
	join_seat = q;
	load_seat(q);
	join_seat = -1;
	fprintf(stderr, "node %d: claims seat %d (was %s): vote %.0f ms, load %.0f ms\n", id, q,
		old >= 0 ? strf("a copy of seat %d", old).c_str() : "idle", (t1 - t0) / 1e6, (now_ns() - t1) / 1e6);
	loaded_pending = q;
	loaded(q);
}

// a claimed seat loaded: its entry without "loading" (voted on; tried again until it passes)
void Node::loaded(int q)
{
	tried[-1000 - q] = now_ns();
	const bool ok = change(q, [&](const Entry &b, Entry &ne) {
		if (b.primary() != id || !b.loading)
			return false;
		ne = b;
		ne.loading = false;
		ne.gone.clear();
		return true;
	}, "loaded");
	if (!ok)
		return;
	loaded_pending = -1;
	become_primary(false);
	update_beats();
	if (q != 0)		// the sequences' state on q is lost: every one computed again
		send_seat(0, make_msg(MSG_RESTART, 0, 0, 0, 0));
	// q == 0: no record of any sequence here; the client comes with what it has (section 9)
}

// declared dead, or told so: done in the main loop, out of any step (Node::do_fence)
void Node::fence(const char *why)
{
	if (to_fence)
		return;
	to_fence = true;
	fence_why = why;
	if (exch_seq)
		leave_step = true;
}

// 7.8: this incarnation is over: no seat, no sequences; the node comes back idle as the next one
// (its votes kept), and tells the nodes that may want it
void Node::do_fence()
{
	to_fence = false;
	fprintf(stderr, "node %d: fenced: %s; back as incarnation %u, idle\n", id, fence_why.c_str(), inc + 1);
	fflush(stderr);
	if (is_primary())
		stop_primary();
	else
		set_multicast(false);
	for (auto &[s, sq] : seqs)
		if (sq.st && r)
			r->forget(*sq.st);
	seqs.clear();
	parts.clear();
	summed.clear();
	kept.clear();
	later.clear();
	restart.clear();
	held.clear();
	awaiting.clear();
	joining.clear();
	claim_at.clear();
	claim_gen.clear();
	store_wait.clear();
	waiting.clear();
	tried.clear();
	join_seat = -1;
	loaded_pending = -1;
	asked_donor = -1;
	exch_seq = 0;
	leave_step = false;
	{
		std::lock_guard<std::mutex> g(sent_mu);
		sent.clear();
	}
	{
		std::lock_guard<std::mutex> g(client_mu);
		if (client) {
			client->stop();
			client.reset();
		}
	}
	{
		std::lock_guard<std::mutex> g(view_mu);
		inc++;
		view.revive(id, inc);
		view.where[id] = -1;
	}
	seat = -1;
	standby_rx = true;
	update_beats();
	std::set<int> to;
	for (int x : view.stores[id])
		for (int n : view.interest(x, id))
			to.insert(n);
	if (view.seat[0].primary() >= 0)
		to.insert(view.seat[0].primary());
	Msg rv = make_msg(MSG_REVIVE, 0, 0, id, 0);
	for (int n : to)
		if (n != id)
			send(n, Msg(rv));
}

// 7.7: the owner, between steps: a sequence that made no progress for its watchdog time is computed
// again (a lost message, a node gone and nobody noticing: slower, never stuck); the time doubles
// each time, so that a long prompt gets the time it takes
void Node::watchdog()
{
	if (seat != 0 || !is_primary())
		return;
	const uint64_t now = now_ns(), beat = (uint64_t)(plan.beat_ms * 1e6);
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

// ---------------------------------------------------------------- repairs (section 10)

// the primary: a copy short, a node storing the seat asked to join (its seat's primary decides)
void Node::rebalance()
{
	if (!is_primary() || seat < 0 || view.seat[seat].loading)
		return;
	const uint64_t now = now_ns(), beat = (uint64_t)(plan.beat_ms * 1e6);
	if (asked_donor >= 0 && now - asked_at < JOIN_BEATS * beat)
		return;
	if (asked_donor >= 0)
		refused.insert(asked_donor);	// silent: the next one is asked
	asked_donor = -1;
	const int have = (int)view.alive_members(seat).size() + (int)joining.size();
	if (have >= plan.target)
		return;
	std::vector<int> cand;
	for (int n : view.storers(seat))
		if (!view.seat[seat].has(n) && !joining.count(n) && !refused.count(n))
			cand.push_back(n);
	std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return (view.where[a] < 0) > (view.where[b] < 0); });
	if (cand.empty()) {
		refused.clear();	// ask them all again later
		return;
	}
	const int c = cand[0];
	Msg d = make_msg(MSG_DONATE, 0, 0, 0, 0);
	const int32_t w[3] = { seat, have, c };
	d.data.assign((const char *)w, (const char *)w + sizeof(w));
	asked_donor = c;
	asked_at = now;
	if (view.where[c] < 0)
		send(c, std::move(d));
	else
		send_seat(view.where[c], std::move(d));
}

void Node::donate(Msg &msg)
{
	int32_t w[3] = { 0, 0, 0 };
	memcpy(w, msg.data.data(), std::min(msg.data.size(), sizeof(w)));
	const int q = w[0];
	if (msg.h.flags == 1) {			// an answer, to the primary that asked
		if (w[1] < 0) {
			refused.insert(asked_donor);
			asked_donor = -1;
			return;
		}
		Msg j = make_msg(MSG_JOIN, 0, 0, 0, 0);
		const int32_t jw[2] = { q, 1 };
		j.data.assign((const char *)jw, (const char *)jw + sizeof(jw));
		send(w[1], std::move(j));
		return;
	}
	int give = -1;
	if (seat < 0 && join_seat < 0)		// idle: it goes itself
		give = id;
	else if (is_primary() && !view.seat[seat].loading) {	// a copy, if it keeps 2 more than q has
		int d = -1;
		const std::vector<int> mem = view.alive_members(seat);
		if ((int)mem.size() >= w[1] + 2)
			for (int n : mem)
				if (n != id && view.stores[n].count(q))
					d = (n == w[2] || d < 0) ? n : d;
		if (d >= 0 && change(seat, [&](const Entry &b, Entry &ne) {
			    if (!b.has(d) || b.primary() != id || (int)b.members.size() < w[1] + 2)
				    return false;
			    ne = b;
			    ne.members.erase(std::remove(ne.members.begin(), ne.members.end(), d), ne.members.end());
			    ne.gone.clear();
			    return true;
		    }, "donating a copy"))
			give = d;
	}
	Msg a = make_msg(MSG_DONATE, 0, 0, 0, 0);
	a.h.flags = 1;
	const int32_t aw[3] = { q, give, 0 };
	a.data.assign((const char *)aw, (const char *)aw + sizeof(aw));
	send(msg.h.src, std::move(a));
}

// joining a seat (section 10), and its snapshots
void Node::join(Msg &msg)
{
	if (msg.h.type == MSG_SNAPSHOT) {	// the node joining: one sequence's whole state
		if (join_seat < 0)
			return;
		if (msg.h.seq) {
			Seq &s = seq_of(msg.h.seq);
			s.round = msg.h.round;
			State &st = state(msg.h.seq);
			const char *p = msg.data.data();
			int32_t rec_len;
			memcpy(&rec_len, p, sizeof(rec_len));
			st.load(p + sizeof(rec_len) + rec_len, msg.data.size() - sizeof(rec_len) - rec_len);
			if (rec_len > 0) {		// seat 0: the record
				const char *rq = p + sizeof(rec_len);
				int32_t head[4];
				memcpy(head, rq, sizeof(head));
				s.n_gen = head[0];
				s.client_port = head[1];
				s.client_ip.assign(rq + sizeof(head), rq + sizeof(head) + head[2]);
				const int32_t *pr = (const int32_t *)(rq + sizeof(head) + head[2]);
				s.prompt.assign(pr, pr + head[3]);
				const int32_t *o = pr + head[3];
				s.out.assign(o, (const int32_t *)(rq + rec_len));
			}
			s.has_pending = false;
		}
		if (msg.h.T == 1) {
			Msg j = make_msg(MSG_JOIN, 0, 0, 0, 0);
			const int32_t jw[2] = { join_seat, 3 };
			j.data.assign((const char *)jw, (const char *)jw + sizeof(jw));
			send_seat(join_seat, std::move(j));
		}
		return;
	}
	int32_t w[2];
	memcpy(w, msg.data.data(), sizeof(w));
	const int q = w[0];
	if (w[1] == 1) {			// donated: load q, then ask for the snapshots
		if (seat >= 0 && is_primary())
			return;
		join_seat = q;
		load_seat(q);
		standby_rx = true;
		Msg j = make_msg(MSG_JOIN, 0, 0, 0, 0);
		const int32_t jw[2] = { q, 2 };
		j.data.assign((const char *)jw, (const char *)jw + sizeof(jw));
		send_seat(q, std::move(j));
	} else if (w[1] == 2 && is_primary() && q == seat) {
		joining[msg.h.src] = now_ns();
		update_beats();
		snapshot_to(msg.h.src);
	} else if (w[1] == 3 && is_primary() && q == seat && joining.count(msg.h.src)) {
		const int n = msg.h.src;
		joining.erase(n);
		const bool ok = change(seat, [&](const Entry &b, Entry &ne) {
			if (b.primary() != id || view.dead(n))
				return false;
			ne = b;
			if (!ne.has(n))
				ne.members.push_back(n);
			ne.gone.clear();
			return true;
		}, "adding a copy");
		if (ok)
			fprintf(stderr, "node %d: node %d joins seat %d\n", id, n, seat);
		asked_donor = -1;
		refused.clear();
	}
}

// every sequence's whole state to a node joining this seat, between two steps; the steps after it
// follow (to_copies sends them the joining nodes)
void Node::snapshot_to(int n)
{
	std::vector<uint32_t> ss;
	for (auto &[s, sq] : seqs)
		if (sq.st)
			ss.push_back(s);
	if (ss.empty()) {
		Msg sn = make_msg(MSG_SNAPSHOT, 0, 0, 0, 1);
		send(n, std::move(sn));
		return;
	}
	for (size_t i = 0; i < ss.size(); i++) {
		Seq &s = seqs[ss[i]];
		Msg sn = seq_msg(MSG_SNAPSHOT, ss[i], 0, s.st->n_past, i + 1 == ss.size() ? 1 : 0);
		std::vector<char> rec;
		if (seat == 0) {
			const int32_t head[4] = { (int32_t)s.n_gen, s.client_port, (int32_t)s.client_ip.size(),
						  (int32_t)s.prompt.size() };
			rec.assign((const char *)head, (const char *)head + sizeof(head));
			rec.insert(rec.end(), s.client_ip.begin(), s.client_ip.end());
			rec.insert(rec.end(), (const char *)s.prompt.data(), (const char *)(s.prompt.data() + s.prompt.size()));
			rec.insert(rec.end(), (const char *)s.out.data(), (const char *)(s.out.data() + s.out.size()));
		}
		const int32_t rl = (int32_t)rec.size();
		sn.data.assign((const char *)&rl, (const char *)&rl + sizeof(rl));
		sn.data.insert(sn.data.end(), rec.begin(), rec.end());
		std::vector<char> st;
		s.st->save(st);
		sn.data.insert(sn.data.end(), st.begin(), st.end());
		send(n, std::move(sn));
	}
}

// a node died: the seats whose shares it stored may be short of stored copies (section 10)
void Node::store_repair(int dead_node)
{
	if (dead_node >= 0 && dead_node < view.N && view.stores[dead_node].count(seat))
		store_check();
}

// the primary, every repair round: its seat stored on fewer nodes alive than at the start (the
// plan's copies x store, at most the nodes alive): a node with room asked to store one more (its
// answer, then the timed copy, MSG_STORED); asked again until there are enough
void Node::store_check()
{
	if (!failover || plan.store < 2 || seat < 0 || !is_primary() || store_wait.count(seat))
		return;
	int alive = 0;
	for (int n = 0; n < view.N; n++)
		alive += !view.dead(n);
	const int want = std::min(plan.copies * plan.store, alive);
	if ((int)view.storers(seat).size() >= want)
		return;
	int target = -1;
	for (int k = 0; k < view.N && target < 0; k++) {	// from a place of its own: not all to node 0
		const int n = (id + 1 + k) % view.N;
		if (!view.dead(n) && n != id && !view.stores[n].count(seat) && (int)view.stores[n].size() < view.store_cap &&
		    !store_refused.count(n))
			target = n;
	}
	if (target < 0) {
		store_refused.clear();
		return;
	}
	Msg sm = make_msg(MSG_STORE, 0, 0, 0, 0);
	const int32_t w[2] = { seat, 0 };
	sm.data.assign((const char *)w, (const char *)w + sizeof(w));
	store_wait[seat] = now_ns();
	store_asked = target;
	send(target, std::move(sm));
}

void Node::store_msg(Msg &msg)
{
	int32_t w[2];
	memcpy(w, msg.data.data(), sizeof(w));
	const int x = w[0];
	if (msg.h.type == MSG_STORED) {		// node src stores x now
		const int n = msg.h.src;
		if (n >= 0 && n < view.N && x >= 0 && x < view.S)
			view.stores[n].insert(x);
		if (n == id) {			// this node's copy is done: the nodes x concerns are told
			fprintf(stderr, "node %d: stores seat %d's share now\n", id, x);
			Msg st = make_msg(MSG_STORED, 0, 0, 0, 0);
			st.data = msg.data;
			for (int o : view.interest(x, id))
				send(o, Msg(st));
		}
		store_wait.erase(x);
		return;
	}
	if (msg.h.flags == 1) {			// the answer to a store request
		if (!w[1]) {
			store_wait.erase(x);	// asked again, of another node, on the next repair
			store_refused.insert(msg.h.src);
		}
		return;
	}
	const bool yes = (int)view.stores[id].size() < view.store_cap && !view.stores[id].count(x);
	Msg a = make_msg(MSG_STORE, 0, 0, 0, 0);
	a.h.flags = 1;
	const int32_t aw[2] = { x, yes ? 1 : 0 };
	a.data.assign((const char *)aw, (const char *)aw + sizeof(aw));
	send(msg.h.src, std::move(a));
	if (!yes)
		return;
	// the share copied over the network (timed: as big as this node's own share, at netcopy MB/s)
	const double secs = plan.netcopy_mbs > 0 ? m.w.bytes / (plan.netcopy_mbs * 1e6) : 0;
	std::thread([this, x, secs] {
		sleep_ns((uint64_t)(secs * 1e9));
		Msg done = make_msg(MSG_STORED, 0, 0, 0, 0);
		const int32_t dw[2] = { x, 1 };
		done.data.assign((const char *)dw, (const char *)dw + sizeof(dw));
		done.h.src = id;
		inbox.push(std::move(done));
	}).detach();
}

// the primary, between two steps: its group's access switch is the one most of the group's primaries
// hang off (itself counted; a tie goes to the switch of the lowest seat's primary among them, so that
// every primary of the group picks the same); if that is another and a copy of this seat is there,
// the seat goes to that copy (section 10)
void Node::move_back()
{
	if (!is_primary() || view.leaves < 2 || exch_seq || view.seat[seat].loading)
		return;
	auto group_leaf = [&]() {
		std::map<int, int> count, first;	// leaf -> primaries off it, the lowest seat among them
		const int g0 = seat - view.rank(seat);
		for (int p = g0; p < g0 + view.P; p++) {
			const int pp = view.seat[p].primary();
			if (pp < 0)
				continue;
			const int l = view.leaf[pp];
			if (!count[l]++)
				first[l] = p;
		}
		int best = -1;
		for (auto &[l, c] : count)
			if (best < 0 || c > count[best] || (c == count[best] && first[l] < first[best]))
				best = l;
		return best;
	};
	const int best = group_leaf();
	if (best < 0 || best == view.leaf[id])
		return;
	const int q = seat;
	int to = -1;
	const bool ok = change(q, [&](const Entry &b, Entry &ne) {
		if (b.primary() != id || group_leaf() == view.leaf[id])
			return false;
		to = -1;
		for (int n : b.members)
			if (n != id && !view.dead(n) && view.leaf[n] == best) {
				to = n;
				break;
			}
		if (to < 0)
			return false;
		ne = b;
		ne.members = { to };
		for (int o : b.members)
			if (o != to)
				ne.members.push_back(o);
		ne.gone.clear();
		return true;
	}, "moving back");
	if (ok)
		fprintf(stderr, "node %d: seat %d moves to node %d, off its group's access switch %d\n", id, q, to, best);
}

// ---------------------------------------------------------------- heartbeats

// who this node beats: its seat's members (and nodes joining it); as a primary its seat's voters;
// the primaries of the seats it is a voter of
void Node::update_beats()
{
	std::set<int> to;
	if (seat >= 0) {
		for (int n : view.seat[seat].members)
			to.insert(n);
		for (const auto &[n, since] : joining)
			to.insert(n);
		if (is_primary())
			for (int n : view.seat[seat].acc)
				to.insert(n);
	}
	for (int q = 0; q < view.S; q++)
		if (std::find(view.seat[q].acc.begin(), view.seat[q].acc.end(), id) != view.seat[q].acc.end() &&
		    view.seat[q].primary() >= 0)
			to.insert(view.seat[q].primary());
	std::lock_guard<std::mutex> g(beat_mu);
	beat_to.clear();
	for (int n : to)
		if (n != id && !view.dead(n))
			beat_to.push_back({ n, { plan.nodes[n].ip, plan.nodes[n].port } });
	beat_seat = seat;
	beat_gen = seat >= 0 ? view.seat[seat].gen : 0;
	beat_inc = inc;
}

void Node::start_beats()
{
	if (!failover)
		return;
	beat_start = now_ns();
	beating = true;
	beater = std::thread([this] {
		prctl(PR_SET_TIMERSLACK, 1UL);
		uint64_t n = 0;
		while (beating) {
			std::vector<std::pair<int, std::pair<std::string, int>>> to;
			Msg b = make_msg(MSG_BEAT, 0, 0, id, 0);
			b.h.src = id;
			{
				std::lock_guard<std::mutex> g(beat_mu);
				to = beat_to;
				b.h.from = (int32_t)beat_seat;
				b.h.gen = beat_gen;
				b.h.inc = (uint16_t)beat_inc;
			}
			for (const auto &[node, addr] : to)
				udp_send(beat_tx, addr.first, addr.second, b);
			if (++n % KEEPALIVE_BEATS == 0) {	// the owner to its client
				std::lock_guard<std::mutex> g(client_mu);
				if (client && !client->dead) {
					Msg k = make_msg(MSG_KEEPALIVE, 0, 0, id, 0);
					k.h.src = id;
					client->send(std::move(k));
				}
			}
			sleep_ns((uint64_t)(plan.beat_ms * 1e6));
		}
	});
}

void Node::pull(int q, int from)
{
	if (from >= 0 && from < view.N && !view.dead(from))
		probe({ from }, q);
}

// ---------------------------------------------------------------- the tick and control messages

void Node::tick(bool in_step)
{
	if (!failover)
		return;
	const uint64_t now = now_ns(), beat = (uint64_t)(plan.beat_ms * 1e6);
	if (now - last_tick < beat / 2)
		return;
	last_tick = now;
	started = true;
	if (to_fence)
		return;			// the main loop fences first
	while (!want_pull.empty()) {
		const auto [q, n] = *want_pull.begin();
		want_pull.erase(want_pull.begin());
		pull(q, n);
	}
	{
		std::map<int, uint32_t> hg;
		{
			std::lock_guard<std::mutex> g(beat_mu);
			hg = heard_gen;
		}
		for (const auto &[q, gen] : hg)		// a seat's newer entry seen in a heartbeat
			if (q >= 0 && q < view.S && gen > view.seat[q].gen)
				for (int n : view.seat[q].members)
					if (n != id && !view.dead(n)) {
						pull(q, n);
						break;
					}
	}
	watch_members();
	if (in_step) {
		if (!waiting.empty() && now - waiting_since > WAIT_BEATS * beat) {
			watch_wait(waiting);
			waiting_since = now;
		}
		return;
	}
	watch_voters();
	anti_entropy();
	if (loaded_pending >= 0 && now - tried[-1000 - loaded_pending] > RETRY_BEATS * beat)
		loaded(loaded_pending);
	if (is_primary())		// a sequence waiting for its next input too long
		for (auto &[s, sq] : seqs) {
			if (!sq.st || !sq.heard || now - sq.heard < WAIT_BEATS * beat)
				continue;
			sq.heard = now;
			std::vector<int> from;
			if (seat == 0) {
				for (int p = 0; p < view.S; p++)
					if (view.last_group(p))
						from.push_back(p);
			} else if (view.group(seat) == 0)
				from.push_back(0);
			else
				from.push_back(view.up(seat));
			waiting_since = now;
			watch_wait(from);
		}
	watchdog();
	for (auto it = claim_at.begin(); it != claim_at.end();) {
		if (now < it->second) {
			++it;
			continue;
		}
		const int q = it->first;
		++it;
		claim(q);
	}
	for (auto it = joining.begin(); it != joining.end();)
		it = now - it->second > JOIN_BEATS * beat ? joining.erase(it) : std::next(it);
	for (auto it = store_wait.begin(); it != store_wait.end();)
		it = now - it->second > JOIN_BEATS * beat ? store_wait.erase(it) : std::next(it);
	if (now - last_repair > REPAIR_BEATS * beat) {
		last_repair = now;
		rebalance();
		store_check();
		if (now - last_move > REPAIR_BEATS * beat) {
			last_move = now;
			move_back();
		}
	}
}

// failover's messages, whatever the node is doing (also while a step waits for parts): true if msg
// was one of them (or is dropped)
bool Node::control(Msg &msg)
{
	const MsgHeader &h = msg.h;
	if (h.src >= 0 && h.src != id && h.src < view.N) {
		const uint32_t si = h.inc ? h.inc : 1;
		if (si > view.inc[h.src]) {	// back as a new incarnation (7.8)
			{
				std::lock_guard<std::mutex> g(view_mu);
				view.revive(h.src, si);
			}
			update_beats();
			std::lock_guard<std::mutex> g(out_mu);
			gone.erase(h.src);
			no_connect.erase(h.src);
			auto o = out.find(h.src);
			if (o != out.end()) {	// a connection of the old incarnation's time: a new one
				o->second->stop();
				out.erase(o);
			}
		}
		if (si <= view.dead_inc[h.src]) {	// an incarnation declared dead, back: it must stop
			Msg f = make_msg(MSG_FENCE, 0, 0, 0, 0);
			f.h.src = id;
			f.h.inc = inc;
			const int32_t whom = (int32_t)si;
			f.data.assign((const char *)&whom, (const char *)&whom + sizeof(whom));
			// over a connection of its own (it is gone here), made and closed by a thread of its own
			Msg hello = make_msg(MSG_HELLO, 0, ROLE_UPSTREAM, id, 0);
			hello.h.src = id;
			hello.h.inc = inc;
			const NodeSpec &nx = plan.nodes[h.src];
			std::thread([ip = nx.ip, port = nx.port, hello, f]() mutable {
				Sender s;
				s.send(std::move(hello));
				s.send(std::move(f));
				s.start_to(ip, port, 1000, nullptr);
				s.stop();
			}).detach();
			return true;
		}
		closed.erase(h.src);
		suspect.erase(h.src);
		if (h.from >= 0 && h.from < view.S && h.gen > view.seat[h.from].gen)
			want_pull.insert({ h.from, h.src });	// the sender knows a newer entry of its seat
	}
	switch (h.type) {
	case MSG_VIEW: {
		int q;
		Entry e;
		if (unpack_entry(msg.data, q, e) && q >= 0 && q < view.S)
			apply_view(q, e);
		return true;
	}
	case MSG_FENCE: {
		int32_t whom = (int32_t)inc;
		if (msg.data.size() >= sizeof(whom))
			memcpy(&whom, msg.data.data(), sizeof(whom));
		if ((uint32_t)whom >= inc)
			fence("told by another node");
		return true;
	}
	case MSG_DOWN: {
		int32_t who;
		memcpy(&who, msg.data.data(), sizeof(who));
		node_down(who);
		return true;
	}
	case MSG_LOST: {
		int32_t w[2];
		memcpy(w, msg.data.data(), sizeof(w));
		if (w[0] >= 0 && w[0] < view.S)
			lost(w[0], (uint32_t)w[1]);
		return true;
	}
	case MSG_RESET: {
		auto it = seqs.find(h.seq);
		auto e = ended.find(h.seq);
		const bool news = it != seqs.end() ? h.round > it->second.round : (e == ended.end() || h.round > e->second);
		if (!news)
			return true;
		if (exch_seq == h.seq && it != seqs.end()) {
			leave_step = true;	// forgotten when the step is left (Node::step)
			it->second.round = h.round;
		} else
			admit(msg);		// the older rounds forgotten
		if (is_primary())
			edges(msg);
		return true;
	}
	case MSG_RESTART:
		if (seat != 0 || !is_primary()) {
			msg.h.to = 0;
			pass_on(msg);
			return true;
		}
		for (auto &[s, sq] : seqs)
			if (!sq.prompt.empty() && (h.seq == 0 || (s == h.seq && sq.round == h.round)))
				restart.insert(s);
		if (exch_seq && restart.count(exch_seq))
			leave_step = true;
		return true;
	case MSG_LEAVE:
		if (exch_seq) {			// changes between steps
			later.push_back(std::move(msg));
			return true;
		}
		if (is_primary() && view.seat[seat].has(h.src)) {
			const int n = h.src;
			change(seat, [&](const Entry &b, Entry &ne) {
				if (!b.has(n) || b.primary() != id)
					return false;
				ne = b;
				ne.members.erase(std::remove(ne.members.begin(), ne.members.end(), n), ne.members.end());
				ne.gone.clear();
				return true;
			}, "letting a member go");
		}
		return true;
	case MSG_DONATE:
		if (exch_seq) {
			later.push_back(std::move(msg));
			return true;
		}
		donate(msg);
		return true;
	case MSG_JOIN:
		if (exch_seq) {			// snapshots are taken between steps
			later.push_back(std::move(msg));
			return true;
		}
		join(msg);
		return true;
	case MSG_STORE:
	case MSG_STORED:
		store_msg(msg);
		return true;
	case MSG_BEAT:
	case MSG_KEEPALIVE:
	case MSG_HERE:
	case MSG_RESEND:		// answered by the receiver thread; here only for the checks above
	case MSG_REVIVE:		// the checks above took it in
		return true;
	default:
		return false;
	}
}
