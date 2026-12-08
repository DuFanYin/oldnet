// Detection and recovery (docs/survival.md): heartbeats between a seat's members and between its
// primary and its voters; suspicion, local only, and probes; a copy taking over from a dead primary
// (L1), a primary dropping a dead copy, a node storing a seat claiming it when its members all died
// (L2); a node declared dead and back is fenced and returns idle as a new incarnation.
#include <algorithm>
#include <cstring>
#include <thread>

#include "model/util.h"
#include "swarm/node/node_impl.h"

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
	std::vector<std::pair<int, Addr>> aim;
	for (int n : to)
		if (n != id && !view.dead(n))
			aim.push_back({ n, { plan.nodes[n].ip, plan.nodes[n].port } });
	beats.aim(std::move(aim), seat, seat >= 0 ? view.seat[seat].gen : 0, inc);
}

// suspected: its connection closed without a bye, or no heartbeat for SUSPECT_BEATS
// (a node never heard from: only once it had time to start)
bool Node::suspected(int n) const
{
	if (closed.count(n))
		return true;
	const uint64_t now = now_ns(), beat = beat_ns();
	uint64_t at;
	if (!beats.last(n, at))
		return beats.since() && now - beats.since() > 3 * WAIT_BEATS * beat;
	return now - at > SUSPECT_BEATS * beat;
}

// a voter of this node's seat is replaced only if declared dead, or silent and past its grace: a
// voter just named may not know it yet (nor beat), a node may still be loading
bool Node::voter_ok(int n) const
{
	if (n == id)
		return true;
	if (view.dead(n))
		return false;
	auto it = voter_since.find(n);
	const uint64_t since = it != voter_since.end() ? it->second : beats.since();
	return now_ns() - since < 3 * WAIT_BEATS * beat_ns() || !suspected(n);
}

// a node whose connection closed without a bye (or that a waiter says does not answer)
void Node::node_down(int n)
{
	if (n >= 0 && n < view.N && n != id && !view.dead(n))
		closed.insert(n);
}

// probes, the answers by index (type 0: none): a node that answers is not suspected any more; the
// entry it carries of ask_seat is adopted if newer
std::vector<Msg> Node::probe(const std::vector<int> &nodes, int ask_seat, uint64_t wait_beats)
{
	std::vector<std::pair<std::string, int>> addrs;
	for (int n : nodes)
		addrs.emplace_back(plan.nodes[n].ip, plan.nodes[n].port);
	Msg hello = make_msg(MSG_HELLO, 0, ROLE_PROBE, id, 0);
	hello.h.to = ask_seat;
	hello.h.src = id;
	hello.h.inc = inc;
	std::vector<Msg> got = probe_many(addrs, hello, (int)(wait_beats * plan.beat_ms));
	for (size_t i = 0; i < got.size(); i++)
		if (got[i].h.type == MSG_PONG) {
			absorb(got[i]);
			suspect.erase(nodes[i]);
			closed.erase(nodes[i]);
		}
	return got;
}

// the receiver thread: a probe's answer: this node is there, its progress (steps done), its seat,
// and its entry of the seat asked for (hello.h.to), if any
Msg Node::probe_answer(const Msg &hello)
{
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
	return pong;
}

// every message's sender, first (Node::control): back as a new incarnation, it is alive again (and
// sent to on a new connection); an incarnation declared dead, back, is told to stop (MSG_FENCE) and
// its message dropped (false); any other word from it lifts a suspicion; a sender that knows a newer
// entry of its own seat is asked for it
bool Node::incarnation(const Msg &msg)
{
	const MsgHeader &h = msg.h;
	if (h.src < 0 || h.src == id || h.src >= view.N)
		return true;
	const uint32_t si = h.inc ? h.inc : 1;
	if (si > view.inc[h.src]) {
		{
			std::lock_guard<std::mutex> g(view_mu);
			view.revive(h.src, si);
		}
		update_beats();
		peers.back(h.src);
	}
	if (si <= view.dead_inc[h.src]) {
		Msg f = make_msg(MSG_FENCE, 0, 0, 0, 0);
		f.h.src = id;
		f.h.inc = inc;
		const int32_t whom = (int32_t)si;
		f.data.assign((const char *)&whom, (const char *)&whom + sizeof(whom));
		// over a connection of its own (it is gone to Peers), made and closed by a thread of its own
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
		return false;
	}
	closed.erase(h.src);
	suspect.erase(h.src);
	if (h.from >= 0 && h.from < view.S && h.gen > view.seat[h.from].gen)
		want_pull.insert({ h.from, h.src });
	return true;
}

// heartbeats between a seat's members: a primary drops a copy that does not answer; a
// copy takes over from a primary that does not answer. Tried again every RETRY_BEATS while the
// suspicion lasts (a change that did not pass, a cut that healed meanwhile).
void Node::watch_members()
{
	if (seat < 0 || join_seat == seat || view.seat[seat].loading)
		return;
	const uint64_t now = now_ns(), beat = beat_ns();
	const Entry e = view.seat[seat];
	const bool prim = e.primary() == id;
	for (int n : e.members) {
		if (n == id || view.dead(n) || (!prim && n != e.primary()))
			continue;
		uint64_t lb = 0;
		const bool heard = beats.last(n, lb);
		// a member never heard from has not started yet (nodes load at their own pace)
		if (!closed.count(n) && (!heard || now - lb < SUSPECT_BEATS * beat))
			continue;
		if (tried.count(n) && now - tried[n] < RETRY_BEATS * beat)
			continue;
		tried[n] = now;
		if (probe({ n }, seat)[0].h.type == MSG_PONG) {
			beats.touch(n);		// only slow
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

// the primary: its voters silent (no heartbeat): a change that only replaces them
void Node::watch_voters()
{
	if (!is_primary() || view.seat[seat].loading)
		return;
	const uint64_t now = now_ns(), beat = beat_ns();
	if (voters_tried.count(seat) && now - voters_tried[seat] < RETRY_BEATS * beat)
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
	voters_tried[seat] = now;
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

// a primary's sequences waiting for their next input too long: the seats it comes from looked into
// (the last group's for the owner, the owner for group 0, else the group before)
void Node::watch_inputs()
{
	if (!is_primary())
		return;
	const uint64_t now = now_ns();
	for (auto &[s, sq] : seqs) {
		if (!sq.st || !sq.heard || now - sq.heard < WAIT_BEATS * beat_ns())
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
}

// a step or a sequence waiting too long on seats: looked into. A seat whose primary does not answer
// but a copy does: the copies are told. A seat whose members all fail to answer is lost.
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
				if (now_ns() - waiting_since > STUCK_BEATS * beat_ns())
					fprintf(stderr, "node %d: waiting on seat %d's node %d, which answers (%llu steps)\n", id, q,
						mem[i], (unsigned long long)pr);
			}
		}
		if (alive && prim_silent) {
			// its primary does not answer, its copies do: they are told (a copy that never had a
			// heartbeat from it does not suspect it by itself), and probe it and take over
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

// L1: this copy takes seat q over from its primary, if it and the members before it do not
// answer
void Node::take_over(int q)
{
	const uint64_t t0 = now_ns();
	const bool ok = change(q, [&](const Entry &b, Entry &ne) {
		if (!b.has(id) || b.primary() == id || b.loading)
			return false;
		std::vector<int> before, ask;
		const uint64_t now = now_ns(), beat = beat_ns();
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
	if (ok)	// the phases of the pause: detection, then the vote
		fprintf(stderr, "node %d: takes over seat %d: silent %.0f ms, vote %.0f ms\n", id, q, silent_ms,
			(now_ns() - t0) / 1e6);
}

// the primary drops a copy that does not answer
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

// a seat's members all fail to answer: if this node stores it and may leave its own seat, it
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
	claim_at[q] = now_ns() + k * CLAIM_BEATS * beat_ns();
	claim_gen[q] = gen;
}

// claim seat q (voted on: two candidates at once, one passes), load it from storage, then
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
	loaded_tried = now_ns();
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
	// q == 0: no record of any sequence here; the client comes with what it has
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

// this incarnation is over: no seat, no sequences; the node comes back idle as the next one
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
	voters_tried.clear();
	loaded_tried = 0;
	join_seat = -1;
	promised = -1;
	loaded_pending = -1;
	asked_donor = -1;
	exch_seq = 0;
	leave_step = false;
	sent.clear();
	client.stop();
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
