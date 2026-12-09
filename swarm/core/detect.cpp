// Detection (the design notes, section 2.2-3): heartbeats between a seat's members, probes
// (direct, and through witnesses: nodes asked to probe from where they are), and who is checked when.
// Suspicion is local only: it is no fact in the view. A member is taken for gone only when a direct
// probe goes unanswered and at least one witness that this node can reach cannot reach it either,
// and no witness can: a node cut off from everything hears no witness and changes nothing.
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

// every beat, to the other members of this node's seat: its seat and entry (gen, by), so that a
// member behind pulls the newer one
void Core::beat()
{
	if (seat < 0)
		return;
	const Entry &e = view.seat[seat];
	for (int n : e.members) {
		if (n == id)
			continue;
		Msg b = msg(MSG_BEAT);
		const int32_t w[3] = { seat, (int32_t)e.gen, e.by };
		b.data.assign((const char *)w, (const char *)w + sizeof(w));
		b.h.bytes = b.data.size();
		io.datagram(n, std::move(b));
	}
}

// anything from a node: it is there (as the incarnation it says); a seat's newer entry it shows
// (a heartbeat's, a message's sender seat) is asked for
void Core::heard_from(const Msg &m)
{
	const int n = m.h.src;
	if (n < 0 || n >= lay.N || n == id)
		return;
	heard[n] = now;
	const uint32_t i = m.h.inc ? m.h.inc : 1;
	if (i > incs[n])
		incs[n] = i;
	if (m.h.type == MSG_BEAT && m.data.size() >= 3 * sizeof(int32_t)) {
		int32_t w[3];
		memcpy(w, m.data.data(), sizeof(w));
		if (w[0] >= 0 && w[0] < view.S) {
			Entry e;
			e.gen = (uint32_t)w[1];
			e.by = w[2];
			if (e.newer_than(view.seat[w[0]]))
				want_pull.insert({ w[0], n });
		}
	} else if (m.h.from >= 0 && m.h.from < view.S && m.h.gen > view.seat[m.h.from].gen)
		want_pull.insert({ m.h.from, n });
}

bool Core::suspected(int n) const
{
	auto it = heard.find(n);
	if (it == heard.end())
		return now - started > START_GRACE_BEATS * lay.beat_ns();
	return now - it->second > SUSPECT_BEATS * lay.beat_ns();
}

// a probe; its answer (MSG_PING_ACK) carries the entry of ask_seat (-1: none)
uint32_t Core::ping(int target, int ask_seat)
{
	const uint32_t k = ++nonce;
	pings[k] = Ping{ target, now + PROBE_BEATS * lay.beat_ns(), false };
	Msg p = msg(MSG_PING);
	p.h.seq = k;
	p.h.to = ask_seat;
	send(target, std::move(p));
	return k;
}

void Core::ping_ack(const Msg &m)
{
	const size_t head = sizeof(int32_t) + sizeof(uint64_t);
	int q;
	Entry e;
	if (m.data.size() > head && unpack_entry(m.data.data() + head, m.data.size() - head, q, e))
		apply_view(q, e);
	auto it = pings.find(m.h.seq);
	if (it != pings.end() && it->second.target == m.h.src)
		it->second.acked = true;
	for (auto w = witnessing.begin(); w != witnessing.end(); ++w)	// probed for another node: it is there
		if (w->first == m.h.seq && w->second.target == m.h.src) {
			Msg a = msg(MSG_PING_REQ_ACK);
			a.h.seq = w->second.asker_nonce;
			const int32_t r[2] = { w->second.target, 1 };
			a.data.assign((const char *)r, (const char *)r + sizeof(r));
			send(w->second.asker, std::move(a));
			witnessing.erase(w);
			break;
		}
}

// asked to probe a node from here
void Core::ping_req(const Msg &m)
{
	int32_t target;
	if (m.data.size() < sizeof(target) || m.h.src < 0 || m.h.src >= lay.N)
		return;
	memcpy(&target, m.data.data(), sizeof(target));
	if (target < 0 || target >= lay.N || target == id)
		return;
	const uint32_t k = ping(target, -1);
	witnessing[k] = Witness{ m.h.src, m.h.seq, target, now + PROBE_BEATS * lay.beat_ns() };
}

void Core::ping_req_ack(const Msg &m)
{
	int32_t r[2];
	if (m.data.size() < sizeof(r))
		return;
	memcpy(r, m.data.data(), sizeof(r));
	auto it = checks.find(r[0]);
	if (it == checks.end())
		return;
	auto a = it->second.asked.find(m.h.seq);
	if (a == it->second.asked.end())
		return;
	if (r[1])
		it->second.said_there++;
	else
		it->second.gone_leaves.insert(lay.leaf[a->second]);
	it->second.asked.erase(a);
}

// the nodes seat q's entry concerns: the members of the seats that send to it or get from it (its
// group, the seats before and after, the owner's seat for group 0 and the head), and the nodes
// storing it
std::vector<int> Core::interest(int q) const
{
	std::set<int> seats;
	const int g0 = q - q % lay.P;
	for (int p = g0; p < g0 + lay.P; p++)
		seats.insert(p);
	if (q - lay.P >= 0)
		seats.insert(q - lay.P);
	if (q + lay.P < lay.S)
		seats.insert(q + lay.P);
	if (lay.group(q) == 0 || lay.last_group(q))
		seats.insert(0);
	if (q == 0)
		for (int p = 0; p < lay.S; p++)
			if (lay.group(p) == 0 || lay.last_group(p))
				seats.insert(p);
	std::set<int> out;
	for (int p : seats)
		for (int n : view.seat[p].members)
			out.insert(n);
	for (int n = 0; n < lay.N; n++)
		if (view.stores[n].count(q))
			out.insert(n);
	out.erase(id);
	return std::vector<int>(out.begin(), out.end());
}

// witnesses for a probe of target: nodes off the target's access switch, each on a switch of its own,
// picked at random (others next time); with one switch only (a star), nodes on it
std::vector<int> Core::witnesses(int target)
{
	std::map<int, std::vector<int>> by_leaf;
	for (int n = 0; n < lay.N; n++)
		if (n != target && n != id && (lay.leaf[n] != lay.leaf[target] || leaves() == 1))
			by_leaf[lay.leaf[n]].push_back(n);
	std::vector<std::vector<int>> pools;
	for (auto &[l, v] : by_leaf)
		pools.push_back(std::move(v));
	auto draw = [&](size_t k) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL + (uint64_t)id;
		return (size_t)((rng >> 33) % k);
	};
	std::vector<int> out;
	if (leaves() == 1) {
		std::vector<int> &p = pools.empty() ? out : pools[0];
		for (int i = 0; i < WITNESSES && !p.empty() && &p != &out; i++) {
			const size_t j = draw(p.size());
			out.push_back(p[j]);
			p.erase(p.begin() + j);
		}
		return out;
	}
	for (int i = 0; i < WITNESSES && !pools.empty(); i++) {
		const size_t l = draw(pools.size());
		out.push_back(pools[l][draw(pools[l].size())]);
		pools.erase(pools.begin() + l);
	}
	return out;
}

int Core::leaves() const
{
	int m = 0;
	for (int l : lay.leaf)
		m = std::max(m, l);
	return m + 1;
}

// the members this node watches: a copy its primary, a primary its copies (later: dropping a copy
// is not urgent). A silent one is checked: probed, then through witnesses.
void Core::watch_members()
{
	if (seat < 0 || loading >= 0 || view.seat[seat].loading)
		return;
	const Entry &e = view.seat[seat];
	const bool prim = e.primary() == id;
	for (int n : e.members) {
		if (n == id || (!prim && n != e.primary()) || checks.count(n))
			continue;
		auto h = heard.find(n);
		const uint64_t quiet = h == heard.end() ? now - started : now - h->second;
		const uint64_t after = (prim ? DROP_BEATS : SUSPECT_BEATS) * lay.beat_ns();
		if (quiet <= after || (h == heard.end() && quiet <= START_GRACE_BEATS * lay.beat_ns()))
			continue;
		auto nc = next_check.find(n);
		if (nc != next_check.end() && now < nc->second)
			continue;
		check(n);
	}
}

void Core::check(int target)
{
	Check c;
	c.direct = ping(target, seat);
	c.deadline = now + PROBE_BEATS * lay.beat_ns();
	checks[target] = c;
}

// checks whose time is up: a direct probe unanswered goes to witnesses; the witnesses' answers decide
void Core::checks_due()
{
	for (auto it = checks.begin(); it != checks.end();) {
		const int n = it->first;
		Check &c = it->second;
		auto p = pings.find(c.direct);
		const bool acked = p != pings.end() && p->second.acked;
		if (c.phase == 1 && acked) {		// there after all (only slow)
			next_check.erase(n);
			backoff.erase(n);
			it = checks.erase(it);
			continue;
		}
		if (c.phase == 1 && now >= c.deadline) {
			c.phase = 2;
			for (int w : witnesses(n)) {
				Msg rq = msg(MSG_PING_REQ);
				rq.h.seq = ++nonce;
				const int32_t t = n;
				rq.data.assign((const char *)&t, (const char *)&t + sizeof(t));
				c.asked[rq.h.seq] = w;
				send(w, std::move(rq));
			}
			c.deadline = now + 2 * PROBE_BEATS * lay.beat_ns();
			++it;
			continue;
		}
		if (c.phase == 2 && !acked && c.said_there == 0 && !c.asked.empty() && now < c.deadline) {
			++it;
			continue;
		}
		if (c.phase != 2) {
			++it;
			continue;
		}
		// settled: gone only if witnesses on enough access switches say so and none says otherwise
		const int need = std::min(GONE_LEAVES, std::max(1, leaves() - 1));
		const bool gone = !acked && c.said_there == 0 && (int)c.gone_leaves.size() >= need;
		const int b = backoff[n]++;
		next_check[n] = now + (RETRY_BEATS << std::min(b, 6)) * lay.beat_ns();
		const bool there = acked || c.said_there > 0;
		verdicts[n] = Verdict{ gone ? 1 : there ? 0 : -1, now };
		const size_t on = c.gone_leaves.size();
		it = checks.erase(it);
		if (!gone) {
			if (there)
				logf("node %d is there (%s)", n, acked ? "answered" : "a witness reaches it");
			else
				logf("node %d does not answer; witnesses on %zu switch(es) cannot reach it either: nothing "
				     "changed", n, on);
			continue;
		}
		if (seat < 0 || !view.seat[seat].has(n) || loading >= 0)
			continue;			// (a check for a claim: claims_due reads the verdict)
		if (view.seat[seat].primary() == n)
			take_over();
		else if (is_primary())
			drop_copy(n);
	}
	for (auto it = pings.begin(); it != pings.end();)
		it = now > it->second.deadline + 10 * lay.beat_ns() ? pings.erase(it) : std::next(it);
	for (auto it = witnessing.begin(); it != witnessing.end();) {	// probed for another: no answer
		if (now < it->second.deadline) {
			++it;
			continue;
		}
		Msg a = msg(MSG_PING_REQ_ACK);
		a.h.seq = it->second.asker_nonce;
		const int32_t r[2] = { it->second.target, 0 };
		a.data.assign((const char *)r, (const char *)r + sizeof(r));
		send(it->second.asker, std::move(a));
		it = witnessing.erase(it);
	}
}

// a primary's sequences waiting for their next input too long, or its step for partial sums: the
// seats they come from looked into (the last group's for the owner, the owner for group 0, else
// the seat before; for a sync, the ranks not in)
void Core::watch_inputs()
{
	if (!is_primary())
		return;
	const uint64_t lim = WAIT_BEATS * lay.beat_ns();
	if (wait && now - wait->since > lim) {
		const int g0 = seat - lk.rank;
		auto it = parts.find(std::make_tuple(wait->seq, wait->pos, wait->sync));
		for (int r = 0; r < lk.P; r++)
			if (r != lk.rank && (it == parts.end() || it->second[r].data.empty()))
				look_into(g0 + r);
		wait->since = now;
	}
	if (busy)
		return;
	for (auto &[s, sq] : seqs) {
		if (!sq.has_state || !sq.heard || now - sq.heard < lim)
			continue;
		if (seat == 0 && !sq.prompt.empty() && now - client_ok_at > CLIENT_BEATS * lay.beat_ns())
			continue;		// waiting for its client, not for a seat
		sq.heard = now;
		if (seat == 0) {
			for (int p = 0; p < lay.S; p++)
				if (lay.links[p].head)
					look_into(p);
		} else if (lay.group(seat) == 0)
			look_into(0);
		else
			look_into(seat - lay.P);
	}
}

// seat q waited on: which of its members answer?
void Core::look_into(int q)
{
	if (q < 0 || q >= lay.S || q == seat || seat_checks.count(q))
		return;
	SeatCheck c;
	for (int n : view.seat[q].members)
		if (n != id)
			c.asked[ping(n, q)] = n;
	c.deadline = now + PROBE_BEATS * lay.beat_ns();
	seat_checks[q] = c;
}

// seats looked into: a primary that does not answer while a copy does: the copies are told (they
// check it themselves); none answering: the seat is lost, the nodes storing it are told
void Core::seat_checks_due()
{
	for (auto it = seat_checks.begin(); it != seat_checks.end();) {
		if (now < it->second.deadline) {
			++it;
			continue;
		}
		const int q = it->first;
		const Entry &e = view.seat[q];
		std::vector<int> there;
		bool prim = false;
		for (const auto &[k, n] : it->second.asked) {
			auto p = pings.find(k);
			if (p != pings.end() && p->second.acked) {
				there.push_back(n);
				prim = prim || n == e.primary();
			}
		}
		it = seat_checks.erase(it);
		if (e.loading)
			continue;
		if (!there.empty()) {
			if (!prim) {
				Msg d = msg(MSG_DOWN);
				const int32_t who = e.primary();
				d.data.assign((const char *)&who, (const char *)&who + sizeof(who));
				for (int n : there)
					send(n, Msg(d));
			}
			continue;
		}
		logf("%s does not answer: lost", view.describe(q).c_str());
		Msg lm = msg(MSG_LOST);
		const int32_t w[2] = { q, (int32_t)e.gen };
		lm.data.assign((const char *)w, (const char *)w + sizeof(w));
		for (int n : view.storers(q))
			if (n != id && !e.has(n))
				send(n, Msg(lm));
		lost(q, e.gen);
	}
}

// the primary, every AE_BEATS: its entry to the nodes its seat concerns, as datagrams (one lost is
// sent again next time); and the entries of the seats it sends to asked for from two of the nodes
// storing each (the layout's: every node knows them, every change is told them), so that two nodes
// whose views of each other's seats are both old still find each other
void Core::anti_entropy()
{
	if (!is_primary() || now - last_ae < AE_BEATS * lay.beat_ns())
		return;
	last_ae = now;
	Msg v = msg(MSG_VIEW);
	v.data = pack_entry(seat, view.seat[seat]);
	v.h.bytes = v.data.size();
	for (int n : interest(seat))
		io.datagram(n, Msg(v));
	std::set<int> to;
	const int g0 = seat - lk.rank;
	for (int p = g0; p < g0 + lk.P; p++)
		to.insert(p);
	if (lk.next >= 0)
		to.insert(lk.next);
	for (int h : lk.heads)
		to.insert(h);
	if (lk.head || lay.group(seat) == 0)
		to.insert(0);
	to.erase(seat);
	for (int q : to) {
		const std::vector<int> st = view.storers(q);
		for (int i = 0; i < 2 && !st.empty(); i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL + (uint64_t)id;
			const int n = st[(rng >> 33) % st.size()];
			if (n != id) {
				Msg p = msg(MSG_PING);
				p.h.seq = 0;		// no answer awaited: only the entry it carries
				p.h.to = q;
				send(n, std::move(p));
			}
		}
	}
}

// newer entries seen in heartbeats and messages: asked for (a probe carries the entry back)
void Core::pulls()
{
	int k = 0;
	while (!want_pull.empty() && k++ < 8) {
		const auto [q, n] = *want_pull.begin();
		want_pull.erase(want_pull.begin());
		ping(n, q);
	}
}
