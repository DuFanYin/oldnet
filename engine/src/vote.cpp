// A seat's next entry, voted on (the design notes, section 5). Generation g + 1 of
// seat q is decided by the voters listed in generation g's entry, by single-decree Paxos: a ballot
// is (attempt, proposer), compared within one generation; phase 1 (PREPARE) gets promises from a
// majority, which also bring back any entry a voter accepted for g + 1 (then that one is proposed,
// not ours); phase 2 (ACCEPT) has a majority accept it; then it is chosen and announced. One value
// per generation: no two versions of an entry, no tie rule, no two nodes fencing each other. A
// node cut off cannot reach a majority of the voters and changes nothing. A new entry may name new
// voters (those declared dead, or silent to the proposer, are replaced): safe, since g + 2 is
// decided by g + 1's voters only, and proposing g + 2 takes knowing the chosen g + 1.
//
// The voter's side is answered by the receiver thread (Node::vote_answer), so a primary deep in a
// step still answers at once; its state (Node::votes) survives a fence. A primary also sends its
// entry to the nodes the seat concerns every AE_BEATS (anti-entropy): a node that missed an
// announcement catches up within a few seconds.
#include <algorithm>
#include <cstring>

#include "node_impl.h"
#include "util.h"

static uint64_t ballot_of(uint32_t attempt, int id)
{
	return ((uint64_t)attempt << 32) | (uint32_t)id;
}

template <typename T> static void put(std::vector<char> &d, const T &v)
{
	d.insert(d.end(), (const char *)&v, (const char *)&v + sizeof(v));
}

// the receiver thread: this node's vote. The answer carries this node's entry of the seat and the
// ballot it promised; a promise also the entry it accepted for that generation, if any.
Msg Node::vote_answer(const Msg &hello)
{
	Msg a = make_msg(MSG_VOTE, 0, 0, id, 0);
	a.h.src = id;
	const int q = hello.h.to;
	const uint32_t gen = hello.h.gen;
	uint64_t b = 0;
	if (hello.data.size() >= sizeof(b))
		memcpy(&b, hello.data.data(), sizeof(b));
	std::lock_guard<std::mutex> g(view_mu);
	a.h.inc = inc;
	if (q < 0 || q >= view.S || hello.data.size() < sizeof(b))
		return a;
	a.data = pack_entry(q, view.seat[q]);
	Vote &v = votes[q];
	if (v.gen < gen && view.seat[q].gen < gen)
		v = Vote{ gen, 0, 0, false, Entry{} };
	bool yes = false;
	if (view.seat[q].gen < gen && v.gen == gen) {
		if (hello.h.step == ROLE_PREPARE && b > v.promised) {
			v.promised = b;
			yes = true;
		} else if (hello.h.step == ROLE_ACCEPT && b >= v.promised) {
			int qq;
			Entry e;
			if (unpack_entry(hello.data.data() + sizeof(b), hello.data.size() - sizeof(b), qq, e) && qq == q &&
			    e.gen == gen) {
				v.promised = b;
				v.acc_ballot = b;
				v.acc = e;
				v.has_acc = true;
				yes = true;
			}
		}
	}
	put(a.data, v.promised);
	const int32_t has = yes && hello.h.step == ROLE_PREPARE && v.has_acc ? 1 : 0;
	put(a.data, has);
	if (has) {
		put(a.data, v.acc_ballot);
		const std::vector<char> e = pack_entry(q, v.acc);
		a.data.insert(a.data.end(), e.begin(), e.end());
	}
	a.h.flags = yes ? 1 : 0;
	a.h.bytes = a.data.size();
	return a;
}

bool Node::change(int q, const std::function<bool(const Entry &base, Entry &ne)> &make, const char *what)
{
	const int timeout = (int)(PROBE_BEATS * plan.beat_ms);
	for (int tries = 0; tries < 3; tries++) {
		const Entry base = view.seat[q];
		Entry ne;
		if (!make(base, ne))
			return false;
		ne.gen = base.gen + 1;
		ne.by = id;
		std::vector<std::pair<int, uint32_t>> gone = base.gone;	// its deaths and the new ones
		std::set<int> avoid;
		for (const auto &x : ne.gone) {
			if (std::find(gone.begin(), gone.end(), x) == gone.end())
				gone.push_back(x);
			avoid.insert(x.first);
		}
		if (gone.size() > GONE_KEPT)
			gone.erase(gone.begin(), gone.end() - GONE_KEPT);
		ne.gone = gone;
		for (int n : base.acc)		// voters silent to this node (past their grace) are replaced
			if (!voter_ok(n))
				avoid.insert(n);
		ne.acc = view.pick_voters(q, base.acc, avoid);
		const std::vector<int> voters = base.acc;
		if (voters.empty())
			return false;
		const int need = (int)voters.size() / 2 + 1;
		std::vector<std::pair<std::string, int>> addrs;
		for (int n : voters)
			addrs.emplace_back(plan.nodes[n].ip, plan.nodes[n].port);
		const uint64_t b = ballot_of(++attempt, id);
		auto ask = [&](Role role, const Entry *e) {
			Msg h = make_msg(MSG_HELLO, 0, role, id, 0);
			h.h.to = q;
			h.h.gen = ne.gen;
			h.h.src = id;
			h.h.inc = inc;
			h.data.assign((const char *)&b, (const char *)&b + sizeof(b));
			if (e) {
				const std::vector<char> pe = pack_entry(q, *e);
				h.data.insert(h.data.end(), pe.begin(), pe.end());
			}
			return probe_many(addrs, h, timeout, need);
		};
		// an answer: the voter's entry (newer: taken in), its promise, what it accepted
		bool behind = false;
		auto read = [&](const Msg &r, bool &has, uint64_t &ab, Entry &ae) {
			has = false;
			if (r.h.type != MSG_VOTE)
				return false;
			int qq;
			Entry theirs;
			size_t used = 0;
			if (!unpack_entry(r.data.data(), r.data.size(), qq, theirs, &used) || qq != q)
				return false;
			if (theirs.gen > view.seat[q].gen) {
				apply_view(q, theirs);
				behind = true;
			}
			if (r.data.size() >= used + sizeof(uint64_t) + sizeof(int32_t)) {
				uint64_t promised;
				int32_t h;
				memcpy(&promised, r.data.data() + used, sizeof(promised));
				memcpy(&h, r.data.data() + used + sizeof(promised), sizeof(h));
				attempt = std::max(attempt, (uint32_t)(promised >> 32));
				const size_t at = used + sizeof(promised) + sizeof(h);
				if (h && r.data.size() >= at + sizeof(ab)) {
					memcpy(&ab, r.data.data() + at, sizeof(ab));
					int q2;
					has = unpack_entry(r.data.data() + at + sizeof(ab), r.data.size() - at - sizeof(ab), q2,
							   ae) && q2 == q && ae.gen == ne.gen;
				}
			}
			return r.h.flags == 1;
		};
		int yes = 0;
		uint64_t best_b = 0;
		Entry best;
		bool any = false;
		for (const Msg &r : ask(ROLE_PREPARE, nullptr)) {
			bool has;
			uint64_t ab = 0;
			Entry ae;
			if (!read(r, has, ab, ae))
				continue;
			yes++;
			if (has && (!any || ab > best_b)) {
				any = true;
				best_b = ab;
				best = ae;
			}
		}
		if (behind || to_fence)
			continue;		// on the newer entry (fenced: make() says no)
		if (yes < need) {
			fprintf(stderr, "node %d: %s, seat %d gen %u: %d of %zu voters promised, no change\n", id, what, q,
				ne.gen, yes, voters.size());
			return false;
		}
		const Entry value = any ? best : ne;
		yes = 0;
		for (const Msg &r : ask(ROLE_ACCEPT, &value)) {
			bool has;
			uint64_t ab;
			Entry ae;
			yes += read(r, has, ab, ae);
		}
		if (to_fence)
			return false;
		if (yes < need) {
			if (!behind)
				fprintf(stderr, "node %d: %s, seat %d gen %u: %d of %zu voters accepted, no change\n", id, what, q,
					ne.gen, yes, voters.size());
			if (behind)
				continue;
			return false;
		}
		announce(q, value, voters);
		if (any && !(value == ne))
			continue;		// another proposer's entry, finished: ours on top of it
		return true;
	}
	return false;
}

// a chosen entry: adopted here, then to the nodes the seat concerns, its old members and voters
void Node::announce(int q, const Entry &e, const std::vector<int> &also)
{
	std::set<int> to(also.begin(), also.end());
	for (int n : view.seat[q].members)
		to.insert(n);
	apply_view(q, e);
	for (int n : view.interest(q, id))
		to.insert(n);
	for (int n : e.acc)
		to.insert(n);
	Msg v = make_msg(MSG_VIEW, 0, 0, 0, 0);
	v.data = pack_entry(q, e);
	for (int n : to)
		if (n != id && !view.dead(n))
			send(n, Msg(v));
}

// the primary, every AE_BEATS: its entry to the nodes its seat concerns, over UDP (a datagram lost
// is sent again next time)
void Node::anti_entropy()
{
	const uint64_t now = now_ns(), beat = (uint64_t)(plan.beat_ms * 1e6);
	if (!is_primary() || beat_tx < 0 || now - last_ae < AE_BEATS * beat)
		return;
	last_ae = now;
	Msg v = make_msg(MSG_VIEW, 0, 0, id, 0);
	v.h.src = id;
	v.h.inc = inc;
	v.data = pack_entry(seat, view.seat[seat]);
	v.h.bytes = v.data.size();
	for (int n : view.interest(seat, id))
		udp_send(beat_tx, plan.nodes[n].ip, plan.nodes[n].port, v);
}
