// Repairs in the background (docs/survival.md): a seat short of hot copies gets one from the nodes
// storing it (donated by another seat, or an idle node: it loads the share, takes every sequence's
// snapshot, follows, and is added); a seat stored on fewer nodes than at the start gets copied to
// one more; a primary off its group's access switch hands the seat to a copy on it.
#include <algorithm>
#include <cstring>
#include <map>
#include <thread>

#include "model/util.h"
#include "swarm/node/node_impl.h"

// the primary: a copy short, a node storing the seat asked to join (its seat's primary decides)
void Node::rebalance()
{
	if (!is_primary() || seat < 0 || view.seat[seat].loading)
		return;
	const uint64_t now = now_ns(), beat = beat_ns();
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
	const uint64_t now = now_ns();
	if (seat < 0 && join_seat < 0 && (promised < 0 || now - promised_at > JOIN_BEATS * beat_ns())) {
		give = id;			// idle: it goes itself, to one seat at a time
		promised = q;
		promised_at = now;
	}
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

// joining a seat, and its snapshots
void Node::join(Msg &msg)
{
	if (msg.h.type == MSG_SNAPSHOT) {	// the node joining: one sequence's whole state
		if (join_seat < 0 || msg.h.from != join_seat)
			return;			// not the seat this node joins (it gave that one up)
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
		if ((seat >= 0 && is_primary()) || join_seat >= 0 || (seat < 0 && promised >= 0 && promised != q))
			return;			// a primary, joining already, or promised to another seat
		promised = -1;
		join_seat = q;
		load_seat(q);
		join_since = now_ns();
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

// a node joining a seat that is not added within JOIN_BEATS of loading it (its primary changed, the
// joining timed out there, a message was lost) gives it up: idle again, to be asked again
void Node::join_timeout()
{
	if (join_seat < 0 || join_seat != seat || view.seat[seat].has(id) ||
	    now_ns() - join_since < JOIN_BEATS * beat_ns())
		return;
	fprintf(stderr, "node %d: not added to seat %d: gives up joining, idle\n", id, seat);
	for (auto &[s, sq] : seqs)
		if (sq.st && r)
			r->forget(*sq.st);
	seqs.clear();
	join_seat = -1;
	seat = -1;
	standby_rx = true;
	update_beats();
}

// a member that claimed another seat lets this one go: its primary drops it (not a death)
void Node::leave(const Msg &msg)
{
	const int n = msg.h.src;
	if (!is_primary() || !view.seat[seat].has(n))
		return;
	change(seat, [&](const Entry &b, Entry &ne) {
		if (!b.has(n) || b.primary() != id)
			return false;
		ne = b;
		ne.members.erase(std::remove(ne.members.begin(), ne.members.end(), n), ne.members.end());
		ne.gone.clear();
		return true;
	}, "letting a member go");
}

// a node died: the seats whose shares it stored may be short of stored copies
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
	if (!survival || plan.store < 2 || seat < 0 || !is_primary() || store_wait.count(seat))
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
// the seat goes to that copy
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
