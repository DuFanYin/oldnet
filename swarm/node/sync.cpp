// Split layers' syncs (docs/compute.md, docs/survival.md): this node's partial sum to its group's
// other primaries, by multicast if they all hang off its access switch, else over TCP; theirs kept
// as they come; a part not in after RESEND_NS asked for again; the parts this node sent, kept for
// those asks (the receiver thread answers them).
#include <unistd.h>

#include <algorithm>
#include <cstring>

#include "model/util.h"
#include "swarm/node/node_impl.h"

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
			// step; the sequence is computed again from its start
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
// and the asker has the sequence computed again
void Node::remember(const Msg &pm, const std::vector<int> &to)
{
	const size_t keep = 6 * (size_t)(m.last - m.first + 1) + 16;	// three decode steps' and more
	if (pm.h.T == 1) {
		sent.add(Msg(pm), keep);
		return;
	}
	Msg stub;
	stub.h = pm.h;
	stub.h.flags = 1;
	stub.data.assign(pm.data.begin(), pm.data.begin() + 2 * sizeof(int32_t));
	for (int n : to)
		stub.data.insert(stub.data.end(), (const char *)&n, (const char *)&n + sizeof(n));
	stub.h.bytes = stub.data.size();
	sent.add(std::move(stub), keep);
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
	if (!sent.find(rq.h.seq, rq.h.pos, sync, rq.h.round, again))
		return;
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
	peers.send(asker, std::move(again), inc);
}

void Node::multicast_part(Msg &&pm)
{
	pm.h.src = id;
	pm.h.inc = inc;
	pm.h.to = seat;		// every seat of the group takes it; `to` is only checked against the group
	mtx->send(std::move(pm));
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
