// Repairs (the design notes, section 2.8): a seat short of hot copies gets one. Its primary
// asks an idle node, those storing the seat first, else one that copies the share from the primary
// (MSG_JOIN phase 1); the node agrees at once (phase 0: a node that does not is skipped soon), reads
// the share unless it is in memory already, and says so (phase 2); the primary has Data send it every
// sequence's snapshot, then phase 3; the node, following the primary's steps since, answers phase 4,
// and the primary writes the seat's entry with it. Neither side gives up on a clock: each waits while
// the other is there and says it is in the join, and a primary that does not expect a node says so
// (phase -2).
#include <algorithm>
#include <cstring>

#include "swarm/core/core.h"

static Msg join_of(Core &c, int q, int phase)
{
	Msg j = c.msg(MSG_JOIN);
	const int32_t w[2] = { q, phase };
	j.data.assign((const char *)w, (const char *)w + sizeof(w));
	return j;
}

// a node this one waits on (a node joining, the primary of the seat this node joins): is it still
// doing seat q (as its primary, if `primary`)? Its word is its answer to a check asked for since the
// last one read (`since`); a quiet one is checked
bool Membership::still_on(int n, int q, bool primary, uint64_t &since)
{
	const Prober::Verdict *v = since ? prober.judged(n, since) : nullptr;
	if (v && v->v == Prober::GONE)
		return false;
	if (v && v->v == Prober::THERE && v->direct &&
	    !(primary ? v->said.role == Role{ Role::primary, q } : v->said.role.on(q)))
		return false;
	if ((!since || v) && prober.quiet(n, c.beats(DROP_BEATS))) {
		prober.check(n, q);
		since = c.now;
	}
	return true;
}

// the copies and the nodes joining this node's seat: they get its steps (none while a greater entry
// names another primary: its members are not this node's copies)
std::vector<int> Membership::followers() const
{
	std::vector<int> out;
	const int seat = role.held();
	if (seat < 0 || (role.kind == Role::primary && !leads()))
		return out;
	for (int n : view.seat[seat].members)
		if (n != c.id)
			out.push_back(n);
	if (role.kind == Role::primary)
		for (const auto &[n, since] : recruit.joining)
			out.push_back(n);
	return out;
}

// the primary, every REPAIR_BEATS: a copy short, an idle node asked to join
void Membership::rebalance()
{
	Recruit &r = recruit;
	if (!leads() || view.seat[role.q].loading || c.now - r.last < c.beats(REPAIR_BEATS))
		return;
	r.last = c.now;
	const int seat = role.q;
	if (r.asked >= 0) {
		// asked: it agrees within a probe's time; agreed: waited for while it says it is joining
		// (copying and reading a share takes as long as the links allow)
		if (r.agreed ? still_on(r.asked, seat, false, r.since) : c.now - r.at < c.beats(2 * PROBE_BEATS))
			return;
		c.logf("seat %d: node %d does not join", seat, r.asked);
		r.refused.insert(r.asked);		// silent, or gave up: the next one is asked
		r.joining.erase(r.asked);
		c.d.no_snapshots_for(r.asked);
		r.asked = -1;
	}
	if ((int)(view.seat[seat].members.size() + r.joining.size()) >= c.lay.target)
		return;
	std::vector<std::pair<uint64_t, int>> cand;	// those storing the seat first
	for (int n = 0; n < c.lay.N; n++)
		if (n != c.id && view.where[n] < 0 && !r.refused.count(n) && !view.seat[seat].has(n)) {
			uint64_t h = ((uint64_t)seat * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)n * 0xc2b2ae3d27d4eb4fULL);
			h = (h ^ (h >> 31)) >> 1;
			cand.push_back({ (view.stores[n].count(seat) ? 0 : 1ULL << 63) | h, n });
		}
	if (cand.empty()) {
		r.refused.clear();		// asked again later
		return;
	}
	std::sort(cand.begin(), cand.end());
	r.asked = cand[0].second;
	r.at = c.now;
	r.agreed = false;
	r.since = 0;
	c.logf("seat %d: asks node %d to join", seat, r.asked);
	c.send(r.asked, join_of(c, seat, 1));
}

void Membership::join_msg(const Msg &m)
{
	int32_t w[2];
	if (m.data.size() < sizeof(w))
		return;
	memcpy(w, m.data.data(), sizeof(w));
	const int q = w[0], phase = w[1], from = m.h.src;
	if (q < 0 || q >= c.lay.S || from < 0 || from >= c.lay.N)
		return;
	Recruit &r = recruit;
	switch (phase) {
	case 1:				// a primary asks this node to join its seat
		if (role.kind != Role::idle || join) {
			c.send(from, join_of(c, q, -1));
			return;
		}
		join = Join{ q, from };
		c.send(from, join_of(c, q, 0));
		if (c.share == q) {	// in memory already: the snapshots next
			set_role(Role{ Role::joining, q });
			c.send(from, join_of(c, q, 2));
		} else {
			set_role(Role{ Role::loading, q });
			if (!storing(q))		// copied from the primary's storage
				make_room();
			c.load(q, storing(q) ? -1 : from);
		}
		return;
	case 0:				// agreed: it reads the share (one no longer asked is told so)
		if (leads() && q == role.q && from == r.asked) {
			r.at = c.now;
			r.agreed = true;
		} else
			c.send(from, join_of(c, q, -2));
		return;
	case -1:			// will not
		if (from == r.asked) {
			r.refused.insert(from);
			r.asked = -1;
		}
		return;
	case 2:				// loaded: every sequence's snapshot (Data), then phase 3
		if (!leads() || q != role.q || from != r.asked) {
			c.send(from, join_of(c, q, -2));
			return;
		}
		r.joining[from] = 0;
		c.d.snapshots_for(from);
		return;
	case -2:			// the primary does not expect this node: the join given up
		if (join && join->q == q && from == join->from) {
			c.logf("gives up joining seat %d: node %d does not expect it", q, from);
			join.reset();
			if (role.kind == Role::loading || role.kind == Role::joining)
				set_role(Role{ Role::idle, -1 });
		}
		return;
	case 3:				// every snapshot sent: in step from here on
		if (join && join->q == q && from == join->from)
			c.send(from, join_of(c, q, 4));
		return;
	case 4: {			// the node is in step: written in
		if (!leads() || q != role.q || !r.joining.count(from))
			return;
		r.joining.erase(from);
		if (r.asked == from)
			r.asked = -1;
		Entry ne = view.seat[q];
		if (!ne.has(from))
			ne.members.push_back(from);
		write(q, ne, "adds a copy");
		return;
	}
	}
}

// Data sent a node joining every snapshot
void Membership::snapshots_sent(int node)
{
	if (leads() && recruit.joining.count(node))
		c.send(node, join_of(c, role.q, 3));
}

// joins whose other side is gone or does something else, as it says itself: given up. The node
// joining watches the primary (there, and the seat's primary); the primary, the nodes past the
// snapshots (there, and joining it)
void Membership::joins_due()
{
	if (join && !still_on(join->from, join->q, true, join->since)) {
		c.logf("gives up joining seat %d: node %d is not its primary", join->q, join->from);
		join.reset();
		if (role.kind == Role::loading || role.kind == Role::joining)
			set_role(Role{ Role::idle, -1 });
	}
	for (auto it = recruit.joining.begin(); it != recruit.joining.end();) {
		if (!leads() || !still_on(it->first, role.q, false, it->second)) {
			c.d.no_snapshots_for(it->first);
			if (recruit.asked == it->first)
				recruit.asked = -1;
			it = recruit.joining.erase(it);
		} else
			++it;
	}
}
