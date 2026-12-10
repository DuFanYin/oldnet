// The push layer: what a node computes is sent at once to the nodes that will need it, so that they
// do not have to ask. A hint, not a decision: two nodes that both push send the same bits twice; if
// none pushes, the value is asked for by name. Left out altogether, every conversation still
// completes, slower.
//
// One node of a seat pushes (Settings::pushers): the lowest-numbered of those whose record says its
// state is usable. Pushing is what costs when every node of a seat computes: each more pusher is
// as many more partial sums on every link of the group. The others compute all the same and push
// only when shown that the pushes are not arriving: asked by name for a value computed a while
// ago, a node pushes too for the next two ask periods; by then the records say who is the lowest.
#include "swarm/core/core.h"

bool Core::pusher(const Conv &c) const
{
	return set.pushers > 0 && (now < c.push_until || pushes_by_record(c));
}

// one of the lowest-numbered Settings::pushers nodes of the seat whose records say usable
bool Core::pushes_by_record(const Conv &c) const
{
	int before = 0;
	for (int x : holders(seat)) {
		auto p = c.peers.find(x);
		before += x < id && there(x) && p != c.peers.end() && p->second.round == c.round && p->second.usable;
	}
	return before < set.pushers;
}

// M47: what this node sends leaves its link up one message after another (a multicast once); it
// reckons when the link is free, at its link's rate
uint64_t Core::link_ns(uint64_t bytes) const
{
	return (uint64_t)((bytes + sizeof(MsgHeader)) * 8.0 / (set.link_mbit * 1e6) * 1e9);
}

void Core::on_link(size_t bytes)
{
	up_free = std::max(up_free, now) + link_ns(bytes);
}

// a value's bytes: the step's tokens as this node knows them (the step it computes; the request's
// division; past the prompt, one; a prompt's step it knows no more of: a whole segment, the most)
uint64_t Core::value_bytes(const Conv &c, const Name &n) const
{
	uint64_t T;
	if (c.computing && n.step == c.step && c.step_T > 0)
		T = (uint64_t)c.step_T;
	else if (c.has_req && c.div.M() > 0)
		T = n.step < c.div.M() ? (uint64_t)c.div.T(n.step) : 1;
	else
		T = c.M > 0 && n.step >= c.M ? 1 : (uint64_t)set.seg_len;
	if (n.kind == V_PART || n.kind == V_SUM)
		return T * (uint64_t)set.part_bytes;
	if (n.kind == V_HIDDEN)
		return T * (uint64_t)set.hidden_bytes;
	return 4;
}

// How much longer than the wait the values waited for may take to come (M47, W): their bytes on
// this node's link down, and the most a node that pushes one of them sends of it one after another
// on its link up (to each node of the group's other seats, when too large for a datagram; to each
// node of this seat, what the group before hands on). Its directory says how many those are.
uint64_t Core::on_the_way(const Conv &c) const
{
	uint64_t down = 0, up = 0;
	const int g = lay.group(seat);
	for (const Name &n : c.block) {
		if (n.kind != V_PART && n.kind != V_HIDDEN)
			continue;
		const uint64_t b = value_bytes(c, n);
		uint64_t fan = 1;
		if (n.kind == V_HIDDEN)
			fan += holders(seat).size();
		else if (b > (uint64_t)set.multicast_max)
			for (int kk = 0; kk < lay.P; kk++)
				if (lay.seat(g, kk) != n.at)
					fan += holders(lay.seat(g, kk)).size();
		down += b;
		up = std::max(up, fan * b);
	}
	return down || up ? link_ns(down) + link_ns(up) : 0;
}

// M47, R: a value sent to a node is not sent to it again before it should be there: when it leaves
// this node's link up, the wait, and the time it takes on the node's link down behind the same
// sync's other parts
bool Core::in_flight(const Value &v, int x) const
{
	auto a = v.sent.find(x);
	if (a != v.sent.end() && now < a->second)
		return true;
	a = v.sent.find(-1);
	return a != v.sent.end() && now < a->second;
}

void Core::gone_to(Value &v, int x)
{
	v.sent[x] = up_free + lay.ns(set.wait_part_ms) + link_ns(v.data.size() * (uint64_t)lay.P);
}

// a sync's part: to the group (multicast; too large for a datagram: to each node of the group's other
// seats); what the group hands on: to the nodes of this rank in the next group
void Core::push(Conv &c, const Name &n, Value &v)
{
	if (!pusher(c))
		return;
	Msg m = value_msg(c, n, v);
	const int g = lay.group(seat), k = lay.rank(seat);
	const bool extra = !pushes_by_record(c);
	auto sent = [&] { count_push(extra, m.data.size()); };
	// M47: only to the nodes still there (a node not heard from asks for what it lacks)
	auto skip = [&](int x) { return set.push_there && !there(x); };
	if (n.kind == V_HIDDEN) {
		for (int x : holders(lay.seat(g + 1, k))) {
			if (skip(x))
				continue;
			sent();
			to(x, Msg(m), true);
			gone_to(v, x);
		}
	} else if (m.data.size() <= (size_t)set.multicast_max) {
		sent();
		on_link(m.data.size());
		gone_to(v, -1);
		net.multicast(std::move(m));
	} else
		for (int kk = 0; kk < lay.P; kk++)
			if (kk != k)
				for (int x : holders(lay.seat(g, kk))) {
					if (skip(x))
						continue;
					sent();
					to(x, Msg(m), true);
					gone_to(v, x);
				}
	v.out = up_free;
}

void Core::count_push(bool extra, size_t bytes)
{
	counts.pushed++;
	counts.pushed_bytes += bytes;
	if (extra) {
		counts.pushed_extra++;
		counts.pushed_extra_bytes += bytes;
	}
}

// a step's token: the last group's nodes tell group 0 (the next step's input); they and group 0's
// tell the conversation's clients
void Core::push_token(Conv &c, int32_t step)
{
	auto it = c.ys.find(step);
	if (it == c.ys.end() || !pusher(c))
		return;
	const Msg m = token_msg(c, step, it->second);
	const bool extra = !pushes_by_record(c);
	if (lay.last_group(seat) && lay.G > 1)
		for (int x : holders(lay.seat(0, lay.rank(seat)))) {
			count_push(extra, m.data.size());
			to(x, Msg(m), false);
		}
	if (!lay.last_group(seat) && !lay.first_group(seat))
		return;
	for (const auto &[cl, t] : c.clients)
		if (now - t <= lay.ns(set.gone_ms) && it->second.token != NO_TOKEN) {
			count_push(extra, m.data.size());
			to(cl, Msg(m), false);
		}
}
