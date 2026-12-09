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
#include "swarm/core2/core.h"

bool Core::pusher(const Conv &c) const
{
	if (set.pushers <= 0)
		return false;
	if (now < c.push_until)
		return true;
	int before = 0;
	for (int x : holders(seat)) {
		auto p = c.peers.find(x);
		before += x < id && there(x) && p != c.peers.end() && p->second.round == c.round && p->second.usable;
	}
	return before < set.pushers;
}

// a sync's part: to the group (multicast; too large for a datagram: to each node of the group's other
// seats); what the group hands on: to the nodes of this rank in the next group
void Core::push(Conv &c, const Name &n, const Value &v)
{
	if (!pusher(c))
		return;
	Msg m = value_msg(c, n, v);
	m.h.bytes = (uint32_t)m.data.size();
	const int g = lay.group(seat), k = lay.rank(seat);
	if (n.kind == V_HIDDEN) {
		for (int x : holders(lay.seat(g + 1, k)))
			to(x, Msg(m), true);
	} else if (m.data.size() <= 60000)
		io.multicast(std::move(m));
	else
		for (int kk = 0; kk < lay.P; kk++)
			if (kk != k)
				for (int x : holders(lay.seat(g, kk)))
					to(x, Msg(m), true);
}

// a step's token: the last group's nodes tell group 0 (the next step's input); they and group 0's
// tell the conversation's clients
void Core::push_token(Conv &c, int32_t step)
{
	auto it = c.ys.find(step);
	if (it == c.ys.end() || !pusher(c))
		return;
	const Msg m = token_msg(c, step, it->second);
	if (lay.last_group(seat) && lay.G > 1)
		for (int x : holders(lay.seat(0, lay.rank(seat))))
			to(x, Msg(m), false);
	if (!lay.last_group(seat) && !lay.first_group(seat))
		return;
	for (const auto &[cl, t] : c.clients)
		if (now - t <= lay.ns(set.gone_ms) && it->second.token != NO_TOKEN)
			to(cl, Msg(m), false);
}
