// The relay feature: asking through a third node. A node (or a client) that has not heard from the one
// it asks for two poll periods also sends its question through a few nodes it does hear; the answer
// comes back the same way. So two endpoints that cannot reach each other while both reach a third
// still ask and answer each other, and neither takes the other for gone. Left out, such a pair costs
// what a lost node costs.
//
// Only questions go this way (a value pulled by name, the whole state asked for, a client's
// poll for records, an assignment) and their answers. What is pushed and what is told every period
// goes directly or not at all.
#include <algorithm>

#include "protocol/node.h"

// Up to `most` of the endpoints in `near`, at random
std::vector<int> pick_relays(std::vector<int> near, int most, uint64_t &rng)
{
	std::vector<int> out;
	while (!near.empty() && (int)out.size() < most) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		const size_t i = (size_t)((rng >> 33) % near.size());
		out.push_back(near[i]);
		near[i] = near.back();
		near.pop_back();
	}
	return out;
}

// Does a question to an endpoint also go through others: it has not been heard from directly for two
// periods (M47: what others passed on from it does not say that it hears the asker), and, when it is
// not there (not heard from at all for the time to find a node gone), only every four periods.
// last: when it was last heard from directly (or at all, without M47's rule); relayed: when a
// question to it last went through others, set when one does now.
bool relay_due(const Layout &lay, uint64_t now, uint64_t last, bool there, uint64_t &relayed)
{
	const Settings &set = lay.set;
	if (!set.relay || now - last <= 2 * lay.ns(set.poll_ms))
		return false;
	if (set.relay_direct && !there && relayed && now - relayed < 4 * lay.ns(set.poll_ms))
		return false;
	relayed = now;
	return true;
}

// the nodes to ask through: up to `most` of those heard lately, at random
std::vector<int> NodeProtocol::relays(int n, int most)
{
	std::vector<int> near;
	for (int x = 0; x < lay.N; x++)
		if (x != id && x != n && there(x))
			near.push_back(x);
	return pick_relays(std::move(near), most, rng);
}

// a question to node n; through others too when relay_due says so
void NodeProtocol::ask_to(int n, Msg &&m)
{
	if (n == id || n < 0)
		return;
	if (n < lay.N) {
		const uint64_t last = set.relay_direct ? directory[n].direct : directory[n].heard;
		if (relay_due(lay, now, last ? last : started, there(n), directory[n].relayed))
			for (int r : relays(n, set.relays)) {
				Msg w = msg(K_RELAY);
				w.h.pos = n;
				w.data = pack_inner(m);
				to(r, std::move(w), false);
			}
	}
	to(n, std::move(m), false);
}

// an answer to the question being handled: the way the question came
void NodeProtocol::answer(int n, Msg &&m, bool reliable)
{
	answer_via(n, via, std::move(m), reliable);
}

void NodeProtocol::answer_via(int n, int through, Msg &&m, bool reliable)
{
	if (through < 0 || through == n || !set.relay) {
		to(n, std::move(m), reliable);
		return;
	}
	Msg w = msg(K_RELAY);
	w.h.pos = n;
	w.data = pack_inner(m);
	to(through, std::move(w), reliable);
}

// a message to pass on (it leaves as this node's: NodeProtocol::to), or one passed on to this node: taken as
// if its sender had sent it here, answered through the node that passed it on
void NodeProtocol::relay_msg(Msg &&m)
{
	if (!set.relay)
		return;
	if (m.h.pos != id) {
		to(m.h.pos, std::move(m), false);
		return;
	}
	Msg inner;
	if (!unpack_inner(m.data, inner) || inner.h.type == K_RELAY)
		return;
	via = m.h.src;
	message(now, std::move(inner));
	via = -1;
}
