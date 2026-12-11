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
// heard, direct: when it was last heard from, at all and directly (0: never; then since, when the asker
// started, counts); without M47's rule, heard at all is enough. relayed: when a question to it last went
// through others, set when one does now.
bool relay_due(const Layout &lay, uint64_t now, uint64_t heard, uint64_t direct, uint64_t since, bool there, uint64_t &relayed)
{
	const Settings &set = lay.set;
	uint64_t last = set.relay_direct ? direct : heard;
	if (!last)
		last = since;
	if (!set.relay || now - last <= 2 * lay.ns(set.poll_ms))
		return false;
	if (set.relay_direct && !there && relayed && now - relayed < 4 * lay.ns(set.poll_ms))
		return false;
	relayed = now;
	return true;
}

// m to be passed on to endpoint `to`, in w: a K_RELAY of the endpoint that sends it
Msg relay_wrap(Msg &&w, int to, const Msg &m)
{
	w.h.pos = to;
	w.data = pack_inner(m);
	return std::move(w);
}

// the message inside a K_RELAY; false: none (one passed on twice is not taken)
bool relay_unwrap(const Msg &w, Msg &inner)
{
	return unpack_inner(w.data, inner) && inner.h.type != K_RELAY;
}

// the nodes to ask through: up to `most` of those heard lately, at random
std::vector<int> NodeProtocol::relays(int n, int most)
{
	return pick_relays(directory.there_but(n, now), most, rng);
}

// a question to node n; through others too when relay_due says so
void NodeProtocol::ask_to(int n, Msg &&m)
{
	if (n == id || n < 0)
		return;
	if (n < lay.N && relay_due(lay, now, directory[n].heard, directory[n].direct, started.value_or(now), there(n),
				   directory.relayed(n)))
		for (int r : relays(n, set.relays))
			to(r, relay_wrap(msg(K_RELAY), n, m), false);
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
	to(through, relay_wrap(msg(K_RELAY), n, m), reliable);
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
	if (!relay_unwrap(m, inner))
		return;
	via = m.h.src;
	message(now, std::move(inner));
	via = -1;
}
