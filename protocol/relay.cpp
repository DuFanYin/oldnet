// The relay feature: asking through a third node. A node (or a client) that has not heard from the one
// it asks for two poll periods, or that the one it asks has not said for two periods that it hears,
// also sends its question through a few nodes it does hear; the answer comes back the same way. So two
// endpoints that cannot reach each other while both reach a third still ask and answer each other, one
// way or both, and neither takes the other for gone. Left out, such a pair costs what a lost node costs.
//
// Only questions go this way (a value pulled by name, the whole state asked for, a client's
// poll for records, an assignment) and their answers: an answer the way its question came, and one to a
// question that came directly through others too on the same terms as a question. What is pushed
// and what is told every period goes directly or not at all.
#include "protocol/relay.h"

#include <algorithm>
#include <cstring>

#include "protocol/node.h"

// Up to `most` of the endpoints in `near`, at random
static std::vector<int> pick_relays(std::vector<int> near, int most, uint64_t &rng)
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

// the candidates by number in their three groups, then pick_relays' draws, group by group: the same for a node's
// question and a client's. Without relay_known, one group (as many draws as before it was there)
std::vector<int> relays_to(const Layout &lay, int self, int n, uint64_t now, int most, uint64_t &rng,
			   const std::function<const Link &(int)> &link, const std::function<int(int)> &shard,
			   const std::function<bool(int)> &hears)
{
	const Link &to = link(n);
	const bool fresh = to.through >= 0 && now - to.through_t <= lay.ns(lay.set.gone_ms);
	std::vector<int> group[3];
	for (int x = 0; x < lay.N; x++) {
		if (x == self || x == n || !link(x).there(lay, now))
			continue;
		int g = 2;
		if (lay.set.relay_known) {
			if ((fresh && x == to.through) || (hears && hears(x)))
				g = 0;
			else if (lay.near(shard(n), shard(x)))
				g = 1;
		}
		group[g].push_back(x);
	}
	std::vector<int> out;
	for (auto &g : group) {
		for (int x : pick_relays(std::move(g), most - (int)out.size(), rng))
			out.push_back(x);
		if ((int)out.size() >= most)
			break;
	}
	return out;
}

// Does a question to an endpoint also go through others: it has not been heard from directly for two
// periods (relay_direct: what others passed on from it does not say that it hears the asker), or what the
// asker sent it directly for two periods has not been heard, as far as it said (relay_heard: that it is heard
// from says nothing of the other way); and, when it is not there (not heard from at all for the time to find
// a node gone), only every four periods. Without relay_direct, heard from at all is enough, every period. One
// never heard from counts as heard when the asker started (since). When it does, relayed is now.
bool Link::relay_due(const Layout &lay, uint64_t now, uint64_t since, bool is_there)
{
	const Settings &set = lay.set;
	const uint64_t wait = 2 * lay.ns(set.poll_ms);
	uint64_t last = set.relay_direct ? direct : heard;
	if (!last)
		last = since;
	if (!set.relay || (now - last <= wait && !(set.relay_heard && unheard && now - unheard > wait)))
		return false;
	if (set.relay_direct && !is_there && relayed && now - relayed < 4 * lay.ns(set.poll_ms))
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

int relayed_from(const Msg &w)
{
	if (w.h.type != K_RELAY || w.data.size() < sizeof(MsgHeader))
		return -1;
	MsgHeader h;
	memcpy(&h, w.data.data(), sizeof(h));
	return h.src;
}

// the nodes to ask through: up to `most` of those heard lately, those known to hear n first (relays_to). n is a
// node or a client: what this node has of a client is in client_links, and a client is on no shard
std::vector<int> NodeProtocol::relays(int n, int most)
{
	static const Link none;
	auto link = [this](int x) -> const Link & {
		if (x < lay.N)
			return directory[x].link;
		auto it = client_links.find(x);
		return it != client_links.end() ? it->second : none;
	};
	return relays_to(lay, id, n, now, most, rng, link, [this](int x) { return x < lay.N ? directory[x].shard : -1; });
}

// does a question to endpoint n also go through others: Link::relay_due, with what the directory has of a node,
// or what this node heard of a client (a client is there while heard from within Settings::gone_ms, as a
// node is)
bool NodeProtocol::relay_due_to(int n)
{
	if (n < lay.N)
		return directory.link(n).relay_due(lay, now, started.value_or(now), there(n));
	Link &l = client_links[n];
	return l.relay_due(lay, now, started.value_or(now), l.there(lay, now));
}

// a question to endpoint n, a node or a client; through others too when relay_due_to says so
void NodeProtocol::ask_to(int n, Msg &&m)
{
	if (n == id || n < 0)
		return;
	if (relay_due_to(n))
		for (int r : relays(n, set.relays))
			to(r, relay_wrap(msg(K_RELAY), n, m), false);
	to(n, std::move(m), false);
}

// an answer to the question being handled: the way the question came
void NodeProtocol::answer(int n, Msg &&m, bool reliable)
{
	answer_via(n, via, std::move(m), reliable);
}

// An answer to a question that came directly also goes through others when relay_due says so, as a question
// would: across a one-way fault the asker's question comes directly, the answer does not go back directly,
// and a copy of the question that came through others may not be answered (what was sent for the first is on
// its way)
void NodeProtocol::answer_via(int n, int through, Msg &&m, bool reliable)
{
	if (through < 0 || through == n || !set.relay) {
		if (set.relay_heard && relay_due_to(n))
			for (int r : relays(n, set.relays))
				to(r, relay_wrap(msg(K_RELAY), n, m), reliable);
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
