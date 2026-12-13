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
#include "protocol/order.h"

// the same for a node's question and a client's: what each has of the others decides
std::vector<int> relays_to(const Layout &lay, int self, int n, uint64_t now, int most,
			   const std::function<const Contact &(int)> &contact, const std::function<int(int)> &shard,
			   const std::function<bool(int)> &hears)
{
	const Contact &to = contact(n);
	const bool fresh = to.through >= 0 && now - to.through_t <= lay.ns(lay.set.gone_ms);
	std::vector<int> can;
	for (int x = 0; x < lay.N; x++)
		if (x != self && x != n && contact(x).there(lay, now))
			can.push_back(x);
	std::vector<int> out = ask_order(
		std::move(can), lay.N, order_start(self, (uint64_t)(uint32_t)n), [&](int x) { return contact(x).hears(lay, now); },
		[&](int x) { return (fresh && x == to.through) || (hears && hears(x)) ? 2 : lay.near(shard(n), shard(x)) ? 1 : 0; },
		[&](int x) { return lay.switch_of(self) >= 0 && lay.switch_of(x) == lay.switch_of(self); }, [](int) { return false; });
	if ((int)out.size() > most)
		out.resize(std::max(most, 0));
	return out;
}

// Does a question to an endpoint also go through others: it has not been heard from directly for two
// periods (relay_direct: what others passed on from it does not say that it hears the asker), or what the
// asker sent it directly for two periods has not been heard, as far as it said (relay_heard: that it is heard
// from says nothing of the other way); and, when it is not there (not heard from at all for the time to find
// a node gone), only every four periods. Without relay_direct, heard from at all is enough, every period. One
// never heard from counts as heard when the asker started (since). When it does, relayed is now.
bool Contact::relay_due(const Layout &lay, uint64_t now, uint64_t since, bool is_there)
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

uint16_t relayed_kind(const Msg &w)
{
	if (w.h.type != K_RELAY || w.data.size() < sizeof(MsgHeader))
		return 0;
	MsgHeader h;
	memcpy(&h, w.data.data(), sizeof(h));
	return h.type;
}

// the nodes to ask through: up to `most` of those heard lately, those known to hear n first (relays_to). n is a
// node or a client: what this node has of a client is in client_contacts, and a client is on no shard
std::vector<int> NodeProtocol::relays(int n, int most)
{
	static const Contact none;
	auto contact = [this](int x) -> const Contact & {
		if (x < lay.N)
			return directory[x].contact;
		auto it = client_contacts.find(x);
		return it != client_contacts.end() ? it->second : none;
	};
	return relays_to(lay, id, n, now, most, contact, [this](int x) { return x < lay.N ? directory[x].shard : -1; });
}

// does a question to endpoint n also go through others: Contact::relay_due, with what the directory has of a node,
// or what this node heard of a client (a client is there while heard from within Settings::gone_ms, as a
// node is)
bool NodeProtocol::relay_due_to(int n)
{
	if (n < lay.N)
		return directory.contact(n).relay_due(lay, now, started.value_or(now), there(n));
	Contact &l = client_contacts[n];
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
// if its sender had sent it here, answered through the node that passed it on. A checkpoint's or a whole state's
// pieces passed on go behind what else this node sends, as its own would (D3, checkpoints.cpp): at once, a window
// of them would hold up this node's values.
void NodeProtocol::relay_msg(Msg &&m)
{
	if (!set.relay)
		return;
	if (m.h.pos != id) {
		const uint16_t k = relayed_kind(m);
		if (k == K_CHECKPOINT || k == K_STATE) {
			const int dst = m.h.pos;
			up.add(Giving{ m.h.req_id, Name{}, dst }, dst, std::move(m), true);
			pace();
			return;
		}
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
