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

#include "protocol/order.h"

using namespace base;

namespace protocol {

// the same for a node's question and a client's: what each has of the others decides
std::vector<int> relays_to(const Layout &lay, const Settings &set, int self, int n, uint64_t now, int most,
			   const std::function<const Contact &(int)> &contact, const std::function<int(int)> &shard,
			   const std::function<bool(int)> &hears)
{
	const Contact &to = contact(n);
	const bool fresh = to.through >= 0 && now - to.through_t <= ms_ns(set.gone_ms);
	std::vector<int> can;
	for (int x = 0; x < lay.N; x++)
		if (x != self && x != n && contact(x).there(set, now))
			can.push_back(x);
	std::vector<int> out = ask_order(
		std::move(can), lay.N, order_start(self, (uint64_t)(uint32_t)n), [&](int x) { return contact(x).both_ways(set, now); },
		[&](int x) { return (fresh && x == to.through) || (hears && hears(x)) ? 2 : lay.neighbours(shard(n), shard(x)) ? 1 : 0; },
		[&](int x) { return lay.same_domain(self, x); }, [](int) { return false; });
	if ((int)out.size() > most)
		out.resize(std::max(most, 0));
	return out;
}

// Does a question to an endpoint also go through others: it has not been heard from directly for two
// periods (what others passed on from it does not say that it hears the asker), or what the asker sent it
// directly for two periods has not been heard, as far as it said (direct_both_ways: that it is heard from says
// nothing of the other way); and, when it is not there (not heard from at all for the time to find a node
// gone), only every four periods. One never heard from counts as heard when the asker started (since). When
// it does, relayed is now.
bool Contact::relay_due(const Settings &set, uint64_t now, uint64_t since, bool is_there)
{
	const uint64_t wait = 2 * ms_ns(set.poll_ms);
	uint64_t last = direct;
	if (!last)
		last = since;
	if (!set.relay || (now - last <= wait && !(set.direct_both_ways && unheard && now - unheard > wait)))
		return false;
	if (!is_there && relayed && now - relayed < 4 * ms_ns(set.poll_ms))
		return false;
	relayed = now;
	return true;
}

AnswerWay answer_way(const ReturnPath &asker, const Settings &set, const std::function<bool(int)> &relay_due)
{
	if (!asker.straight() && asker.via != asker.src && set.relay)
		return AnswerWay{ asker.via, true, false };
	return AnswerWay{ asker.src, false, set.direct_both_ways && relay_due(asker.src) };
}

// m to be passed on to endpoint `to`, in w: a K_RELAY of the endpoint that sends it
Msg relay_wrap(Msg &&w, int to, const Msg &m)
{
	RelayHeader r;
	r.to = to;
	encode(w.h, r);
	w.h.req_id = m.h.req_id;	// what goes to a client names its request (ClientRoles: a device's clients told apart)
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

}	// namespace protocol
