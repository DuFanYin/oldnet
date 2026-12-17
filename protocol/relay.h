// The relay feature, the same for nodes and clients (relay.cpp): what an endpoint heard from another and sent
// it (Contact), whether a question to it also goes through others and through which, and the messages that pass on.
#pragma once
#include <compare>
#include <cstdint>
#include <functional>
#include <vector>

#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/settings.h"

namespace protocol {

// How a message came to this endpoint: who sent it, and the node that passed it on (-1: it came straight). An answer
// goes back the same way (Transport::answer, Client::answer); kept, it is where to answer later.
struct ReturnPath {
	int src = -1;
	int via = -1;
	bool straight() const { return via < 0; }
	auto operator<=>(const ReturnPath &) const = default;
};

// What an endpoint heard from another, and sent it: a node's of every node and of every client heard from (Contacts,
// transport.h), a client's of every node (NodeView::contact)
struct Contact {
	uint64_t heard = 0;		// the last message of any kind from it (0: none)
	uint64_t direct = 0;		// ... that came directly, not passed on by a third node
	uint64_t unheard = 0;		// when this endpoint first sent it a message directly since it last said
					// it heard this endpoint directly (0: none since)
	uint64_t relayed = 0;		// when a question to it was last also sent through others
	int through = -1;		// the node that last passed on a message from it: one that hears it
	uint64_t through_t = 0;		// ... when

	// a message from it: directly, or passed on by node `via`; heard_you: it said it heard this endpoint (HEARD)
	void heard_from(uint64_t now, bool directly, bool heard_you, int via = -1)
	{
		heard = now;
		if (directly)
			direct = now;
		if (directly && heard_you)
			unheard = 0;
		if (!directly && via >= 0) {
			through = via;
			through_t = now;
		}
	}
	// a message to it, directly
	void sent_to(uint64_t now)
	{
		if (!unheard)
			unheard = now;
	}
	// heard from within the time to find a node gone
	bool there(const Settings &set, uint64_t now) const { return heard && now - heard <= ms_ns(set.gone_ms); }
	// heard from directly within the last two poll periods (what is sent to it says so: HEARD)
	bool hears(const Settings &set, uint64_t now) const { return direct && now - direct <= 2 * ms_ns(set.poll_ms); }
	// it hears this endpoint, as far as it said: it has not left unsaid for two poll periods since this endpoint
	// sent it something directly (unheard; without direct_both_ways it is taken to)
	bool hears_back(const Settings &set, uint64_t now) const
	{
		return !set.direct_both_ways || !unheard || now - unheard <= 2 * ms_ns(set.poll_ms);
	}
	// the two hear each other: what goes to it arrives, as far as either knows
	bool both_ways(const Settings &set, uint64_t now) const { return hears(set, now) && hears_back(set, now); }
	// does a question to it also go through others (relay.cpp); since: when the asker started; is_there: whether
	// the asker takes it to be there. When it does, relayed is now
	bool relay_due(const Settings &set, uint64_t now, uint64_t since, bool is_there);
};

// The nodes a question from endpoint `self` to endpoint n also goes through, a node's question or a client's: the
// first `most`, in the one order (protocol/order.h), of the nodes other than the two that are there by what self
// heard of them (contact(x), x a node). Evidence that x hears n: 2, it passed on to self a message from n within
// gone_ms (contact(n).through), or hears(x) (a client: x said it heard from n within gone_ms); 1, it is on a shard
// next to n's (shard(x): the shard self has endpoint x on, -1 for a client; Layout::neighbours). Near: in self's domain
// (a client is in none). Busy: not known of a relay.
std::vector<int> relays_to(const Layout &lay, const Settings &set, int self, int n, uint64_t now, int most,
			   const std::function<const Contact &(int)> &contact, const std::function<int(int)> &shard,
			   const std::function<bool(int)> &hears = {});

// How an answer to a question goes, the same for a node's (Transport::answer) and a client's (Client::answer): the way its
// question came, through the node that passed it on (wrapped: a K_RELAY to `to`, which passes it on to the asker);
// one to a question that came directly goes directly, and also through others (`others`) when relay_due(asker) says
// so with direct_both_ways, as a question would: across a one-way fault the asker's question comes directly, the
// answer does not go back directly, and a copy of the question that came through others may not be answered (what was
// sent for the first is on its way). relay_due is asked only then (asking it counts as relaying: Contact::relay_due).
struct AnswerWay {
	int to = -1;
	bool wrapped = false;
	bool others = false;
};
AnswerWay answer_way(const ReturnPath &asker, const Settings &set, const std::function<bool(int)> &relay_due);

// its messages
Msg relay_wrap(Msg &&w, int to, const Msg &m);
bool relay_unwrap(const Msg &w, Msg &inner);

// The endpoint whose message a K_RELAY carries (the message inside's sender), -1 if w carries none. An endpoint's
// address goes with its messages: one a node passes on from a client carries where the client is, as the network
// of the node that passes it on learnt it from the client's own messages, in the header's aux (a port; 0: not
// carried) and aux2 (an IPv4 address). They are the network's (runtime/endpoint.cpp; FakeNetwork::send and FakeNetwork::hand in
// the simulation): the protocol leaves them alone. So the node it goes to can send the client what it would
// otherwise lose for want of the client's address, the tokens it pushes across a one-way fault from the client to
// it, from before it first heard the client (or since it restarted).
int relayed_from(const Msg &w);
// the kind of the message a K_RELAY passes on (0: none)
uint16_t relayed_kind(const Msg &w);

}	// namespace protocol
