// The relay feature, the same for nodes and coordinators (relay.cpp): what an endpoint heard from another and sent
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
// goes back the same way (Transport::answer, Coordinator::answer); kept, it is where to answer later.
struct ReturnPath {
	int src = -1;
	int via = -1;
	bool straight() const { return via < 0; }
	auto operator<=>(const ReturnPath &) const = default;
};

// What an endpoint heard from another, and sent it: a node's of every node and of every coordinator heard from (Contacts,
// transport.h), a coordinator's of every node (NodeView::contact)
struct Contact {
	uint64_t heard = 0;		// the last message of any kind from it (0: none)
	uint64_t direct = 0;		// ... that came directly, not passed on by a third node
	uint64_t sent = 0;		// the last message this endpoint sent it directly (0: none)
	uint64_t unheard = 0;		// when this endpoint first sent it a message directly since it last said it heard this
					// endpoint directly (0: none since)
	uint64_t unanswered = 0;	// ... first asked it a question directly since then (0: none since)
	uint64_t denied = 0;		// when it last said, directly, that it did not hear this endpoint though this endpoint
					// had sent it something it should have heard by then (0: not since it last said it did)
	uint64_t relayed = 0;		// when a question to it was last also sent through others
	int through = -1;		// the node that last passed on a message from it: one that hears it
	uint64_t through_t = 0;		// ... when

	// a message from it: directly, or passed on by node `via`; heard_you: it said it heard this endpoint directly within two
	// poll periods (heard_flag). Not said, it denies only what it should have heard: this endpoint's last message to it
	// went within those two periods and two trips (trip_ms) before; silence from this endpoint is no evidence
	void heard_from(const Settings &set, uint64_t now, bool directly, bool heard_you, int via = -1)
	{
		heard = now;
		if (directly)
			direct = now;
		if (directly && heard_you)
			unheard = unanswered = denied = 0;
		else if (directly && unheard && sent && now - sent >= 2 * ms_ns(set.trip_ms) && now - sent <= 2 * ms_ns(set.poll_ms))
			denied = now;
		if (!directly && via >= 0) {
			through = via;
			through_t = now;
		}
	}
	// a message to it, directly
	void sent_to(uint64_t now)
	{
		sent = now;
		if (!unheard)
			unheard = now;
	}
	// ... a question (with sent_to): it has an answer, which says whether it hears this endpoint
	void asked(uint64_t now)
	{
		if (!unanswered)
			unanswered = now;
	}
	// heard from within failure_timeout_ms
	bool alive(const Settings &set, uint64_t now) const { return heard && now - heard <= ms_ns(set.failure_timeout_ms); }
	// heard from directly within the last two poll periods (what is sent to it says so: heard_flag)
	bool hears(const Settings &set, uint64_t now) const { return direct && now - direct <= 2 * ms_ns(set.poll_ms); }
	// it does not hear this endpoint, as it shows: what was sent it directly for two poll periods is not heard, a question
	// of them unanswered directly for two periods, or it denied lately (denied: within two periods). Silence alone shows
	// nothing: what is pushed or told is not answered
	bool unheard_long(const Settings &set, uint64_t now) const
	{
		const uint64_t wait = 2 * ms_ns(set.poll_ms);
		return unheard && now - unheard > wait && ((unanswered && now - unanswered > wait) || (denied && now - denied <= wait));
	}
	// it hears this endpoint, as far as it shows (unheard_long)
	bool hears_back(const Settings &set, uint64_t now) const { return !unheard_long(set, now); }
	// the two hear each other: what goes to it arrives, as far as either knows
	bool both_ways(const Settings &set, uint64_t now) const { return hears(set, now) && hears_back(set, now); }
	// does a question to it also go through others (relay.cpp). When it does, relayed is now
	bool relay_due(const Settings &set, uint64_t now);
};

// The nodes a question from endpoint `self` to endpoint n also goes through, a node's question or a coordinator's: the
// first `most`, in the one order (protocol/order.h), of those that can hear n by what self knows, other than the two,
// heard from within failure_timeout_ms (Contact::alive): the node that last passed on to self a message from n
// (contact(n).through), and `near`, the nodes on the shards next to n's (the asker's directory or view: k·P of them,
// whatever N is). Evidence that x hears n: 2, it passed on to self a message from n within failure_timeout_ms, or
// hears(x) (a coordinator: x said it heard from n within failure_timeout_ms); 1, it is on a shard next to n's (shard(x):
// the shard self has endpoint x on, -1 for a coordinator; Layout::neighbours). Busy: not known of a relay.
std::vector<int> relays_to(const Layout &layout, const Settings &set, int self, int n, uint64_t now, int most, const std::vector<int> &near,
			   const std::function<const Contact &(int)> &contact, const std::function<int(int)> &shard,
			   const std::function<bool(int)> &hears = {});

// How an answer to a question goes, the same for a node's (Transport::answer) and a coordinator's (Coordinator::answer): the way its
// question came, through the node that passed it on (wrapped: a MsgKind::relay to `to`, which passes it on to the asker);
// one to a question that came directly goes directly, and also through others (`others`) when the asker does not hear
// this endpoint, as it shows (unheard(asker): Contact::unheard_long): across a one-way fault the asker's question comes
// directly, the answer does not go back directly, and a copy of the question that came through others may not be
// answered (what was sent for the first is in flight). Not held back as a question is (Contact::relay_due): an answer
// goes only to an endpoint that asked
struct AnswerRoute {
	int to = -1;
	bool wrapped = false;
	bool others = false;
};
AnswerRoute answer_route(const ReturnPath &asker, const Settings &set, const std::function<bool(int)> &unheard);

// its messages
Msg relay_wrap(Msg &&w, int to, const Msg &m);
bool relay_unwrap(const Msg &w, Msg &inner);

// The endpoint whose message a MsgKind::relay carries (the message inside's sender), -1 if w carries none. An endpoint's
// address goes with its messages: one a node passes on from a coordinator carries where the coordinator is, as the network
// of the node that passes it on learnt it from the coordinator's own messages, in the header's aux (a port; 0: not
// carried) and aux2 (an IPv4 address). They are the network's (runtime/endpoint.cpp; FakeNetwork::send and FakeNetwork::hand in
// the simulation): the protocol leaves them alone. So the node it goes to can send the coordinator what it would
// otherwise lose for want of the coordinator's address, the tokens it pushes across a one-way fault from the coordinator to
// it, from before it first heard the coordinator (or since it restarted).
int relayed_from(const Msg &w);
// the kind of the message a MsgKind::relay passes on (0: none)
MsgKind relayed_kind(const Msg &w);

}	// namespace protocol
