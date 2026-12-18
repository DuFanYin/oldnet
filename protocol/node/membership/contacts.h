// What this node heard from each node and coordinator, and sent them (contacts.cpp): the evidence that one is alive, that
// it hears this node and this node hears it, and through which node it was heard. Transport sends by it; the node's
// facts read it (node_context.h).
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/layout.h"
#include "protocol/relay.h"
#include "protocol/settings.h"

namespace protocol {

// The node's contacts (Contacts): what it heard from each node and from each other endpoint it heard from (a coordinator,
// a requester), and sent them (Contact, relay.h): the evidence that one is alive, that it hears this node and this node
// hears it (the evidence table: "a node is suspect", "a node has failed"), and through which node it was heard. Another
// endpoint not heard of for Settings::expire_s goes. The directory has the other nodes' records; this, what came from them and went to them.
class Contacts {
public:
	Contacts(const Layout &layout, const Settings &set) : layout(layout), set(set), nodes(layout.N) {}

	// endpoint n's (a node's, or another's: a coordinator's or a requester's; one not heard from has none, a contact of
	// nothing heard)
	const Contact &of(int n) const;
	// node n heard from within failure_timeout_ms (Contact::alive)
	bool alive(int n, uint64_t now) const { return nodes[n].alive(set, now); }
	// endpoint n heard from directly within the last two poll periods (Contact::hears)
	bool hears(int n, uint64_t now) const;

	// a message from from.src: through whom (from.via), whether it hears this node
	void heard_from(const ReturnPath &from, bool heard_you, uint64_t now);
	// a message to endpoint n, directly (of another endpoint: one heard from)
	void sent_to(int n, uint64_t now);
	// does a question to endpoint n also go through others (Contact::relay_due); since: when this node started. Of a
	// endpoint not heard from, a contact is made, of nothing heard
	bool relay_due(int n, uint64_t now, uint64_t since);
	// the other endpoints not heard of for Settings::expire_s go
	void expire_others(uint64_t now);

private:
	const Layout &layout;
	const Settings &set;
	std::vector<Contact> nodes;	// by node
	std::map<int, Contact> others_;	// by endpoint: the coordinators and requesters
};

}	// namespace protocol
