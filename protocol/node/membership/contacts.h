// What this node heard from each node and coordinator, and sent them (contacts.cpp): the evidence that one is alive, that
// it hears this node and this node hears it, and through which node it was heard. Transport sends by it; the node's
// facts read it (node_context.h).
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "protocol/layout.h"
#include "protocol/node/base/node_log.h"
#include "protocol/relay.h"
#include "protocol/settings.h"

namespace protocol {

// The node's contacts (Contacts): what it heard from each node and from each other endpoint it heard from (a coordinator,
// a requester), and sent them (Contact, relay.h): the evidence that one is alive, that it hears this node and this node
// hears it (the evidence table: "a node is suspect", "a node has failed"), and through which node it was heard. Another
// endpoint not heard of for Settings::expire_s goes. The directory has the other nodes' records; this, what came from them and went to them.
// Whether a node is alive is an explicit state, which the events change, as asking it shows: heard from, alive; asked a
// question and not heard from since for failure_timeout_ms, as an event begins (judge), failed. A node not asked stays
// as it was last heard: silence alone says nothing, as what is pushed to a node or told it is not answered. So a node
// that depends on another without asking it (it sends it what it makes, it shares its shard) asks it for its record
// when it is silent (probes_due). Its version grows as it changes, and only then: what is concluded of the nodes alive
// holds while it is the same.
class Contacts {
public:
	// log: where its changes are traced (DeclareFailed, HeardAgain; none: not traced)
	Contacts(const Layout &layout, const Settings &set, NodeLog *log = nullptr)
		: layout(layout), set(set), log(log), nodes(layout.N), alive_(layout.N, not_heard), asked_at(layout.N, 0),
		  probed_at(layout.N, 0), in_sending(layout.N, 0)
	{
	}

	// endpoint n's (a node's, or another's: a coordinator's or a requester's; one not heard from has none, a contact of
	// nothing heard)
	const Contact &of(int n) const;
	// node n is alive: heard from, and not asked since without being heard from for failure_timeout_ms
	bool alive(int n) const { return alive_[n] == present; }
	uint64_t version() const { return version_; }	// how often whether a node is alive changed
	// endpoint n heard from directly within the last two poll periods (Contact::hears); endpoint n does not hear this node,
	// as it shows (Contact::unheard_long)
	bool hears(int n, uint64_t now) const;
	bool unheard_long(int n, uint64_t now) const { return of(n).unheard_long(set, now); }

	// a message from from.src: through whom (from.via), whether it hears this node
	void heard_from(const ReturnPath &from, bool heard_you, uint64_t now);
	// an event begins at `now`: the nodes asked a question failure_timeout_ms before it and not heard from since have failed
	void judge(uint64_t now);
	// a message to endpoint n, directly (of another endpoint: one heard from)
	void sent_to(int n, uint64_t now);
	// a question to endpoint n, directly or only through others: of a node alive not asked since it was last heard from,
	// the time to hear from it begins
	void asked(int n, bool directly, uint64_t now);
	// does a question to endpoint n also go through others (Contact::relay_due). Of an endpoint not heard from, a
	// contact is made, of nothing heard
	bool relay_due(int n, uint64_t now);
	// The nodes alive to ask for their records now (taken as asked for them now): of those it sent a message directly in
	// the last poll period, and its shard's (mates), each it has not heard from for two poll periods and has not asked
	// since; and each it asked a question a poll period ago or more, not heard from since, whose record it has not asked
	// for since (not every question has an answer; this one has, from a node alive, within the time to hear from it)
	std::vector<int> probes_due(const std::vector<int> &mates, uint64_t now);
	// the other endpoints not heard of for Settings::expire_s go
	void expire_others(uint64_t now);

private:
	enum : char { not_heard, present, failed };
	const Layout &layout;
	const Settings &set;
	NodeLog *log;
	std::vector<Contact> nodes;	// by node
	std::map<int, Contact> others_;	// by endpoint: the coordinators and requesters
	std::vector<char> alive_;	// by node: not heard from, present, failed
	std::vector<uint64_t> asked_at;	// by node: its first question since it was last heard from (0: none)
	std::set<std::pair<uint64_t, int>> due;	// (asked_at, node) of each node with one
	std::vector<uint64_t> probed_at;	// by node: when its record was last asked for (probes_due)
	std::vector<int> sending;	// the nodes it sent a message directly lately (probes_due prunes it)
	std::vector<char> in_sending;	// ... by node
	uint64_t version_ = 0;
};

}	// namespace protocol
