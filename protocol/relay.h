// The relay feature, the same for nodes and clients (relay.cpp): what an endpoint heard from another and sent
// it (Link), whether a question to it also goes through others and through which, and the messages that pass on.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "protocol/layout.h"
#include "protocol/msg.h"

// What an endpoint heard from another, and sent it: a node's of every node (DirectoryEntry) and of the clients
// heard from (NodeProtocol::client_links), a client's of every node (ClientProtocol::links)
struct Link {
	uint64_t heard = 0;		// the last message of any kind from it (0: none)
	uint64_t direct = 0;		// ... that came directly, not passed on by a third node
	uint64_t unheard = 0;		// when this endpoint first sent it a message directly since it last said
					// it heard this endpoint directly (0: none since)
	uint64_t relayed = 0;		// when a question to it was last also sent through others

	// a message from it: directly, or passed on by a third node; heard_you: it said it heard this endpoint (HEARD)
	void heard_from(uint64_t now, bool directly, bool heard_you)
	{
		heard = now;
		if (directly)
			direct = now;
		if (directly && heard_you)
			unheard = 0;
	}
	// a message to it, directly
	void sent_to(uint64_t now)
	{
		if (!unheard)
			unheard = now;
	}
	// heard from within the time to find a node gone
	bool there(const Layout &lay, uint64_t now) const { return heard && now - heard <= lay.ns(lay.set.gone_ms); }
	// heard from directly within the last two poll periods (what is sent to it says so: HEARD)
	bool hears(const Layout &lay, uint64_t now) const { return direct && now - direct <= 2 * lay.ns(lay.set.poll_ms); }
	// does a question to it also go through others (relay.cpp); since: when the asker started; is_there: whether
	// the asker takes it to be there. When it does, relayed is now
	bool relay_due(const Layout &lay, uint64_t now, uint64_t since, bool is_there);
};

// The nodes a question from endpoint `self` to endpoint n also goes through, a node's question or a client's: up to
// `most` of the nodes other than the two that are there by what self heard of them (link(x), x a node), at random
std::vector<int> relays_to(const Layout &lay, int self, int n, uint64_t now, int most, uint64_t &rng,
			   const std::function<const Link &(int)> &link);

// its messages
Msg relay_wrap(Msg &&w, int to, const Msg &m);
bool relay_unwrap(const Msg &w, Msg &inner);
