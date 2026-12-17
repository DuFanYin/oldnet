// Getting there (transport.cpp): what this node heard from each node and client and sent them (Contacts), and, by it,
// how a message gets to one (Transport). Every part of the node sends through Transport; it calls none of them.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/directory.h"
#include "protocol/node/node_clock.h"
#include "protocol/relay.h"
#include "protocol/settings.h"

struct ProtocolTest;	// what the protocol's tests set that no event sets as they need it (tests/protocol/harness.h)

namespace protocol {

// The node's contacts (Contacts): what it heard from each node and from each other endpoint it heard from (a client,
// a requester), and sent them (Contact, relay.h): the evidence that one is there, that it hears this node and this node
// hears it (the evidence table: "a node is quiet", "a node is gone"), and through which node it was heard. Another
// endpoint not heard of for Settings::expire_s goes. The directory has the other nodes' records; this, what came from them and went to them.
class Contacts {
public:
	Contacts(const Layout &lay, const Settings &set) : lay(lay), set(set), nodes(lay.N) {}

	// endpoint n's (a node's, or another's: a client's or a requester's; one not heard from has none, a contact of
	// nothing heard)
	const Contact &of(int n) const;
	// node n heard from within the time to find a node gone (Contact::there)
	bool there(int n, uint64_t now) const { return nodes[n].there(set, now); }
	// endpoint n heard from directly within the last two poll periods (Contact::hears)
	bool hears(int n, uint64_t now) const;
	// the other endpoints heard from (clients, requesters), by number
	const std::map<int, Contact> &others() const { return others_; }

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
	friend struct ::ProtocolTest;
	const Layout &lay;
	const Settings &set;
	std::vector<Contact> nodes;	// by node
	std::map<int, Contact> others_;	// by endpoint: the clients and requesters
};

// The node's transport (Transport): one message to an endpoint, as a datagram or reliably, saying whether this node hears
// it; a question also through third nodes, and an answer back the way its question came (relay.h); a message passed on
// through this node; a value in pieces, alone or in turn with others, with its parity; and the node's link up as it
// reckons it (Uplink), what waits for it going behind the rest at its pace (a checkpoint's or a whole state's pieces: on
// its way, node_states.cpp).
class Transport {
public:
	Transport(const Layout &lay, const Link &link, const Settings &set, int id, NodeNetwork &net, const NodeClock &clock,
		  Contacts &contacts, const Directory &directory, const int &shard)
		: up(link), lay(lay), link(link), set(set), id(id), net(net), clock(clock), contacts(contacts),
		  directory(directory), shard(shard)
	{
	}

	// a message from this node, of request req in attempt `attempt` (0: of none), its client heard from client_age
	// seconds ago, rounded up (the age a node passes on: RequestClients::age)
	Msg msg(MsgKind k, uint32_t req = 0, uint64_t attempt = 0, uint16_t client_age = 0) const;

	// On its way: its two ends as it reckons them (link.h): what it sends, and what of it waits to go behind the rest;
	// what comes to it in pieces, asked a window at a time
	Uplink up;
	void to(int n, Msg &&m, bool reliable);
	bool hears(int n) const;
	std::vector<int> relays(int n, int most);
	int relay_for(int n);
	bool relay_due_to(int n);
	void ask_to(int n, Msg &&m);
	void answer(const ReturnPath &asker, Msg &&m, bool reliable);
	bool relay_msg(Msg &m, Msg &inner);
	size_t send_given(const BulkId &g, int through, const MsgHeader &h, const std::vector<char> &data, const PullItem *w,
			  bool *waiting = nullptr);
	void pace();
	size_t send_pieces(int x, const Msg &m, const PullItem *w, size_t *pieces = nullptr);
	size_t send_these(int x, std::vector<Msg> &&ps);
	size_t send_run(int x, PieceRun r, size_t *pieces = nullptr);
	size_t relay_pieces(int r, int x, const std::vector<Msg> &ps);
	struct InTurn {		// a value sent in turn with others (send_in_turn) to a node, its parity after all: its
		int to;		// header and its bytes (alive while it is sent)
		const MsgHeader *h;
		const std::vector<char> *data;
		bool parity;	// where it goes with its parity (parity_to): of a value in pieces, sent after all
	};
	void send_in_turn(const std::vector<InTurn> &to);

private:
	const Layout &lay;
	const Link &link;
	const Settings &set;
	const int id;
	NodeNetwork &net;
	const NodeClock &clock;
	Contacts &contacts;
	const Directory &directory;	// a node's shard: whom to ask through (relays)
	const int &shard;		// this node's, said in what it sends
};

}	// namespace protocol
