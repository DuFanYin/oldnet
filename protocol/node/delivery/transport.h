// Delivery: the transport (transport.cpp), how a message gets to an endpoint (Transport), by what this node heard from each
// (Contacts, contacts.h). Every part of the node sends through Transport; it calls none of them.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/membership/contacts.h"
#include "protocol/node/membership/directory.h"
#include "protocol/node/base/node_clock.h"
#include "protocol/relay.h"
#include "protocol/settings.h"

namespace protocol {

// The node's transport (Transport): one message to an endpoint, a datagram, saying whether this node hears
// it; a question also through third nodes, and an answer back the way its question came (relay.h); a message passed on
// through this node; a value in pieces, with its parity; all of it through the device's link up (Uplink, which the
// coordinators the device holds share), what waits for it going behind the rest at its pace (a checkpoint's or a KV
// cache's pieces: on its way, node_kv_cache.cpp).
class Transport {
public:
	Transport(const Layout &layout, const Link &link, const Settings &set, int id, NodeNetwork &net, Uplink &up,
		  const NodeClock &clock, Contacts &contacts, const Directory &directory, const int &shard)
		: up(up), layout(layout), link(link), set(set), id(id), net(net), clock(clock), contacts(contacts),
		  directory(directory), shard(shard)
	{
	}

	// a message from this node, of the request `tag` says (none: of no request)
	Msg msg(MsgKind k, const RequestTag &tag = {}) const;

	// In flight: the device's link up (link.h), which its coordinators send through too: everything it sends waits
	// there and leaves at the link's pace
	Uplink &up;
	void to(int n, Msg &&m);
	std::vector<int> relays(int n, int most);
	int relay_for(int n);
	bool relay_due_to(int n);
	void ask_to(int n, Msg &&m);
	void answer(const ReturnPath &asker, Msg &&m);
	size_t answer_run(const ReturnPath &asker, const PieceRun &run, size_t *pieces);
	void ask_via(int via, int x, Msg &&m);
	bool relay_msg(Msg &m, Msg &inner);
	size_t send_given(const BulkId &g, int through, const MsgHeader &h, const std::vector<char> &data, const PullItem *w,
			  bool *waiting = nullptr);
	void pace();
	size_t send_these(int x, std::vector<Msg> &&ps);
	size_t send_run(int x, PieceRun r, size_t *pieces = nullptr);
	size_t relay_pieces(int r, int x, const std::vector<Msg> &ps);

private:
	void stamp(int n, MsgHeader &h, uint64_t now);	// as from this node, saying whether it hears n; sent to n now
	const Layout &layout;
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
