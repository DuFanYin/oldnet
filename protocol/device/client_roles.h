// The clients a device holds (the client's role, protocol/succession.h). Its node asks it to hold a request's client
// (ClientRoleHost::client_begins: the node has left its shard) and to hold it no more (the node yields). It makes each
// from what the node has of the request, gives each the messages to the device's client endpoint (Layout::client_of)
// of its request and its ticks, and ends one that is done (Client::told_done), telling the node (ended: Node::client_ended).
// The runtime and the simulation each drive one beside the device's node, alike: how a node and the clients its
// device holds go together is written here once.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>

#include "protocol/coordinator/client.h"
#include "protocol/io.h"
#include "layout/layout.h"
#include "protocol/msg.h"
#include "protocol/settings.h"

namespace protocol {

class ClientRoles final : public ClientRoleHost {
public:
	// node: the device's; net: its client endpoint's way out; ended: the node told that a client it held ended by itself
	ClientRoles(const Layout &l, const Settings &s, int node, NodeNetwork &net, std::function<void(uint64_t, uint32_t)> ended)
		: lay(l), set(s), node(node), net(net), ended(std::move(ended))
	{
	}

	// the node's asks (ClientRoleHost)
	void client_begins(uint64_t t, ClientStart &&s) override;
	void client_ends(uint64_t t, uint32_t req_id) override;
	// Events: a message to the device's client endpoint; a tick (at least every tick_ns)
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }

	// the clients it holds, by request: what the simulation, the runtime and the tests read
	const std::map<uint32_t, std::unique_ptr<Client>> &clients() const { return clients_; }
	// The simulation's: each client as it is made, before it starts (its Client::simulation set), and as it ends, before
	// it goes (what it did, counted)
	std::function<void(Client &)> made;
	std::function<void(const Client &)> ending;

	const Layout &lay;
	const Settings &set;
	const int node;

private:
	void end(const Client &c, const char *why);

	NodeNetwork &net;
	std::function<void(uint64_t, uint32_t)> ended;
	std::map<uint32_t, std::unique_ptr<Client>> clients_;
	uint64_t now_ = 0;
};

}	// namespace protocol
