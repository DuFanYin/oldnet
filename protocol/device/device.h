// The protocol of one device (protocol-wide: docs/protocol.md): its link up, which everything the device sends waits for
// (protocol/link.h); the coordinators it holds (CoordinatorRoles); its node, which takes a request's coordinator role on
// the device and gives it up (CoordinatorRoleHost). Each part is given the others it calls as it is made, here, in that
// order: what holds a device's protocol holds it whole or not at all. The runtime and the simulation each make one
// for a device, give it events, and read its parts.
#pragma once
#include <cstdint>

#include "protocol/device/coordinator_roles.h"
#include "protocol/io.h"
#include "protocol/link.h"
#include "protocol/node/node.h"

namespace protocol {

struct Device {
	// node `id`'s device; node_net, coordinator_net: its two endpoints' ways out (the node's, Layout::coordinator_of's)
	Device(const Layout &l, const Link &k, const Settings &s, int id, NodeNetwork &node_net, NodeNetwork &coordinator_net,
	       ComputeSide &c, NodeStorage &st)
		: up(k), roles(l, s, id, coordinator_net, up, [this](uint64_t t, uint32_t r) { node.coordinator_ended(t, r); }),
		  node(l, k, s, id, node_net, up, c, st, roles)
	{
	}
	Device(const Device &) = delete;
	Device &operator=(const Device &) = delete;

	// Events: a message to one of its endpoints (its node's or its coordinators'); a tick (at least every node.tick_ns());
	// the time it asked to be woken at (NodeNetwork::wake_at, either endpoint's): what waits for its link up goes on
	void message(int endpoint, uint64_t t, Msg &&m)
	{
		if (node.layout.is_coordinator(endpoint))
			roles.message(t, std::move(m));
		else
			node.message(t, std::move(m));
	}
	void tick(uint64_t t)
	{
		node.tick(t);
		roles.tick(t);
	}
	void woken(uint64_t t) { node.woken(t); }

	Uplink up;
	CoordinatorRoles roles;
	Node node;
};

}	// namespace protocol
