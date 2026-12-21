// The coordinators a device holds (the coordinator's role, protocol/succession.h). Its node asks it to hold a request's coordinator
// (CoordinatorRoleHost::coordinator_begins: the node has left its shard) and to hold it no more (the node steps down). It makes each
// from what the node has of the request, gives each the messages to the device's coordinator endpoint (Layout::coordinator_of)
// of its request and its ticks, and ends one that is done (Coordinator::told_done), telling the node (ended: Node::coordinator_ended).
// The runtime and the simulation each drive one beside the device's node, alike: how a node and the coordinators its
// device holds go together is written here once.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>

#include "protocol/coordinator/coordinator.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/settings.h"

namespace protocol {

class CoordinatorRoles final : public CoordinatorRoleHost {
public:
	// node: the device's; net: its coordinator endpoint's way out; up: the device's link up, its node's too; ended: the
	// node told that a coordinator it held ended by itself
	CoordinatorRoles(const Layout &l, const Settings &s, int node, NodeNetwork &net, Uplink &up,
			 std::function<void(uint64_t, uint32_t)> ended)
		: layout(l), set(s), node(node), net(net), up(up), ended(std::move(ended))
	{
	}

	// the node's asks (CoordinatorRoleHost)
	void coordinator_begins(uint64_t t, CoordinatorStart &&s) override;
	void coordinator_ends(uint64_t t, uint32_t request_id) override;
	// Events: a message to the device's coordinator endpoint; a tick (at least every tick_ns)
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);

	// the coordinators it holds, by request: what the simulation and the runtime read
	const std::map<uint32_t, std::unique_ptr<Coordinator>> &coordinators() const { return coordinators_; }
	// The simulation's: what it gives each coordinator it makes (Coordinator::simulation), and each as it ends, before it goes
	// (what it did, counted)
	Coordinator::Simulation *simulation = nullptr;
	std::function<void(const Coordinator &)> ending;

	const Layout &layout;
	const Settings &set;
	const int node;

private:
	void end(const Coordinator &c, const char *why);

	NodeNetwork &net;
	Uplink &up;
	std::function<void(uint64_t, uint32_t)> ended;
	std::map<uint32_t, std::unique_ptr<Coordinator>> coordinators_;
	uint64_t now = 0;
};

}	// namespace protocol
