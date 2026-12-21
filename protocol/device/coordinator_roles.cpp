#include "protocol/device/coordinator_roles.h"

#include <format>
#include <string>

namespace protocol {

void CoordinatorRoles::coordinator_begins(uint64_t t, CoordinatorStart &&s)
{
	now = t;
	const uint32_t r = s.request_id;
	if (coordinators_.count(r))
		return;
	auto c = std::make_unique<Coordinator>(layout, set, net, up, layout.coordinator_of(node), std::move(s));
	c->simulation = simulation;
	net.log(std::format("coordinator {}: request {}: begins on node {} with {} tokens, attempt {}", c->id, r, node,
			    c->tokens().out().size(), attempt_count(c->attempt())));
	c->start(t);
	coordinators_[r] = std::move(c);
}

void CoordinatorRoles::coordinator_ends(uint64_t t, uint32_t request_id)
{
	now = t;
	auto it = coordinators_.find(request_id);
	if (it == coordinators_.end())
		return;
	end(*it->second, "steps down");
	coordinators_.erase(it);
}

// to the coordinator of its request: every message to a coordinator endpoint names it (the nodes' records and what they pass on
// too); one of a request whose coordinator the device does not hold (any more) goes nowhere
void CoordinatorRoles::message(uint64_t t, Msg &&m)
{
	now = t;
	auto it = coordinators_.find(m.h.request_id);
	if (it != coordinators_.end())
		it->second->message(t, std::move(m));
}

// every coordinator's tick; one that is done goes, its node told
void CoordinatorRoles::tick(uint64_t t)
{
	now = t;
	for (auto it = coordinators_.begin(); it != coordinators_.end();) {
		it->second->tick(t);
		if (it->second->told_done()) {
			const uint32_t r = it->first;
			end(*it->second, "done");
			it = coordinators_.erase(it);
			if (ended)
				ended(t, r);
		} else
			++it;
	}
}

// a coordinator about to go (why: done, steps down): what it did, logged and counted (ending)
void CoordinatorRoles::end(const Coordinator &c, const char *why)
{
	net.log(std::format("coordinator {}: request {}: ends on node {} ({}): attempt {}, {} recomputations, {} assigns", c.id,
			    c.request_id, node, why, attempt_count(c.attempt()), c.counts().recomputations.size(), c.counts().assigns));
	if (ending)
		ending(c);
}

}	// namespace protocol
