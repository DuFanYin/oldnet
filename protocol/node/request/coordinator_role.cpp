// The request's coordinator's role, as this node takes it over and holds it (coordinator_role.h).
#include "protocol/node/request/coordinator_role.h"

#include "protocol/succession.h"


namespace protocol {

bool CoordinatorRole::due(KvCacheRequest &c, const std::function<bool()> &spare) const
{
	return !c.over && c.shape.has_request() && !assignment.holds_coordinator(c.id) &&
	       c.coordinators.takes_over(node.now(), ms_ns(node.set.failure_timeout_ms), poll_round_ns(node.layout, link, node.set), spare);
}

CoordinatorStart CoordinatorRole::start(const KvCacheRequest &c) const
{
	CoordinatorStart s;
	s.request_id = c.id;
	s.request = c.shape.request();
	s.request.tokens = c.values.tokens_in_order(c.shape.M());
	s.attempt = c.attempt;
	s.completed_checkpoint = c.completed_checkpoint;
	return s;
}

std::vector<int> CoordinatorRole::lacked_from(const KvCacheRequest &c) const
{
	if (c.over || c.shape.has_request())
		return {};
	const uint64_t now = node.now();
	std::vector<int> whom = c.coordinators.heard_within(now, ms_ns(node.set.failure_timeout_ms));
	if (whom.empty() && node.shard >= 0)
		for (int x : node.directory.ready_on(node.shard))
			if (x != node.id && node.contacts.alive(x, now))
				whom.push_back(x);
	return whom;
}

bool CoordinatorRole::steps_down_to(const KvCacheRequest &c, int src) const
{
	return node.layout.is_coordinator(src) && assignment.holds_coordinator(c.id) && succession_before(c.id, node.layout.device_of(src), node.id);
}

}	// namespace protocol
