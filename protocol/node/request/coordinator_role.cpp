// The request's coordinator's role, as this node takes it over and holds it (coordinator_role.h).
#include "protocol/node/request/coordinator_role.h"

#include "protocol/succession.h"


namespace protocol {

bool CoordinatorRole::can_take_over(const NodeRequest &c) const
{
	return !c.over() && c.shape().has_request() && !assignment.holds_coordinator(c.id());
}

CoordinatorStart CoordinatorRole::start(const NodeRequest &c) const
{
	CoordinatorStart s;
	s.request_id = c.id();
	s.request = c.shape().request();
	s.request.tokens = c.values().tokens_in_order(c.shape().M());
	s.attempt = c.attempt();
	s.completed_checkpoint = c.heard.completed_checkpoint.step();
	return s;
}

bool CoordinatorRole::steps_down_to(const NodeRequest &c, int src) const
{
	return node.layout.is_coordinator(src) && assignment.holds_coordinator(c.id()) && succession_before(c.id(), node.layout.device_of(src), node.id);
}

}	// namespace protocol
