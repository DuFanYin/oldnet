// The request's client's role, as this node takes it over and holds it (client_role.h).
#include "protocol/node/request/client_role.h"

#include "protocol/succession.h"

using namespace base;

namespace protocol {

bool ClientRole::due(const KvCacheRequest &c) const
{
	return !c.over && c.shape.has_request() && !membership.holds_client(c.id) &&
	       node.clock.reached(c.clients.takes_over_at(ms_ns(node.set.gone_ms), poll_round_ns(node.lay, link, node.set)));
}

ClientStart ClientRole::start(const KvCacheRequest &c) const
{
	ClientStart s;
	s.req_id = c.id;
	s.request = c.shape.request();
	s.request.tokens = c.values.tokens_in_order(c.shape.M());
	s.attempt = c.attempt;
	s.common = c.common;
	return s;
}

std::vector<int> ClientRole::lacked_from(const KvCacheRequest &c) const
{
	if (c.over || c.shape.has_request())
		return {};
	const uint64_t now = node.now();
	std::vector<int> whom = c.clients.heard_within(now, ms_ns(node.set.gone_ms));
	if (whom.empty() && node.shard >= 0)
		for (int x : node.directory.holders(node.shard))
			if (x != node.id && node.contacts.there(x, now))
				whom.push_back(x);
	return whom;
}

bool ClientRole::yields_to(const KvCacheRequest &c, int src) const
{
	return node.lay.is_client(src) && membership.holds_client(c.id) && succession_before(c.id, node.lay.device_of(src), node.id);
}

}	// namespace protocol
