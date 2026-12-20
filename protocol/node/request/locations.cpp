// Where a request's values can be, and a lost value (locations.h).
#include "protocol/node/request/locations.h"

#include <algorithm>

#include "protocol/node/values/lost.h"


namespace protocol {

std::vector<int> locations(const NodeRequest &c, const ValueName &n, const NodeContext &node, bool wide)
{
	const uint64_t now = node.now();
	if (n.kind == v_checkpoint)	// the locations, first or wide
		return c.heard.start.locations(n, node, attempt_start(c.attempt()));
	const ValueRoles r = node.roles();
	const ValueRoles::Sources from = r.sources(n, wide);
	std::vector<int> out;
	auto add = [&](const std::vector<int> &v) { out.insert(out.end(), v.begin(), v.end()); };
	for (int32_t g : from.stages)
		add(node.directory.ready_on_stage(g));
	for (int32_t q : from.shards)
		add(node.directory.ready_on(q));
	if (from.coordinators)
		for (int cl : c.heard.coordinators.heard_within(now, ms_ns(node.set.failure_timeout_ms)))
			out.push_back(cl);
	if (wide && r.may_be_lost(n))
		for (const auto &[x, p] : c.heard.peers.all())
			if (std::binary_search(p.retained_stages.begin(), p.retained_stages.end(), r.made_stage(n)))
				out.push_back(x);
	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

// value n of request c is lost (lost.h), by the answers of its locations that are alive
static bool value_lost(const NodeRequest &c, const ValueName &n, const NodeContext &node, const std::map<ValueName, IncomingValue> &incoming)
{
	const uint64_t now = node.now();
	std::vector<int> v = locations(c, n, node, true);
	std::erase_if(v, [&](int x) { return !node.layout.is_node(x) || !node.contacts.alive(x, now); });
	if (n.kind == v_checkpoint) {	// every location that is alive has said it has not
		const auto k = incoming.find(n);
		return checkpoint_lost(n, v, c.heard.answers, k != incoming.end() ? &k->second : nullptr);
	}
	return lost(n, v, node.directory, node.roles(), c.heard.answers);
}

std::optional<ValueName> lost_value(const NodeRequest &c, const NodeContext &node, const std::map<ValueName, IncomingValue> &incoming)
{
	for (const ValueName &n : c.wait().values())
		if (!c.wait().lost() && value_lost(c, n, node, incoming))
			return n;
	return std::nullopt;
}

}	// namespace protocol
