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

Locations::Key Locations::key_of(const ValueName &n, bool wide) const
{
	const ValueRoles r = node.roles();
	ValueRoles::Sources from = r.sources(n, wide);
	return { std::move(from.stages), std::move(from.shards), from.coordinators, wide && r.may_be_lost(n) ? r.made_stage(n) : -1, wide };
}

const std::vector<int> &Locations::of(const ValueName &n, bool wide)
{
	if (n.kind == v_checkpoint)
		return checkpoint = locations(c, n, node, wide);
	const Key k = key_of(n, wide);
	auto it = drawn.find(k);
	if (it == drawn.end())
		it = drawn.emplace(k, locations(c, n, node, wide)).first;
	return it->second;
}

const std::vector<int> &Locations::alive_of(const ValueName &n)
{
	auto alive_only = [&](std::vector<int> v) {
		const uint64_t now = node.now();
		std::erase_if(v, [&](int x) { return !node.layout.is_node(x) || !node.contacts.alive(x, now); });
		return v;
	};
	if (n.kind == v_checkpoint)
		return checkpoint = alive_only(locations(c, n, node, true));
	const Key k = key_of(n, true);
	auto it = alive.find(k);
	if (it == alive.end())
		it = alive.emplace(k, alive_only(of(n, true))).first;
	return it->second;
}

// value n of request c is lost (lost.h), by the answers of its locations that are alive
static bool value_lost(const NodeRequest &c, const ValueName &n, Locations &places, const NodeContext &node,
		       const std::map<ValueName, IncomingValue> &incoming)
{
	const std::vector<int> &v = places.alive_of(n);
	if (n.kind == v_checkpoint) {	// every location that is alive has said it has not
		const auto k = incoming.find(n);
		return checkpoint_lost(n, v, c.heard.answers, k != incoming.end() ? &k->second : nullptr);
	}
	return lost(n, v, node.directory, node.roles(), c.heard.answers);
}

std::optional<ValueName> lost_value(const NodeRequest &c, Locations &places, const NodeContext &node,
				    const std::map<ValueName, IncomingValue> &incoming)
{
	for (const ValueName &n : c.wait().values())
		if (!c.wait().lost() && value_lost(c, n, places, node, incoming))
			return n;
	return std::nullopt;
}

}	// namespace protocol
