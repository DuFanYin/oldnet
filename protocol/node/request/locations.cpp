// Where a request's values can be, and a lost value (locations.h).
#include "protocol/node/request/locations.h"

#include <algorithm>

#include "protocol/node/values/lost.h"


namespace protocol {

// the nodes of locations() (of a checkpoint: its storage's), and whether the coordinators heard lately are of them too
static std::vector<int> nodes_of(const NodeRequest &c, const ValueName &n, const NodeContext &node, bool wide, bool &coordinators)
{
	coordinators = false;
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
	coordinators = from.coordinators;
	if (wide && r.may_be_lost(n))
		for (const auto &[x, p] : c.heard.peers.all())
			if (std::binary_search(p.retained_stages.begin(), p.retained_stages.end(), r.made_stage(n)))
				out.push_back(x);
	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

// with the coordinators heard lately, by number
static std::vector<int> with_coordinators(std::vector<int> v, const NodeRequest &c, const NodeContext &node)
{
	for (int cl : c.heard.coordinators.heard_within(node.now(), ms_ns(node.set.failure_timeout_ms)))
		v.insert(std::upper_bound(v.begin(), v.end(), cl), cl);
	v.erase(std::unique(v.begin(), v.end()), v.end());
	return v;
}

std::vector<int> locations(const NodeRequest &c, const ValueName &n, const NodeContext &node, bool wide)
{
	bool coordinators;
	std::vector<int> v = nodes_of(c, n, node, wide, coordinators);
	return coordinators ? with_coordinators(std::move(v), c, node) : v;
}

void Locations::evidence_is(const NodeRequest &c, const NodeContext &node)
{
	const Evidence e{ node.contacts.version(), node.directory.changes(), c.heard.peers.retained_changes(), node.shard };
	if (evidence != e) {
		evidence = e;
		drawn.clear();
		alive.clear();
	}
}

const std::vector<int> &Locations::of(const NodeRequest &c, const NodeContext &node, const ValueName &n, bool wide)
{
	bool coordinators;
	if (n.kind == v_checkpoint)
		return now = nodes_of(c, n, node, wide, coordinators);
	evidence_is(c, node);
	const ValueRoles::Sources from = node.roles().sources(n, wide);
	const Key k{ from.stages, from.shards, from.coordinators, wide && node.roles().may_be_lost(n) ? node.roles().made_stage(n) : -1, wide };
	auto it = drawn.find(k);
	if (it == drawn.end())
		it = drawn.emplace(k, nodes_of(c, n, node, wide, coordinators)).first;
	if (!from.coordinators)
		return it->second;
	return now = with_coordinators(it->second, c, node);
}

const std::vector<int> &Locations::alive_of(const NodeRequest &c, const NodeContext &node, const ValueName &n)
{
	auto alive_only = [&](std::vector<int> v) {
		std::erase_if(v, [&](int x) { return !node.layout.is_node(x) || !node.contacts.alive(x); });
		return v;
	};
	bool coordinators;
	if (n.kind == v_checkpoint)
		return now = alive_only(nodes_of(c, n, node, true, coordinators));
	evidence_is(c, node);
	const ValueRoles::Sources from = node.roles().sources(n, true);
	const Key k{ from.stages, from.shards, from.coordinators, node.roles().may_be_lost(n) ? node.roles().made_stage(n) : -1, true };
	auto it = alive.find(k);
	if (it == alive.end()) {
		auto d = drawn.find(k);
		if (d == drawn.end())
			d = drawn.emplace(k, nodes_of(c, n, node, true, coordinators)).first;
		it = alive.emplace(k, alive_only(d->second)).first;
	}
	return it->second;
}

// value n of request c is lost (lost.h), by the answers of its locations that are alive
static bool value_lost(const NodeRequest &c, const ValueName &n, Locations &places, const NodeContext &node,
		       const std::map<ValueName, IncomingValue> &incoming)
{
	const std::vector<int> &v = places.alive_of(c, node, n);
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
