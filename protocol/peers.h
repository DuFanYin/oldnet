// What a node knows of the others: what it heard of each (Evidence); who is on which shard, and who holds what it made
// on a shard it left (written into the graph's tables here, and nowhere else); the coordinators heard, and the one it
// follows; and of which nodes what is heard changed since it was last gone through. It knows nothing of the values nor
// of a request's run: what a node said of a lane it keeps as it was said.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/evidence.h"
#include "protocol/graph.h"
#include "protocol/layout.h"
#include "protocol/settings.h"

namespace protocol {

class Peers {
public:
	Peers(int32_t id, const Layout &layout, const Terms &terms, const Timing &times, Graph &graph)
		: ev(times, terms.link, layout.N, terms.lanes), serial((size_t)layout.N), id(id), layout(layout), order_asked(terms.order_asked), graph(graph)
	{
	}
	Evidence ev;

	// ---- who is where. Node x is on shard q (-1, or holding the coordinator's role: on none); a node not on its home is
	// a guest of its shard
	void on_shard(int32_t x, int32_t q, bool role)
	{
		if (layout.is_node(x) && x != id && graph.place(x, role ? -1 : q))
			placed++;
	}
	// node x holds values it made on these shards, with KV caches it let go of, and on no other: as its records say
	void holds_of(int32_t x, const std::vector<int32_t> &shards)
	{
		if (layout.is_node(x) && graph.holders(x, shards))
			placed++;
	}
	// ... or on this one too, as the coordinator tells
	void holds_on(int32_t x, int32_t q)
	{
		if (x != id && graph.holder(x, q))
			placed++;
	}
	uint64_t placed = 0;	// counts the changes of who is on which shard and who holds what, as the graph has them

	// ---- the coordinators. The nodes heard holding the role, until heard without it (believed until taken as absent):
	// the shard each would have this node on (-1: none)
	std::map<int32_t, int32_t> coordinators;
	bool heard_by_others = false;	// a node it hears believes a coordinator (others_hear: a poll period's)
	uint64_t born = 0;
	bool listened = false;		// it has had a timeout since it began to hear a coordinator in, or a requester, having
					// heard of none, takes it as the coordinator
	// the first in the order of the coordinators heard (-1: none)
	int32_t coordinator(uint64_t now) const
	{
		int32_t c = -1;
		for (const auto &[x, w] : coordinators)
			if (x != id && !ev.absent(x, now) && (c < 0 || order_of(x, layout.N) < order_of(c, layout.N)))
				c = x;
		return c;
	}
	// the shard that one would have this node on (-1: none, or no coordinator)
	int32_t wish(uint64_t now) const
	{
		const int32_t c = coordinator(now);
		return c >= 0 ? coordinators.at(c) : -1;
	}
	// A node it hears believes a coordinator: one cut off from the coordinator, or that has not heard it again since,
	// hears those that have. It walks every node heard: once a poll period, a take-over waiting that much more at most
	bool others_hear(uint64_t now) const
	{
		return std::any_of(ev.seen.begin(), ev.seen.end(), [&](const auto &s) {
			const auto &[x, e] = s;
			return layout.is_node(x) && x != id && e.self.coordinator != id && ev.fresh(x, now) && ev.follows_one_there(e, now);
		});
	}
	// the nodes just before it in the order of the role
	std::vector<int32_t> preds() const
	{
		std::vector<int32_t> out;
		const int32_t mine = order_of(id, layout.N);
		for (int32_t k = std::max(0, mine - order_asked); k < mine; k++)
			out.push_back(at_order(k, layout.N));
		return out;
	}
	// the other nodes on shard q, heard
	std::vector<int32_t> mates(int32_t q, uint64_t now) const
	{
		std::vector<int32_t> out;
		for (int32_t x : graph.nodes_on(q))
			if (const Entry *e = x == id ? nullptr : ev.fresh_entry(x, now); e && e->self.shard == q && !e->self.role)
				out.push_back(x);
		return out;
	}

	// ---- what changed. The nodes of which what is heard changed since the node last settled, as they said it
	// (Evidence::heard) or as the absences were forgotten; those that turned by time alone come with them as it settles
	// (Evidence::turned). Of what: of every lane (lane -1); or of one lane, and there the steps whose parts and sums it
	// may hold or make otherwise (Graph::steps_other)
	struct Changed {
		int32_t x;
		int lane = -1;
		Steps steps = Steps::all();
	};
	std::vector<Changed> changed;
	std::vector<uint32_t> serial;	// by node: counts those changes, as the node settles (what is kept of a node's word is made anew past it)
	uint32_t probe_turn = 0;	// its turn through the nodes of its shard, one asked about itself a poll period

private:
	const int32_t id;
	const Layout &layout;
	const int32_t order_asked;
	Graph &graph;
};

}	// namespace protocol
