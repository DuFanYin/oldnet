// The coordinator's role, on the node that holds it, from the moment it takes it over until it steps down: whom it
// polls and when, the shard it would have each node on, what it decides of a lane's request, and the request it takes
// in to admit. It reads what the node heard of the others (Evidence) and the lanes as they are told, and changes
// nothing of the node's: what it decides of a lane it writes into a copy of what the lane is told, which who holds the
// lanes joins (Node::tell), as it would what another coordinator decided.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/evidence.h"
#include "protocol/fetch.h"
#include "protocol/graph.h"
#include "protocol/io.h"
#include "protocol/rules.h"
#include "protocol/settings.h"
#include "protocol/values.h"

namespace protocol {

class Role {
public:
	// node `id` takes the role over at `now`: every node is told at once, so that it is heard before another would take
	// the role over
	Role(int32_t id, const Self &self, const Layout &layout, const Terms &terms, const Evidence &ev, const Graph &graph, NodeNetwork &net,
	     uint64_t now);

	std::map<int32_t, int32_t> wishes;	// node -> the shard it would have it on
	std::set<int32_t> poll_now;		// told at once what it just decided: polled as the node settles
	struct Intake {				// a request it takes in, to admit it
		RequestId request;
		Fetch fetch;
		Values values;			// the request itself, once it has come
	};
	std::optional<Intake> intake;

	// The polls due at `now`: every node once each half timeout, a few at a time, a tick's share of a period's polls.
	// poll(x): node x is polled. One that does not answer is asked again as any node asked is
	// (Evidence::repeat_unanswered_asks), until heard or taken as absent: what it decides waits for them
	// (Evidence::settled)
	template <class Poll> void polls_due(uint64_t now, Poll poll)
	{
		const uint64_t every = std::max<uint64_t>(1, ev.timeout / 2 / (uint64_t)layout.N);
		int k = 0;
		for (; poll_time + every <= now && k < layout.N; k++) {
			poll_time += every;
			const int32_t x = (int32_t)(poll_at++ % (uint32_t)layout.N);
			if (x != id)
				poll(x);
		}
		if (k == layout.N)
			poll_time = now;
	}
	// what a poll of node x tells it besides: the nodes not on their home ...
	std::vector<Guest> guests_for(int32_t x, uint64_t now) const { return near(x, graph.guests(), now); }
	// ... and those that hold what they made on a shard with a KV cache they let go of, as their records say: who lacks
	// a value made there asks them too. The coordinator counts such a value as held (View::stage_made), so it starts no
	// attempt for it: whoever is to take the value must come to know of whom
	std::vector<Guest> holders_for(int32_t x, uint64_t now) const { return near(x, graph.holders(), now); }

	// What it reaches is feasible: a request can be answered there. The fresh nodes are as many as the shards (a node
	// serves one shard at a time; this one holds the role), and each shard's weights, and the tables of each stage that
	// reads any, are in the storage of one of them, this one's among them, as each says of its own (Self::storage: a
	// storage emptied since the start holds none). It cannot tell nodes that are gone from nodes it is cut off from,
	// so what says that something is not there (a shard with no node, a shard stalled, no later admission) it says
	// only of a feasible reach: where a shard cannot be served the request is not answered whatever it decides, and
	// what it decided there would only take the nodes on the other side of the cut back
	bool feasible(uint64_t now) const;
	// What it decides of a lane's request, written into `told` (the lane's, as it is told): Advance, the low watermark;
	// and, settled (every node heard of the lane, or absent) and its reach feasible, Recompute. steps, K: the request's;
	// believed: every fresh node's word of the lane, the node's own among them
	struct Decided {
		uint64_t checkpoints_completed = 0, recomputations = 0;
	};
	Decided decide_on(Told &told, const RequestSteps &steps, int K, std::vector<Believed> &&believed, bool settled, uint64_t now);
	// Assign: a shard no node serves is given one that can be spared, of a shard served by two, the storage of which
	// holds it if one does; by what the nodes say now alone
	void assign(uint64_t now);
	// Admission: a request that waits goes into a free lane, under an epoch later than any (lanes: what each lane is
	// told). Whether anything came of it; admitted: the lane, what it is told from now on, and the request itself
	struct Admitted {
		int lane = -1;
		Told told;
		std::vector<char> request;
	};
	bool admit(const std::vector<const Told *> &lanes, uint64_t now, std::optional<Admitted> &admitted);

private:
	const int32_t id;
	const Self &self;	// what its node says of itself
	const Layout &layout;
	const Terms &terms;
	const Evidence &ev;
	const Graph &graph;
	NodeNetwork &net;	// (its log)
	uint32_t poll_at = 0;	// its turn through the nodes
	uint64_t poll_time = 0;	// ... the time its polls have reached
	int32_t turn = -1;	// the requester whose request it took in last: of several that wait, the next

	std::vector<Guest> near(int32_t x, const std::map<int32_t, std::set<int32_t>> &by_shard, uint64_t now) const;
	const Told *waiting(int32_t x, const std::vector<const Told *> &lanes, uint64_t now) const;	// requester x's request, if it waits for a lane
};

}	// namespace protocol
