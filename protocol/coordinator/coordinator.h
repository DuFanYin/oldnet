// The coordinator's role, on the node that holds it, from the moment it takes it over until it steps down: whom it
// polls and when, the shard it would have each node on, what it decides of a lane's request, and the request it takes
// in to admit. It reads what the node heard of the others (Evidence) and the lanes as they are told, and changes
// nothing of the node's: what it decides of a lane it writes into a copy of what the lane is told, which who holds the
// lanes joins (Node::tell), as it would what another coordinator decided.
#pragma once
#include <cstdint>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "protocol/evidence/evidence.h"
#include "protocol/evidence/sender.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/owner.h"
#include "protocol/base/graph.h"
#include "protocol/io/network.h"
#include "protocol/coordinator/rules.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/values.h"

namespace protocol {

class Coordinator {
public:
	// node `id` takes the role over at `now`: every node is told at once, so that it is heard before another would take
	// the role over
	Coordinator(int32_t id, const Self &self, const Layout &layout, const Terms &terms, const Evidence &ev, const Graph &graph, NodeNetwork &net,
	     uint64_t now);

	std::map<int32_t, int32_t> wishes;	// node -> the shard it would have it on
	// A lane is told what a coordinator decides, and this one did not decide it: another holds the role too, or held
	// it since, and decided it by nodes this one may take as absent (a cut healed, and what is told came across it
	// before they were heard)
	static bool decided_by_another(const Told &before, const Told &told)
	{
		return told.admission != before.admission || told.completed != before.completed || told.completing != before.completing || told.attempt != before.attempt ||
		       told.watermark != before.watermark;
	}
	// what the role keeps at most, as a node's budget counts it (Node::held_most): of each node, its wish
	static constexpr uint64_t wish_held = 48;
	static uint64_t held_most(const Layout &layout) { return (uint64_t)layout.N * wish_held; }
	std::set<int32_t> poll_now;		// told at once what it just decided: polled as the node settles
	// A request it takes in, to admit it: until then it owns the request itself, asked of whoever has it (Owner), by no
	// lane's section. retention: the steps whose values a node keeps (the group's)
	struct Intake final : Owner {
		explicit Intake(int retention) : retention(retention) {}
		const int retention;
		RequestId request;
		Values values;			// the request itself, once it has come
		Reading reading() const override { return Reading{ -1, &no_told, retention }; }
		uint64_t held_bytes() const override { return in.held_bytes() + values.bytes(); }
		bool holds(const Name &n) const override { return values.get(n) != nullptr; }
		bool asks() const override { return !values.get(request_name(request)); }
		const std::vector<Want> &wants(const Sources &, const std::vector<Peers::Changed> &, const std::vector<int32_t> &, bool &same) override
		{
			wanted = { Want{ request_name(request) } };
			same = listed(in, wanted);
			return wanted;
		}
		bool takes(const Name &n) const override { return request == n.request; }
		std::string waits(uint64_t now) const override { return std::format("; takes request {} in", request.str()) + in.waits(now); }
		void put(const Name &, std::vector<char> &&bytes) override
		{
			if (!bytes.empty())	// (an empty one is none: it is asked for again)
				values.put(request_name(request), std::move(bytes), Values::Kept::run);
		}

	private:
		std::vector<Want> wanted;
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
	// What it tells an endpoint of the others, with what every datagram of its node carries (first: the lane said first;
	// -1: a requester's own, else in turn): the nodes not on their home, and those that hold what they made on a shard
	// they left, a few at a time. A node and a requester alike: either asks them for what it lacks. And a
	// node, who stores something of its shard besides those the layout has store it (storing_for)
	Datagram tells(Sender &sender, int32_t x, int first, uint64_t now) const;
	void poll(Sender &sender, int32_t x, uint64_t now) const;	// ... and x is asked about itself
	// ... and those that hold what they made on a shard with a KV cache they let go of, as their records say: who lacks
	// a value made there asks them too. The coordinator counts such a value as held (View::stage_made), so it starts no
	// attempt for it: whoever is to take the value must come to know of whom
	std::vector<Guest> holders_for(int32_t x, uint64_t now) const { return near(x, graph.holders(), now); }
	// ... and, a few at a time, those whose storage holds weights or checkpoints of its shard (the one it is wished onto,
	// if it is onto one) that the layout does not have them hold, and that are not on it: they were once, and left. The
	// coordinator counts such copies (feasible, View::new_start), and who is to take them hears of itself its shard's
	// nodes and its neighbours' alone
	std::vector<Guest> storing_for(int32_t x, uint64_t now) const;

	// What it decides of a lane's request, written into `told` (the lane's, as it is told): Advance, the low watermark;
	// and, settled (every node heard of the lane, or absent) and its reach feasible, Recompute. It goes by every fresh
	// node's word of the lane, its own node's among them (own: its record of the lane). steps, K: the request's.
	// stamp: its node's last stamp. The attempt's start is chosen by answers alone: the stall seen, every node is asked
	// at once, and the attempt begins once each node believed has said of the lane after that (a storage may have been
	// wiped since what its node said before: a start it holds no more would be taken by no node)
	struct Decided {
		uint64_t checkpoints_completed = 0, recomputations = 0;
	};
	Decided decide_on(int lane, Told &told, const LaneRecord &own, const RequestSteps &steps, int K, uint64_t now, uint64_t stamp);
	// since when, of its node's clock, it asks every node what its storage holds, to begin an attempt (0: it does not)
	uint64_t asking_since(int lane) const { return stall[(size_t)lane].stamp; }
	// Assign, whatever the requests: a shard no node serves is given one that can be spared, of a shard served by two,
	// the storage of which holds it if one does; by what the nodes say now alone, once each is heard or absent and its
	// reach is feasible
	void assign(uint64_t now);
	// A request that waits is taken in (intake) while a lane is free, and let go once it waits no more: whether either came
	// of it. It looks at the requesters alone, so that a request is on its way as soon as it is heard of (lanes: what
	// each lane is told)
	bool take_in(const std::vector<const Told *> &lanes, uint64_t now);
	// Admission, a decision as the others, of what every node says: the request it has taken in goes into a free lane,
	// under an epoch later than any. The lane, what it is told from now on, and the request itself (none: not yet)
	struct Admitted {
		int lane = -1;
		Told told;
		std::vector<char> request;
	};
	std::optional<Admitted> admit(const std::vector<const Told *> &lanes, uint64_t now);

	// The requests done that no node there still computes, of the requesters it hears (lanes: what each of its node's lanes
	// is told). The requester says its request is done until it is told so (tells): from then on whoever takes the role
	// over knows it, and without it no other may be left who does
	void find_over(const std::vector<const Told *> &lanes, uint64_t now);

private:
	std::set<RequestId> over;
	const int32_t id;
	const Self &self;	// what its node says of itself
	const Layout &layout;
	const Terms &terms;
	const Evidence &ev;
	const Graph &graph;
	NodeNetwork &net;	// (its log)
	void tell_all();	// every node is told at once what it just decided, and asked
	// a lane's stall as it was first seen: the attempt it is of, and the node's last stamp then (0: none seen)
	struct Seen {
		Attempt in;
		uint64_t stamp = 0;
	};
	std::vector<Seen> stall;	// by lane
	uint32_t poll_at = 0;	// its turn through the nodes
	uint64_t poll_time = 0;	// ... the time its polls have reached
	int32_t turn = -1;	// the requester whose request it took in last: of several that wait, the next

	// What it reaches is feasible: a request can be answered there. The fresh nodes are as many as the shards (a node
	// serves one shard at a time; this one holds the role), and each shard's weights, and the tables of each stage that
	// reads any, are in the storage of one of them, this one's among them, as each says of its own (Self::storage: a
	// storage emptied since the start holds none). It cannot tell nodes that are gone from nodes it is cut off from,
	// so what says that something is not there (a shard with no node, a shard stalled, no later admission) it says
	// only of a feasible reach: where a shard cannot be served the request is not answered whatever it decides, and
	// what it decided there would only take the nodes on the other side of the cut back
	bool feasible(uint64_t now) const;
	std::vector<Guest> near(int32_t x, const std::map<int32_t, std::set<int32_t>> &by_shard, uint64_t now) const;
	const Told *waiting(int32_t x, const std::vector<const Told *> &lanes, uint64_t now) const;	// requester x's request, if it waits for a lane
	int free_lane(const std::vector<const Told *> &lanes, uint64_t now) const;	// a lane a request that waits may go into
};

}	// namespace protocol
