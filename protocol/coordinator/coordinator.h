// The coordinator's role, on the node that holds it, from the moment it takes it over until it steps down: whom it
// polls and when, and the request it takes in to admit. It decides nothing of a request under way: how its steps come is
// the nodes' own to do, each by its log and the others'. It reads what the node heard of the others (Evidence) and the
// lanes as they are told, and changes nothing of the node's: what it admits, who holds the lanes joins (Node::tell), as it
// would what another coordinator decided.
#pragma once
#include <cstdint>
#include <format>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "protocol/evidence/evidence.h"
#include "protocol/evidence/sender.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/owner.h"
#include "protocol/io/network.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/values.h"

namespace protocol {

class Coordinator {
public:
	// node `id` takes the role over at `now`: every node is told at once, so that it is heard before another would take
	// the role over
	Coordinator(int32_t id, const Layout &layout, const Evidence &ev, NodeNetwork &net, uint64_t now);

	// A lane is told what a coordinator decides, and this one did not decide it: another holds the role too, or held
	// it since, and decided it by nodes this one may take as absent (a cut healed, and what is told came across it
	// before they were heard)
	static bool decided_by_another(const Told &before, const Told &told) { return told.admission != before.admission; }
	std::set<int32_t> poll_now;		// told at once what it just decided: polled as the node settles
	// A request it takes in, to admit it: until then it owns the request itself, asked of whoever has it (Owner), by no
	// lane's section
	struct Intake final : Owner {
		RequestId request;
		Values values;			// the request itself, once it has come
		Reading reading() const override { return Reading{ -1, &no_told }; }
		uint64_t held_bytes() const override { return in.held_bytes() + values.bytes(); }
		bool holds(const Name &n) const override { return values.get(n) != nullptr; }
		bool asks() const override { return !values.get(request_name(request)); }
		void say_wants(const Sources &, const std::vector<Peers::Changed> &) override { in.say({ Want{ request_name(request) } }); }
		bool takes(const Name &n) const override { return request == n.request; }
		std::string waits(uint64_t now) const override { return std::format("; takes request {} in", request.str()) + in.waits(now); }
		void put(const Name &, std::vector<char> &&bytes) override
		{
			if (!bytes.empty())	// (an empty one is none: it is asked for again)
				values.put(request_name(request), std::move(bytes), Values::Kept::run);
		}
	};
	std::optional<Intake> intake;

	// The polls due at `now`: every node once each half timeout, a few at a time, a tick's share of a period's polls.
	// poll(x): node x is polled. One that does not answer is asked again as any node asked is
	// (Evidence::repeat_unanswered_asks), until heard or taken as absent: what it decides waits for them
	// (Evidence::settled_on)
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
	// What it tells an endpoint, with what every datagram of its node carries (first: the lane said first; -1: a
	// requester's own, else in turn): to a requester, that its request is done and every node there knows (over). Who
	// is where it tells as any node does, by its roster
	// (most: the bytes its header may take)
	Datagram tells(Sender &sender, int32_t x, int first, uint64_t now, size_t most = datagram_bytes) const;
	void poll(Sender &sender, int32_t x, uint64_t now) const;	// ... and x is asked about itself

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
	const Layout &layout;
	const Evidence &ev;
	NodeNetwork &net;	// (its log)
	void tell_all();	// every node is told at once what it just decided, and asked
	uint32_t poll_at = 0;	// its turn through the nodes
	uint64_t poll_time = 0;	// ... the time its polls have reached
	int32_t turn = -1;	// the requester whose request it took in last: of several that wait, the next

	const Told *waiting(int32_t x, const std::vector<const Told *> &lanes, uint64_t now) const;	// requester x's request, if it waits for a lane
	int free_lane(const std::vector<const Told *> &lanes, uint64_t now) const;	// a lane a request that waits may go into
};

}	// namespace protocol
