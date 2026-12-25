// What a node knows of the others: what it heard of each (Evidence); who is where, and what each storage holds (its
// roster, which says whom to ask), with the turn in which it meets every other node, so that the rosters come to be the
// same; the coordinators heard, and the one it follows; and of which nodes what is heard changed since it was last
// gone through. It knows nothing of the values nor
// of a request's run: what a node said of a lane it keeps as it was said.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/evidence/evidence.h"
#include "protocol/evidence/roster.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace protocol {

class Peers {
public:
	Peers(int32_t id, const Layout &layout, const Terms &terms, const Timing &times, Graph &graph)
		: ev(times, terms.link, layout.N, terms.lanes), roster(id, layout, times, terms.link, graph), serial((size_t)layout.N), id(id), layout(layout), order_asked(terms.order_asked), requesters_heard(terms.requesters_heard), graph(graph),
		  again(times.ask_again(terms.link)), stride(stride_of(id, layout.N))
	{
	}
	Evidence ev;
	Roster roster;		// who is where: whom to ask, and no evidence of anything
	// the node's own lanes, as what is heard is read by them: what each is told, its own record, its request's terms
	struct Lane {
		const Told *told;
		const LaneRecord *rec;
		const RequestTerms *terms;
	};
	std::vector<Lane> lanes;	// by lane
	// node x's record of lane k's request (at_start: x is not told of it; none: it said nothing fresh of the lane)
	const LaneRecord *fresh_record(int32_t x, int k, uint64_t now) const { return ev.fresh_record(x, k, lanes[(size_t)k].told->admission, now); }

	// ---- what comes in (peers.cpp)
	// A datagram of another endpoint is heard: what it says of itself and of the lanes replaces what it said before
	// (Evidence::heard), what it tells of the roster is taken (back: a datagram is to go back to it now for that,
	// Roster::heard), and of which nodes what is heard changed is noted (changed). The nodes that were taken as
	// absent by a silence the network's cut had a part in, and are as ones never asked from here
	std::vector<int32_t> hear(const Datagram &d, uint64_t now, bool &back);
	// every node taken as absent is as one never asked (Evidence::forget_absences): them, noted as changed
	std::vector<int32_t> forget_absences(uint64_t now);
	void period(uint64_t now);	// a poll period's: what walks the nodes heard
	// Whom it asks about itself, a poll period's (ask(x): x is asked, then and there, so that who is looked at next is
	// seen as asked): a node of its shard q; a coordinator it has not heard of lately (to be heard again or found
	// absent; one taken as absent, once a timeout); with no coordinator believed, the nodes before it in the order,
	// whatever they said before: whether one of them can take the role decides whether it may
	template <class Ask> void probe(int32_t q, uint64_t now, Ask ask)
	{
		std::vector<int32_t> on;
		if (q >= 0)
			for (int32_t x : graph.nodes_on(q))
				if (x != id)
					on.push_back(x);
		if (!on.empty())
			ask(on[probe_turn++ % on.size()]);
		for (const auto &[x, w] : coordinators)
			if (x != id && !ev.fresh(x, now) && ev.ask_due(x, now))
				ask(x);
		if (coordinator(now) < 0)
			for (int32_t x : preds())
				ask(x);
	}
	// the requester of a lane's request is not heard: whether it is to be asked now (never heard, it is judged from now)
	bool requester_due(const Told &t, uint64_t now);
	// ---- every other node met in turn. A change of the roster comes to whoever speaks with one that has it
	// (roster.h); so that it comes to every node, whoever holds the coordinator's role, or no one, a node asks another
	// about itself once a poll period, in an order of its own that has every other node: those taken as absent too, for
	// one of them that is there again, or was never away but for the network's cut, is found by being asked and by
	// nothing else. While the node asked last has not answered for as long as an answer takes, the next is asked at
	// once, not a period on.
	// The node to ask now (-1: none), a poll period begun or not; and the stamp of the datagram that asked it
	int32_t meet(uint64_t now, bool period);
	void met_by(uint64_t stamp) { met_stamp = stamp; }

	// ---- the coordinators. The nodes heard holding the role, until heard without it (believed until taken as absent):
	// the shard each would have this node on (-1: none)
	std::map<int32_t, int32_t> coordinators;
	// What a node keeps of the others at most, as its budget counts it (Node::held_most): what it heard of each
	// (Evidence), its roster, and of each node its entry among the coordinators heard
	static constexpr uint64_t coordinator_held = 48;
	static uint64_t held_most(const Layout &layout, const Terms &t)
	{
		return Evidence::held_most(layout, t) + Roster::held_most(layout, t) + (uint64_t)layout.N * coordinator_held;
	}
	bool heard_by_others = false;	// a node it hears believes a coordinator (others_hear: a poll period's)
	uint64_t born = 0;
	bool listened = false;		// it has had a timeout since it began to hear a coordinator in, or a requester, having
					// heard of none, takes it as the coordinator
	// TakeOver, but that the node can be spared: no coordinator believed (none heard, or each taken as absent), by it or
	// by any node it hears (others_hear, as it found it at the last poll period), and it has listened; each of the
	// nodes just before it in the order heard or absent, and unable to take the role itself
	bool take_over_ok(uint64_t now) const
	{
		if (!listened || heard_by_others || coordinator(now) >= 0)
			return false;
		for (int32_t x : preds()) {
			if (ev.absent(x, now))
				continue;
			const Entry *e = ev.fresh_entry(x, now);
			if (!e || (!e->self.role && e->self.spare))
				return false;
		}
		return true;
	}
	// a coordinator heard that is before this node in the order (-1: none): one that holds the role steps down for it
	int32_t coordinator_before(uint64_t now) const
	{
		const int32_t c = coordinator(now);
		return c >= 0 && order_of(c, layout.N) < order_of(id, layout.N) ? c : -1;
	}
	// how long ago node x was heard (a timeout: not within one)
	uint64_t heard_ago(int32_t x, uint64_t now) const
	{
		const Entry *e = ev.fresh_entry(x, now);
		return e ? now - e->echo : ev.timeout;
	}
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

	// ... each with its record of lane k's request, those that said one; since: only those that said it after they
	// heard a datagram of this node's later than that stamp (0: whenever): their answers to what it asked since
	std::vector<std::pair<int32_t, const LaneRecord *>> records_on(int32_t q, int k, uint64_t now, uint64_t since = 0) const
	{
		std::vector<std::pair<int32_t, const LaneRecord *>> out;
		for (int32_t x : mates(q, now))
			if (const LaneRecord *r = fresh_record(x, k, now)) {
				if (const Heard *h = since ? ev.fresh_said(x, k, now) : nullptr; since && (!h || h->echo <= since))
					continue;
				out.emplace_back(x, r);
			}
		return out;
	}
	bool lower_on(int32_t q, uint64_t now) const	// ... one of them has a lower id
	{
		const std::vector<int32_t> on = mates(q, now);
		return std::any_of(on.begin(), on.end(), [&](int32_t x) { return x < id; });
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
	// ... taken, with those that turned by time alone; and each node's count of them goes up (serial)
	std::vector<Changed> take_changed(uint64_t now)
	{
		std::vector<Changed> heard = std::exchange(changed, {});
		for (int32_t x : ev.turned(now))
			heard.push_back(Changed{ x });
		for (const Changed &h : heard)
			if (layout.is_node(h.x))
				serial[(size_t)h.x]++;
		return heard;
	}
	std::vector<uint32_t> serial;	// by node: counts those changes, as the node settles (what is kept of a node's word is made anew past it)
	// The endpoints heard since the node last settled, whether what they said changed anything or not (hear): what
	// one answered to an ask of a given time (Evidence::answered) turns by its next word, the same as before or not
	std::vector<int32_t> spoke;
	std::vector<int32_t> take_spoke() { return std::exchange(spoke, {}); }
	uint32_t probe_turn = 0;	// its turn through the nodes of its shard, one asked about itself a poll period

private:
	const int32_t id;
	const Layout &layout;
	const int32_t order_asked;
	const int requesters_heard;
	Graph &graph;
	// Its order through the other nodes: from the one after it, by a stride of its own that has no divisor in common
	// with their number, so that as many poll periods take it to each of them once. Another node's stride is another:
	// who meets whom is as good as drawn, and what one node has comes to all in a few times the logarithm of their
	// number of periods, not in its square root (the nodes all a step on each period would carry it a period's step
	// farther each time)
	static uint32_t stride_of(int32_t id, int32_t nodes);
	const uint64_t again;		// what an answer takes
	const uint32_t stride;
	uint32_t meet_turn = 0;
	int32_t met = -1;		// the node asked last in that turn (-1: none, or it answered)
	uint64_t met_at = 0, met_stamp = 0;	// ... when, and by the datagram of which stamp
};

}	// namespace protocol
