// What a node knows of the others: what it heard of each (Evidence); who is where, and what each storage holds (its
// roster, which says whom to ask), with the turn in which it meets every other node, so that the rosters come to be the
// same; who is with it on its shard, and the shard with no node it is to go to; and of which nodes what is heard changed since it was last gone through. It knows nothing of the values nor
// of a request's run: what a node said of its lane it keeps as it was said.
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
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
	// told: what the node's own lane is told, as what is heard is read by it
	Peers(int32_t id, const Layout &layout, const Terms &terms, const Timing &times, Graph &graph, const Told &told)
		: ev(times, terms.link, layout.N), roster(id, layout, times, terms.link, graph), id(id), layout(layout), order_asked(terms.order_asked), requesters_heard(terms.requesters_heard), graph(graph), told(told),
		: ev(times, terms.link, layout.N), roster(id, layout, times, terms.link, graph), id(id), layout(layout), requesters_heard(terms.requesters_heard), graph(graph), request(request),
		  again(times.ask_again(terms.link)), stride(stride_of(id, layout.N))
	{
	}
	Evidence ev;
	Roster roster;		// who is where: whom to ask, and no evidence of anything

	// ---- what comes in (peers.cpp)
	// A datagram of another endpoint is heard: what it says of itself and of its lane replaces what it said before
	// (Evidence::heard), what it tells of the roster is taken (back: a datagram is to go back to it now for that,
	// every node taken as absent is as one never asked (Evidence::forget_absences): them, noted as changed
	std::vector<int32_t> forget_absences(uint64_t now);
	// Roster::heard), and of which nodes what is heard changed is noted (changed); those that were taken as absent by a
	// silence the network's cut had a part in are as ones never asked from here
	void hear(const Datagram &d, uint64_t now, bool &back);
	void period(uint64_t now);	// a poll period's: the requesters not heard for a timeout forgotten
	// the requester of the lane's request is not heard: whether it is to be asked now (never heard, it is judged from now)
	bool requester_due(uint64_t now);
	// ---- every other node met in turn. A change of the roster comes to whoever speaks with one that has it
	// (roster.h), and how long ago each node was alive to whoever is told it (Datagram::ago); so that both come to every
	// node, whoever is there, a node meets another once a meeting period, in an order of its own that has every other
	// node: those gone too, for one of them that is there again, or was never away but for the network's cut, is found
	// by being asked and by nothing else. A meeting is three words: it asks; the other answers, with its column; it
	// answers that with its own. So each column comes with an echo of what the one that hears it said a moment before,
	// and serves both. While the node asked last has not answered for as long as an answer takes, the next is asked at
	// once, not a period on.
	// The node to ask now (-1: none), a meeting period begun or not; and the stamp of the datagram that asked it
	int32_t meet(uint64_t now, bool period);
	void met_by(uint64_t stamp) { met_stamp = stamp; }
	// a datagram heard is the answer of the node being met, the first of it: this node's column is to go back to it, and
	// the meeting is over
	bool met_answers(const Datagram &d)
	{
		if (met < 0 || d.from != met || d.ago.empty() || d.echo.t < met_stamp)
			return false;
		met = -1;
		return true;
	}

	// ---- its place on its shard, and the shards with no node on them. Where the others are is as the roster has it, and
	// whether they are there as whoever heard them last says (Evidence::gone): both come to every node alike, so that all
	// of them work out the same without a word about it. That it may leave its own shard is not left to those: it goes on
	// a word of the node that stays.
	// Of the nodes there on shard q with a lower id than its own, the lowest (-1: none: it is the lowest there, and does
	// not leave); and the lowest that said itself, last it answered, that it is on q: on its word it may leave. So each
	// shard's lowest node stays, and one that leaves went on a lower one's word, that one on a lower one's still if it
	// left too: no move empties a shard, however old the words, but by a fault of one of those nodes after its word. And
	// whether another there on q has q's weights in its storage, whatever its id
	struct Mates {
		int32_t lowest = -1, said = -1;
		bool stored = false;
		// The first copy of its shard's weights is this node's to pull: what waits for the shard waits for that one
		bool first_copy() const { return !stored && lowest < 0; }
	};
	Mates mates(int32_t q, uint64_t now) const;
	// the shard with no node there on it that this node is matched to (to_vacant_shards; -1: none)
	int32_t vacancy(uint64_t now) const;

	// What a node keeps of the others at most, as its budget counts it (Node::held_most): what it heard of each
	bool listened = false;		// it has had a timeout since it began to hear a coordinator in, or a requester, having
					// heard of none, takes it as the coordinator
	// (Evidence), and its roster
	static uint64_t held_most(const Layout &layout, const Terms &t) { return Evidence::held_most(layout, t) + Roster::held_most(layout, t); }
	// ---- what changed. The nodes of which what is heard changed since the node last settled, as they said it
	// (Evidence::heard) or as the absences were forgotten; those that turned by time alone come with them as it settles
	// (Evidence::turned)
	std::vector<int32_t> changed;
	// ... taken, with those that turned by time alone, and those that are gone or gone no more since: the pairing goes
	// by these (Graph::gone: a node not known alive for a timeout is not there, whoever heard it last)
	std::vector<int32_t> take_changed(uint64_t now)
	{
		std::vector<int32_t> heard = std::exchange(changed, {});
		for (int32_t x : ev.turned(now))
			heard.push_back(x);
		for (int32_t x : ev.went(now))
			if (x != id) {
				graph.gone(x, ev.taken_gone(x));
				heard.push_back(x);
			}
		return heard;
	}

private:
	const int32_t id;
	const Layout &layout;
	const int requesters_heard;
	Graph &graph;
	const Told &told;
	// Its order through the other nodes: from the one after it, by a stride of its own that has no divisor in common
	// with their number, so that as many meeting periods take it to each of them once. Another node's stride is another:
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
