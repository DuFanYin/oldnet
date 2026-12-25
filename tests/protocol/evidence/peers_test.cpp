// Tests of the turn in which a node meets every other (protocol/evidence/peers.h, Peers::meet): one a poll period, each
// once in as many periods as there are others, those taken as absent too; and the next at once while the one asked
// last has not answered.
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/evidence/peers.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const Timing times;

// node `id` of `nodes`, all on one shard
struct World {
	const Layout layout;
	const Terms terms = terms_of_layout();
	Graph graph{ layout, terms };
	Peers peers;
	const uint64_t again = times.ask_again(terms.link);
	World(int nodes, int32_t id) : layout(block_layout(1, 1, nodes, 1)), peers(id, layout, terms, times, graph) {}
	Terms terms_of_layout() const
	{
		Terms t;
		t.model = ModelShape(layout.G);
		return t;
	}
	// node x answers the datagram of this stamp
	void answers(int32_t x, uint64_t stamp, uint64_t now)
	{
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 1 }, now };
		d.echo = Stamp{ peers.ev.life, stamp };
		d.self.shard = layout.home(x);
		bool back = false;
		peers.hear(d, now, back);
	}
};

}	// namespace

// a poll period, a node: every other node once in as many periods as there are others, never itself, and again in the
// same order; a node taken as absent has its turn as any other
TEST(peers_meets_every_other_node_in_turn)
{
	World w(9, 4);
	uint64_t now = times.poll;
	// nodes 2 and 7 were asked and never answered: absent since
	w.peers.ev.asking(2, now);
	w.peers.ev.asking(7, now);
	now += times.timeout + times.poll;
	CHECK(w.peers.ev.absent(2, now) && w.peers.ev.absent(7, now) && !w.peers.ev.absent(3, now));
	std::vector<int32_t> first, second;
	for (int k = 0; k < 8; k++, now += times.poll)
		first.push_back(w.peers.meet(now, true));
	for (int k = 0; k < 8; k++, now += times.poll)
		second.push_back(w.peers.meet(now, true));
	CHECK(std::set<int32_t>(first.begin(), first.end()) == (std::set<int32_t>{ 0, 1, 2, 3, 5, 6, 7, 8 }));
	CHECK(second == first && w.peers.ev.absent(2, now) && w.peers.ev.absent(7, now));
	// another node's order is its own, and has every node but that one
	World other(9, 5);
	std::vector<int32_t> its;
	for (int k = 0; k < 8; k++)
		its.push_back(other.peers.meet(now + (uint64_t)k * times.poll, true));
	CHECK(std::set<int32_t>(its.begin(), its.end()) == (std::set<int32_t>{ 0, 1, 2, 3, 4, 6, 7, 8 }) && its != first);
	// two nodes: the other one, each period; one node: none
	World two(2, 1), one(1, 0);
	CHECK(two.peers.meet(now, true) == 0 && two.peers.meet(now + times.poll, true) == 0 && one.peers.meet(now, true) == -1 && one.peers.meet(now, false) == -1);
	// every number of nodes: each of the others once, whatever the node
	for (int nodes = 2; nodes <= 40; nodes++)
		for (int32_t id : { 0, nodes / 2, nodes - 1 }) {
			World any(nodes, id);
			std::set<int32_t> met;
			for (int k = 0; k < nodes - 1; k++)
				met.insert(any.peers.meet(now + (uint64_t)k * times.poll, true));
			CHECK((int)met.size() == nodes - 1 && !met.count(id) && *met.begin() >= 0 && *met.rbegin() < nodes);
		}
}

// the node asked last has not answered for as long as an answer takes: the next is asked then, not a poll period on. One
// that answered is not followed by another until the next period
TEST(peers_meets_the_next_while_one_does_not_answer)
{
	World w(9, 4);
	uint64_t now = 10 * times.poll;
	CHECK(w.peers.meet(now, false) == -1);	// (none asked yet: the period's first)
	const int32_t a = w.peers.meet(now, true);
	w.peers.met_by(now);
	CHECK(a >= 0 && w.peers.meet(now, false) == -1 && w.peers.meet(now + w.again - 1, false) == -1);
	now += w.again;
	const int32_t b = w.peers.meet(now, false);
	w.peers.met_by(now);
	CHECK(b >= 0 && b != a && w.peers.meet(now + 1, false) == -1);
	// that one answers: no other until a period begins
	w.answers(b, now, now + w.again / 2);
	CHECK(w.peers.meet(now + w.again, false) == -1 && w.peers.meet(now + 3 * w.again, false) == -1);
	const int32_t c = w.peers.meet(now + times.poll, true);
	w.peers.met_by(now + times.poll);
	CHECK(c >= 0 && c != b && c != a);
	// an echo of a datagram before the one that asked it is no answer
	w.answers(c, now, now + times.poll + 1);
	const int32_t d = w.peers.meet(now + times.poll + w.again, false);
	CHECK(d >= 0 && d != c);
}
