// Tests of the turn in which a node meets every other (protocol/evidence/peers.h, Peers::meet): one a poll period, each
// once in as many periods as there are others, those taken as absent too; and the next at once while the one asked
// last has not answered. Of the node of its shard a node may leave on (Peers::lower_answered): one of a lower id that
// answered it is on the shard, however long ago, until it is taken as absent, heard in a later life, or says otherwise.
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
		peers.hear(d, now, back, 0);	// (every node on shard 0)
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

// Node 3 of six, all on shard 0: it may leave on a node of a lower id that answered it is on shard 0, one at a time,
// however long ago that was; the answer is void once the node is taken as absent, is heard in a later life, or says it
// is on another shard or holds the role. Void, it is void for good: the node is to answer again
TEST(peers_leaves_on_a_lower_node_that_answered)
{
	World w(6, 3);
	uint64_t now = 10 * times.poll;
	// node x says it is on shard q (holding the role, or not), in its life of that incarnation, echoing a datagram of
	// this node's of that stamp (0: none)
	const auto says = [&](int32_t x, uint32_t incarnation, int32_t q, bool role, uint64_t echo) {
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ incarnation, (uint32_t)x + 1 }, now += 1000 };
		d.echo = Stamp{ w.peers.ev.life, echo };
		d.self.shard = q;
		d.self.role = role;
		bool back = false;
		w.peers.hear(d, now, back, 0);
	};
	CHECK(w.peers.lower_answered(0, now) == -1);
	// a node of a higher id answers; node 1 says it with no echo (a hint, not an answer): no ground
	says(5, 1, 0, false, now);
	says(1, 1, 0, false, 0);
	CHECK(w.peers.lower_answered(0, now) == -1);
	// node 1 answers: the node goes on it, of shard 0 alone, however long it is not heard again
	says(1, 1, 0, false, now);
	CHECK(w.peers.lower_answered(0, now) == 1 && w.peers.lower_answered(0, now + 100 * times.timeout) == 1 && w.peers.lower_answered(2, now) == -1);
	// node 2 answers too: one at a time, node 1 still
	says(2, 1, 0, false, now);
	CHECK(w.peers.lower_answered(0, now) == 1);
	// node 1 says it is on shard 1: void, and node 2 is taken as it is heard next
	says(1, 1, 1, false, now);
	CHECK(w.peers.lower_answered(0, now) == -1);
	says(2, 1, 0, false, now);
	CHECK(w.peers.lower_answered(0, now) == 2);
	// node 2 heard in a later life, before it echoes anything: void; its answer in that life stands
	says(2, 2, 0, false, 0);
	CHECK(w.peers.lower_answered(0, now) == -1);
	says(2, 2, 0, false, now);
	CHECK(w.peers.lower_answered(0, now) == 2);
	// node 2 takes the coordinator's role: void
	says(2, 2, 0, true, now);
	CHECK(w.peers.lower_answered(0, now) == -1);
	// node 0 answers, then is asked and does not answer for a timeout: taken as absent, void
	says(0, 1, 0, false, now);
	CHECK(w.peers.lower_answered(0, now) == 0);
	w.peers.ev.asking(0, now);
	now += times.timeout + times.poll;
	CHECK(w.peers.ev.absent(0, now) && w.peers.lower_answered(0, now) == -1);
	// the absence is undone with no word of node 0's (the network was cut): what it answered before stays void, though
	// it stands as it was; node 4, of a higher id, is heard meanwhile
	w.peers.forget_absences(now);
	says(4, 1, 0, false, now);
	CHECK(!w.peers.ev.absent(0, now) && w.peers.ev.answered(0) && w.peers.lower_answered(0, now) == -1);
	// ... until it answers again
	says(0, 1, 0, false, now);
	CHECK(w.peers.lower_answered(0, now) == 0);
	// taken as absent again, and heard again by an echo of a datagram before the one it did not answer: absent still
	w.peers.ev.asking(0, now);
	const uint64_t before = now - 1;
	now += times.timeout + times.poll;
	says(0, 1, 0, false, before);
	CHECK(w.peers.ev.absent(0, now) && w.peers.lower_answered(0, now) == -1);
	// this node is on shard 2 now: an answer of shard 0 is none
	says(1, 1, 0, false, now);
	CHECK(w.peers.lower_answered(0, now) == 1);
	Datagram d;
	d.from = 5;
	d.stamp = Stamp{ Life{ 1, 6 }, now += 1000 };
	bool back = false;
	w.peers.hear(d, now, back, 2);
	CHECK(w.peers.lower_answered(0, now) == -1 && w.peers.lower_answered(2, now) == -1);
}
