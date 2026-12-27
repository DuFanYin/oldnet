// Tests of the turn in which a node meets every other (protocol/evidence/peers.h, Peers::meet): one a poll period, each
// once in as many periods as there are others, those taken as absent too; and the next at once while the one asked
// last has not answered. Of the nodes with it on its shard on whose word it may leave (mates): those of a lower id
// that said they are on it, however long ago, while anyone knows them alive. And of the shard it is to go to
// (vacancy, shard_to_fill).
#include <cstdint>
#include <set>
#include <vector>

#include "protocol/evidence/peers.h"
#include "protocol/evidence/vacancies.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const Timing times;

// node `id` of `nodes`, all on one shard; or on the shards of so many stages, one each
struct World {
	const Layout layout;
	const Terms terms = terms_of_layout();
	const Env env;
	std::vector<int32_t> changed;	// the nodes of which what is heard changed, until taken
	Peers peers;
	const uint64_t again = times.ask_again(terms.link);
	World(int nodes, int32_t id, int stages = 1) : layout(block_layout(stages, 1, nodes, 1)), env(id, layout, terms, times, 0), peers(env, changed) {}
	Terms terms_of_layout() const
	{
		Terms t;
		t.model = ModelShape(layout.G);
		return t;
	}
	// node x answers the datagram of this stamp
	bool answers(int32_t x, uint64_t stamp, uint64_t now)	// (whether it is the answer of the node being met)
	{
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 1 }, now };
		d.echo = Stamp{ peers.ev.life, stamp };
		d.self.shard = layout.home(x);
		d.ago = peers.hearsay.ago(0, x, now);
		bool back = false;
		peers.hear(d, now, back);
		return peers.met_answers(d);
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
	// that one answers: no other until a period begins; and its answer is the meeting's once
	CHECK(!w.answers(a, now, now + 1) && w.answers(b, now, now + w.again / 2) && !w.answers(b, now, now + w.again / 2 + 1));
	CHECK(w.peers.meet(now + w.again, false) == -1 && w.peers.meet(now + 3 * w.again, false) == -1);
	const int32_t c = w.peers.meet(now + times.poll, true);
	w.peers.met_by(now + times.poll);
	CHECK(c >= 0 && c != b && c != a);
	// an echo of a datagram before the one that asked it is no answer
	CHECK(!w.answers(c, now, now + times.poll + 1));
	const int32_t d = w.peers.meet(now + times.poll + w.again, false);
	CHECK(d >= 0 && d != c);
}

// Node 3 of six, all on shard 0: it may leave on the word of a node of a lower id that it is on shard 0, however long ago
// it said so, while anyone knows it alive; not on one that said otherwise since, was heard in a later life
// without an answer, or is elsewhere by the roster; nor on what the roster says of one that said nothing
TEST(peers_leaves_on_a_lower_nodes_word)
{
	World w(6, 3);
	uint64_t now = 10 * times.poll;
	// node x says it is on shard q, in its life of that incarnation, echoing a datagram of
	// this node's of that stamp (0: none); with the column of how long ago each was alive, if any, and an entry
	const auto says = [&](int32_t x, uint32_t incarnation, int32_t q, uint64_t echo, std::vector<uint8_t> ago = {}, std::vector<Listing> entries = {}) {
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ incarnation, (uint32_t)x + 1 }, now += 1000 };
		d.echo = Stamp{ w.peers.ev.life, echo };
		d.self.shard = q;
		d.ago = std::move(ago);
		d.entries = std::move(entries);
		bool back = false;
		w.peers.hear(d, now, back);
	};
	const auto hears_for = [&](uint64_t time, const std::vector<uint8_t> &ago) {	// (node 5, a word each poll period)
		for (const uint64_t until = now + time; now < until;) {
			now += times.poll;
			says(5, 1, 0, now, ago);
		}
	};
	const auto with = [&] { return mates(w.env, w.peers.ev, w.peers.hearsay, w.peers.placement, w.peers.roster, 0, now, 0); };
	const auto lowest = [&] { return with().lowest; };
	const auto said = [&] { return with().said; };
	// the roster has them all on shard 0, and none of them is gone to one that heard no one yet: node 0 is the lowest, and none
	// said a word. A node of a higher id says it is there; node 1 says it with no echo (a hint, not an answer)
	CHECK(lowest() == 0 && said() == -1 && with().stored);
	says(5, 1, 0, now);
	says(1, 1, 0, 0);
	CHECK(lowest() == 0 && said() == -1);
	says(1, 1, 0, now);
	CHECK(lowest() == 0 && said() == 1);
	says(2, 1, 0, now);
	CHECK(said() == 1);
	// a timeout with node 5 alone heard, which knows node 1 alive of late, and neither 0 nor 2: node 1 is the lowest there,
	// and its word stands. The same with nobody that knows it alive: the lowest of a lower id is none
	hears_for(3 * times.timeout, { ago_unknown, 1, ago_unknown, 0, 0, 0 });
	CHECK(lowest() == 1 && said() == 1);
	hears_for(times.timeout, { ago_unknown, ago_unknown, ago_unknown, 0, 0, 0 });
	CHECK(lowest() == -1 && said() == -1 && with().stored);	// (nodes 4 and 5 are there, and store it)
	// known alive again by another, it is there again, and what it said last with it
	says(5, 1, 0, now, { ago_unknown, 0, ago_unknown, 0, 0, 0 });
	CHECK(lowest() == 1 && said() == 1);
	// it says it is on another shard, though the roster has it here still; back on it
	says(1, 1, 1, now);
	CHECK(lowest() == 1 && said() == -1);
	says(1, 1, 0, now);
	CHECK(said() == 1);
	// heard in a later life, before it echoes anything; then it answers in that life
	says(1, 1, 0, now);
	says(1, 2, 0, 0);
	CHECK(lowest() == 1 && said() == -1);
	says(1, 2, 0, now);
	CHECK(said() == 1);
	// its entry in the roster has it on no shard: whatever it said, it is not here
	says(5, 1, 0, now, {}, { Listing{ 1, Life{ 2, 2 }, 1, -1, {}, {} } });
	CHECK(lowest() == -1 && said() == -1);
	// the storages of 4 and 5 emptied: the first copy is its own to pull
	OffLayout none;
	none.lacks = 1;
	CHECK(!with().first_copy());
	says(5, 1, 0, now, {}, { Listing{ 4, Life{ 2, 5 }, 1, 0, none, {} }, Listing{ 5, Life{ 2, 6 }, 1, 0, none, {} } });
	CHECK(!with().stored && with().first_copy());
}

// Five nodes on two shards (0, 2 and 4; 1 and 3), node 2: while each shard has a node there it is to go nowhere. With nodes
// 1 and 3 gone it is to go to shard 1 or node 4 is, as the matching has it of what the roster says; and node 4 on no shard,
// it is node 2 alone
TEST(peers_vacancy)
{
	World w(5, 2, 2);
	uint64_t now = 10 * times.poll;
	const auto says = [&](std::vector<uint8_t> ago, std::vector<Listing> entries = {}) {	// (node 0)
		Datagram d;
		d.from = 0;
		d.stamp = Stamp{ Life{ 1, 1 }, now += 1000 };
		d.echo = Stamp{ w.peers.ev.life, now - 1 };
		d.self.shard = 0;
		d.ago = std::move(ago);
		d.entries = std::move(entries);
		bool back = false;
		w.peers.hear(d, now, back);
	};
	const auto hears_for = [&](uint64_t time, const std::vector<uint8_t> &ago) {	// (a word each poll period)
		for (const uint64_t until = now + time; now < until;) {
			now += times.poll;
			says(ago);
		}
	};
	const auto to = [&] { return vacancy(w.env, w.peers.hearsay, w.peers.roster, now); };
	Matched matched;
	const auto fill = [&](int32_t shard) { return shard_to_fill(w.env, w.peers.ev, w.peers.hearsay, w.peers.placement, w.peers.roster, shard, now, matched); };
	CHECK(to() == -1 && fill(0).to == -1 && fill(0).ask == -1 && fill(0).mates.lowest == 0);
	hears_for(2 * times.timeout, { 0, ago_unknown, 0, 0, 0 });
	CHECK(to() == -1);	// (node 3 is on shard 1 still)
	hears_for(2 * times.timeout, { 0, ago_unknown, 0, ago_unknown, 0 });
	std::vector<Placed> placed(5);
	placed[0].shard = placed[2].shard = placed[4].shard = 0;
	CHECK((to() == 1) == (to_vacant_shards(w.layout, placed)[1] == 2));
	says({ 0, ago_unknown, 0, ago_unknown, 0 }, { Listing{ 4, Life{ 1, 5 }, 1, -1, {}, {} } });
	CHECK(to() == 1);
	// it goes on a word of the lowest node there on its shard that it is on it, node 0 here; but on one that answers
	// what it sent since it was matched. What node 0 said before is none (it might have stopped with nodes 1 and 3):
	// matched, it asks node 0 and stays
	Datagram sent;
	w.peers.sent(0, sent, now);	// (its last stamp, before it is matched)
	const ToFill asks = fill(0);
	CHECK(asks.mates.lowest == 0 && asks.mates.said == -1 && asks.to == -1 && asks.ask == 0);
	CHECK(matched.to == 1 && matched.since == w.peers.ev.stamped());
	const uint64_t since = matched.since;
	// node 0 says it again, in answer to what was sent just before the node was matched (the echo is of that stamp, no
	// later one): still no word to go on, at the next look as at the first
	const auto says_echoing = [&](uint64_t echo) {
		Datagram d;
		d.from = 0;
		d.stamp = Stamp{ Life{ 1, 1 }, now += 1000 };
		d.echo = Stamp{ w.peers.ev.life, echo };
		d.self.shard = 0;
		d.ago = { 0, ago_unknown, 0, ago_unknown, 0 };
		bool back = false;
		w.peers.hear(d, now, back);
	};
	says_echoing(since);
	const ToFill still = fill(0);
	CHECK(still.mates.said == -1 && still.to == -1 && still.ask == 0 && matched.to == 1 && matched.since == since);
	// matched to another shard before, it begins again: the stamp is this match's
	Matched other{ 0, 5 };
	const ToFill again = shard_to_fill(w.env, w.peers.ev, w.peers.hearsay, w.peers.placement, w.peers.roster, 0, now, other);
	CHECK(again.to == -1 && again.ask == 0 && other.to == 1 && other.since == w.peers.ev.stamped());
	// node 0 says it with an echo of what was sent since: the node goes. Matched still, it began no new wait
	says_echoing(w.peers.sent(0, sent, now));
	const ToFill f = fill(0);
	CHECK(f.mates.lowest == 0 && f.mates.said == 0 && f.to == 1 && f.ask == -1 && matched.to == 1 && matched.since == since);
	// on no shard it leaves none
	Matched none;
	const ToFill off = shard_to_fill(w.env, w.peers.ev, w.peers.hearsay, w.peers.placement, w.peers.roster, -1, now, none);
	CHECK(off.to == -1 && off.ask == -1 && off.mates.lowest == -1 && none.to == -1);
	// node 0 says it is on another shard, though the roster has it here still: there is no word of it to go on. Node 2
	// asks it, and stays
	Datagram d;
	d.from = 0;
	d.stamp = Stamp{ Life{ 1, 1 }, now += 1000 };
	d.echo = Stamp{ w.peers.ev.life, now - 1 };
	d.self.shard = 1;
	d.ago = { 0, ago_unknown, 0, ago_unknown, 0 };
	bool back = false;
	w.peers.hear(d, now, back);
	const ToFill g = fill(0);
	CHECK(to() == 1 && g.mates.lowest == 0 && g.mates.said == -1 && g.to == -1 && g.ask == 0);
}

// Every datagram a node sends gets its stamp where it is recorded as sent: of its life, at its clock, and later than
// the one before though the clock stood still or went back. One that asks is recorded as an ask of that stamp
TEST(peers_stamp_what_is_sent)
{
	World w(4, 0);
	const Life life{ 3, 77 };
	w.peers.begins(50, life);
	Datagram d;
	CHECK(w.peers.sent(2, d, 100) == 100 && d.stamp == (Stamp{ life, 100 }));
	CHECK(w.peers.sent(2, d, 100) == 101 && d.stamp == (Stamp{ life, 101 }));
	CHECK(w.peers.sent(3, d, 60) == 102);
	CHECK(w.peers.sent(3, d, 500) == 500 && d.stamp.t == 500);
	const Evidence &ev = w.peers.ev;
	CHECK(ev.seen.count(2) == 0);	// (none of them asked)
	d.asking = true;
	const uint64_t asked = w.peers.sent(2, d, 500);
	CHECK(asked == 501 && ev.seen.at(2).asked == 501 && ev.seen.at(2).last_ask == 501);
	CHECK(w.peers.sent(2, d, 900) == 900 && ev.seen.at(2).asked == 501 && ev.seen.at(2).last_ask == 900);
}
