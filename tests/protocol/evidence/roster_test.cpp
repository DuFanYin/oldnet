// Tests of the roster (protocol/evidence/roster.h): which of a node's two entries stands, what is kept and what is
// not, the digest, and how two rosters are made the same: what is told, once, and what is told again. Two stages of two
// shards, nine nodes (node n's home is n mod 4), and a requester, which keeps no roster.
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "protocol/evidence/evidence.h"
#include "protocol/evidence/roster.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const Layout layout = block_layout(2, 2, 9, 1);
const Timing times;
const int32_t requester = layout.N;

Terms terms_of_layout()
{
	Terms t;
	t.model = ModelShape(layout.G);
	return t;
}
const uint64_t again = times.ask_again(terms_of_layout().link);

// An endpoint with its roster, and the datagrams it sends as a node's sender makes them: its stamp, the echo of the
// last it heard of the other, its digest and the entries the other is to be told
struct End {
	const int32_t id;
	Life life;
	const Terms terms = terms_of_layout();
	const Env env{ id, layout, terms, times, 0 };
	const Graph &graph = env.graph;
	Placement placement{ graph };
	Roster roster{ env, placement };
	uint64_t clock = 0;
	std::map<int32_t, Stamp> theirs;
	size_t sent = 0;	// the entries it told, counted
	End(int32_t id, Life life) : id(id), life(life) {}
	void own(int32_t shard, const OffLayout &storage = {}, std::vector<int32_t> holds = {}) { roster.own(life, shard, storage, std::move(holds)); }
	Datagram to(int32_t x, uint64_t now, size_t room = datagram_bytes)
	{
		Datagram d;
		d.from = id;
		d.stamp = Stamp{ life, ++clock };
		if (auto it = theirs.find(x); it != theirs.end())
			d.echo = it->second;
		d.roster = roster.digest();
		d.entries = roster.tell(x, room, now, true);
		if (!d.entries.empty())
			roster.told(x, d.stamp.t, now);
		sent += d.entries.size();
		return d;
	}
	bool hear(const Datagram &d, uint64_t now)
	{
		theirs[d.from] = d.stamp;
		return roster.heard(d, life, now);
	}
	uint64_t digest_whole() const	// the xor of its entries' digests, each computed of the entry
	{
		uint64_t h = 0;
		for (int32_t x = 0; x < layout.N; x++)
			if (const Listing *e = roster.entry(x))
				h ^= listing_digest(*e);
		return h;
	}
};

// a asks b about itself, b answers, and they go on for as long as either has a datagram to send back: how many went
int meet(End &a, End &b, uint64_t now, size_t room = datagram_bytes)
{
	b.hear(a.to(b.id, now, room), now);
	bool back = a.hear(b.to(a.id, now, room), now);
	int n = 2;
	for (End *from = &a, *to = &b; back && n < 100; std::swap(from, to), n++)
		back = to->hear(from->to(to->id, now, room), now);
	return n;
}

OffLayout storing(int32_t q)
{
	OffLayout o;
	o.hold_besides(q);
	return o;
}

}	// namespace

// of a node's two entries the later stands: by its life, then by its own count
TEST(roster_which_entry_stands)
{
	const Listing a{ 3, Life{ 1, 5 }, 4, 3, {}, {} }, more{ 3, Life{ 1, 5 }, 5, 0, {}, {} }, born{ 3, Life{ 2, 1 }, 0, 3, {}, {} }, drawn{ 3, Life{ 1, 6 }, 0, 3, {}, {} };
	CHECK(more.later_than(a) && !a.later_than(more) && !a.later_than(a));
	CHECK(born.later_than(more) && !more.later_than(born) && drawn.later_than(more) && born.later_than(drawn));
	CHECK(listing_digest(a) == listing_digest(Listing(a)) && listing_digest(a) != listing_digest(more) && listing_digest(a) != listing_digest(drawn));
	// the one told later is not the one that stands
	End b(2, Life{ 1, 1 });
	Datagram d;
	d.from = 0;
	d.stamp = Stamp{ Life{ 1, 9 }, 1 };
	d.entries = { more, a };
	b.hear(d, 1);
	CHECK(b.roster.size() == 1 && *b.roster.entry(3) == more && b.placement.guest_on(3) == 0);
	d.stamp.t = 2;
	d.entries = { a, born };
	b.hear(d, 2);
	CHECK(*b.roster.entry(3) == born && b.placement.guest_on(3) == -1 && b.roster.digest() == listing_digest(born));
}

// a node as the layout has it says nothing, and no roster keeps anything of it; once it said otherwise it keeps its
// entry, as the layout has it again or not: another may keep the one before
TEST(roster_as_the_layout_is_not_kept)
{
	End a(1, Life{ 1, 5 }), b(2, Life{ 1, 6 });
	a.own(1);
	a.own(1, {}, { 1 });	// (what it holds of its own shard is asked of it anyway)
	CHECK(a.roster.size() == 0 && a.roster.digest() == 0 && !a.roster.listed() && a.to(2, 1).entries.empty());
	CHECK(meet(a, b, 1) == 2 && b.roster.size() == 0 && a.sent == 0 && b.sent == 0);
	a.own(3);
	CHECK(a.roster.listed() && a.roster.size() == 1 && a.roster.entry(1)->seq == 1 && a.roster.entry(1)->shard == 3);
	CHECK(a.placement.guest_on(1) == -1);	// (where it is itself its own tables do not say)
	a.own(3);	// said again: the same entry
	CHECK(a.roster.entry(1)->seq == 1 && a.roster.changes() == 1);
	a.own(3, {}, { 3, 1, 0, 0 });	// the shards it left: not the one it is on, nor its home
	CHECK(a.roster.entry(1)->seq == 2 && a.roster.entry(1)->left == (std::vector<int32_t>{ 0 }));
	a.own(1);
	CHECK(a.roster.size() == 1 && a.roster.entry(1)->seq == 3 && a.roster.entry(1)->shard == 1 && a.placement.guest_on(1) == -1 && a.roster.digest() != 0);
	// one on no shard
	End c(4, Life{ 1, 7 });
	c.own(-1);
	CHECK(c.roster.listed() && c.roster.entry(4)->shard == -1 && c.placement.guest_on(4) == -1);
}

// A node that goes from shard to shard, holding values of each it left: its entry says the last twelve it left, and is no
// longer however many more it leaves; one it holds values of anew is the last. Twenty stages of a shard, node 0
TEST(roster_says_the_last_shards_left)
{
	const Layout many = block_layout(20, 1, 20, 1);
	Terms t;
	t.model = ModelShape(many.G);
	const Env env{ 0, many, t, times, 0 };
	Placement placement{ env.graph };
	Roster roster{ env, placement };
	std::vector<int32_t> holds;	// of shards 1, 2, ..., the last first
	size_t longest = 0;
	for (int32_t q = 1; q <= 14; q++) {
		roster.own(Life{ 1, 5 }, q, {}, holds);	// on shard q, those before it left
		const Listing &e = *roster.entry(0);
		const int32_t n = std::min(q - 1, (int32_t)left_most);
		CHECK((int32_t)e.left.size() == n && std::is_sorted(e.left.begin(), e.left.end()) && (n == 0 || (e.left.front() == q - n && e.left.back() == q - 1)));
		CHECK(q <= (int32_t)left_most + 1 ? listing_bytes(e) > longest : listing_bytes(e) == longest);
		longest = listing_bytes(e);
		holds.insert(holds.begin(), q);
	}
	holds.erase(holds.begin());	// (on 14: 13 to 1 left) back on 1, and gone from it
	holds.insert(holds.begin(), 1);
	roster.own(Life{ 1, 5 }, 14, {}, holds);
	CHECK(roster.entry(0)->left == (std::vector<int32_t>{ 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 }));
}

// the digest, kept as the entries change, is that of the entries it has
TEST(roster_digest_as_computed_whole)
{
	End a(1, Life{ 1, 5 }), b(2, Life{ 1, 6 }), c(5, Life{ 1, 7 });
	CHECK(a.digest_whole() == 0 && a.roster.digest() == 0);
	a.own(3, storing(0), { 2 });
	CHECK(a.roster.digest() == a.digest_whole() && a.roster.digest() != 0);
	b.own(2, storing(3));
	for (uint32_t k = 0; k < 20; k++) {
		a.own((int32_t)(k % 4), k % 3 ? storing((int32_t)(k % 4)) : OffLayout{}, { (int32_t)((k + 1) % 4) });
		if (k % 2)
			b.own((int32_t)(k % 3));
		meet(k % 3 ? a : b, k % 3 ? b : c, k);
		CHECK(a.roster.digest() == a.digest_whole() && b.roster.digest() == b.digest_whole() && c.roster.digest() == c.digest_whole());
	}
	meet(a, b, 30);
	meet(b, c, 30);
	CHECK(a.roster.digest() == b.roster.digest() && b.roster.digest() == c.roster.digest() && c.roster.size() == 2);
}

// two that speak have the same roster after: each told the other what it lacked, and the graph of each has every node
// where it said it is, with what it said it holds
TEST(roster_two_made_the_same)
{
	End a(1, Life{ 1, 5 }), b(2, Life{ 1, 6 }), c(5, Life{ 1, 7 });
	a.own(3);
	b.own(2, storing(0), { 1 });
	CHECK(a.roster.digest() != b.roster.digest());
	CHECK(meet(a, b, 1) <= 4 && a.roster.digest() == b.roster.digest() && a.roster.size() == 2 && *b.roster.entry(1) == *a.roster.entry(1));
	CHECK(a.sent == 1 && b.sent == 1);	// (what one told the other is not told back)
	CHECK(b.placement.guest_on(1) == 3 && b.placement.nodes_on(3).back() == 1);
	CHECK(a.placement.list(a.graph.candidates(weights_name(0, 0))).back() == 2 && a.placement.list(a.graph.candidates(part_name(RequestId{ requester, 1 }, 1, 0, 5))).back() == 2);
	// a third's, that said nothing of itself: it has no entry of its own, and takes the others'
	CHECK(meet(c, a, 2) <= 4 && c.roster.digest() == a.roster.digest() && c.roster.size() == 2 && c.sent == 0 && c.placement.guest_on(1) == 3);
	// the same already: nothing is told
	CHECK(meet(a, b, 3) == 2 && meet(c, b, 3) == 2 && a.sent == 3 && b.sent == 1);
	// a change of one comes to the third by the second
	a.own(0);
	CHECK(meet(b, a, 4) <= 3 && meet(c, b, 5) <= 3 && c.roster.entry(1)->shard == 0 && c.placement.guest_on(1) == 0 && a.sent == 4 && b.sent == 2);
}

// what was told is not told again: not while its answer may be on its way, not once it was echoed. Lost, it is told
// again after the time an answer takes; and of what changed since, the change alone
TEST(roster_told_once)
{
	End a(1, Life{ 1, 5 }), b(2, Life{ 1, 6 });
	a.own(3);
	uint64_t now = 1;
	const Datagram first = a.to(2, now);
	CHECK(first.entries.size() == 1 && a.to(2, now).entries.empty() && a.to(2, now + again - 1).entries.empty());
	now += again;
	const Datagram second = a.to(2, now);	// the first was lost
	CHECK(second.entries == first.entries && a.to(2, now + 1).entries.empty());
	CHECK(!b.hear(second, now) && b.roster.digest() == a.roster.digest());	// (the same now: nothing to send back for it)
	CHECK(!a.hear(b.to(1, now), now) && a.to(2, now + again).entries.empty() && a.to(2, now + 10 * again).entries.empty());
	// another entry: that one alone
	Datagram d;
	d.from = 0;
	d.stamp = Stamp{ Life{ 1, 9 }, 1 };
	d.entries = { Listing{ 5, Life{ 1, 2 }, 1, 0, {}, {} } };
	a.hear(d, now);
	const Datagram third = a.to(2, now);
	CHECK(third.entries == d.entries && a.roster.size() == 2);
	// ... and its own changed before that was echoed: both then, the lost one and the new
	a.own(0);
	now += again;
	const Datagram fourth = a.to(2, now);
	CHECK(fourth.entries.size() == 2 && fourth.entries[0] == d.entries[0] && fourth.entries[1] == *a.roster.entry(1));
	// one that does not answer is told nothing, until it speaks
	End quiet(4, Life{ 1, 8 });
	CHECK(a.roster.tell(4, datagram_bytes, now, false).empty());
	CHECK(a.hear(quiet.to(1, now), now) && a.roster.tell(4, datagram_bytes, now, false).size() == 2);
}

// more entries than a datagram has room for: the latest changed first, the next as those are echoed, each once
TEST(roster_as_many_as_fit)
{
	End a(1, Life{ 1, 5 }), b(2, Life{ 1, 6 });
	Datagram d;
	d.from = 0;
	d.stamp = Stamp{ Life{ 1, 9 }, 1 };
	for (int32_t x = 3; x < 9; x++)
		d.entries.push_back(Listing{ x, Life{ 1, 2 }, 1, (x + 1) % 4, {}, {} });
	a.hear(d, 1);
	const size_t two = 1 + 2 * listing_bytes(d.entries[0]);
	const Datagram first = a.to(2, 1, two);
	CHECK(first.entries.size() == 2 && first.entries[0].node == 8 && first.entries[1].node == 7);
	CHECK(b.hear(first, 1) && b.roster.size() == 2);	// they differ still: it answers, so that the next come
	const Datagram answer = b.to(1, 1, two);
	CHECK(answer.entries.empty() && a.hear(answer, 1));
	const Datagram next = a.to(2, 1, two);
	CHECK(next.entries.size() == 2 && next.entries[0].node == 6 && next.entries[1].node == 5);
	b.hear(next, 1);
	CHECK(meet(b, a, 1, two) <= 4 && b.roster.digest() == a.roster.digest() && b.roster.size() == 6 && a.sent == 6 && b.sent == 0);
	CHECK(a.to(2, 1 + again, 0).entries.empty());
}

// a node that started again as the layout has it keeps nothing; another keeps the entry of its life before. It sees
// that one, keeps its own from then on, and the other takes it
TEST(roster_an_entry_of_a_life_before)
{
	End a(1, Life{ 1, 5 }), b(2, Life{ 1, 6 }), c(3, Life{ 1, 7 });
	a.own(3, storing(0));
	meet(a, b, 1);
	CHECK(b.placement.guest_on(1) == 3 && b.roster.size() == 1);
	End again_(1, Life{ 2, 9 });
	again_.own(1);
	CHECK(!again_.roster.listed() && again_.roster.digest() == 0);
	CHECK(meet(again_, b, 2) <= 4 && again_.roster.listed() && again_.roster.digest() == b.roster.digest());
	CHECK(b.roster.size() == 1 && b.roster.entry(1)->life == (Life{ 2, 9 }) && b.roster.entry(1)->seq == 0 && b.placement.guest_on(1) == -1);
	CHECK(b.placement.list(b.graph.candidates(weights_name(0, 0))) == Placement(b.graph).list(b.graph.candidates(weights_name(0, 0))));
	// (the life before was earlier: nothing to do about its own)
	CHECK(again_.roster.other_life() && *again_.roster.other_life() == (Life{ 1, 5 }));
	Evidence ev(times, again_.terms.link, layout.N);
	ev.life = again_.life;
	CHECK(!ev.outlived(*again_.roster.other_life()) && ev.life == again_.life);
	// one that never heard of the node takes the entry all the same: so the one before, wherever it still is, goes
	CHECK(meet(c, b, 3) <= 3 && c.roster.size() == 1 && c.roster.digest() == b.roster.digest());
}

// a node whose storage was emptied gave its incarnation again: the entry another keeps of it is of a life not earlier
// than its own. It takes the incarnation after that one's, and its entry of that life stands
TEST(roster_storage_emptied)
{
	End a(1, Life{ 3, 5 }), b(2, Life{ 1, 6 });
	a.own(3);
	meet(a, b, 1);
	End wiped(1, Life{ 0, 77 });
	wiped.own(1);
	// one that heard the process before takes nothing of this one, as of its stamps (its echo tells the node: Evidence::wiped)
	meet(wiped, b, 2);
	CHECK(!wiped.roster.listed() && !wiped.roster.other_life() && b.roster.entry(1)->life == (Life{ 3, 5 }));
	// one that never heard the node tells it the entry: the one before stands
	End c(3, Life{ 1, 7 });
	meet(c, b, 2);
	meet(wiped, c, 3);
	CHECK(wiped.roster.listed() && c.roster.entry(1)->life == (Life{ 3, 5 }) && c.placement.guest_on(1) == 3);
	CHECK(wiped.roster.other_life() && *wiped.roster.other_life() == (Life{ 3, 5 }));
	Evidence ev(times, wiped.terms.link, layout.N);
	ev.life = wiped.life;
	CHECK(ev.outlived(*wiped.roster.other_life()) && ev.life == (Life{ 4, 77 }) && !ev.outlived(*wiped.roster.other_life()));
	wiped.life = ev.life;
	wiped.own(1);
	CHECK(meet(wiped, c, 4) <= 4 && c.roster.entry(1)->life == (Life{ 4, 77 }) && c.placement.guest_on(1) == -1 && c.roster.digest() == wiped.roster.digest());
	CHECK(meet(wiped, b, 5) <= 4 && b.roster.entry(1)->life == (Life{ 4, 77 }) && b.placement.guest_on(1) == -1 && b.roster.digest() == wiped.roster.digest());
}

// ... and what its process before said stands over what it says now, for a while: a node took its new entry, then
// came by the one before, which is of a later life. The node hears that one, says its own above it, and is believed
TEST(roster_what_a_node_said_before_its_storage_was_emptied)
{
	End a(1, Life{ 3, 5 }), b(2, Life{ 1, 6 }), e(5, Life{ 1, 8 });
	a.own(3, storing(0));
	meet(a, b, 1);
	End wiped(1, Life{ 0, 77 });
	OffLayout lacks;
	lacks.lacks = 1;
	wiped.own(1, lacks);	// (its storage holds its shard's weights no more: it says so, as the layout has it not)
	meet(wiped, e, 2);
	CHECK(e.roster.entry(1)->life == (Life{ 0, 77 }) && e.roster.entry(1)->storage == lacks && e.placement.guest_on(1) == -1);
	meet(e, b, 3);	// the entry before comes to it, by one that keeps it still
	CHECK(e.roster.entry(1)->life == (Life{ 3, 5 }) && e.placement.guest_on(1) == 3 && e.placement.list(e.graph.candidates(weights_name(0, 0))).back() == 1);
	CHECK(b.roster.entry(1)->life == (Life{ 3, 5 }));	// (and the new one to none that keeps the one before)
	meet(wiped, e, 4);
	CHECK(wiped.roster.other_life() && *wiped.roster.other_life() == (Life{ 3, 5 }) && e.roster.entry(1)->life == (Life{ 3, 5 }));
	CHECK(wiped.roster.entry(1)->storage == lacks && wiped.roster.entry(1)->life == (Life{ 0, 77 }));	// its own it takes of no one
	Evidence ev(times, wiped.terms.link, layout.N);
	ev.life = wiped.life;
	CHECK(ev.outlived(*wiped.roster.other_life()));
	wiped.life = ev.life;
	wiped.own(1, lacks);
	CHECK(meet(wiped, e, 5) <= 4 && *e.roster.entry(1) == *wiped.roster.entry(1) && e.roster.entry(1)->life == (Life{ 4, 77 }) && e.placement.guest_on(1) == -1);
	CHECK(e.placement.list(e.graph.candidates(weights_name(0, 0))).back() != 1 && meet(e, b, 6) <= 4 && *b.roster.entry(1) == *wiped.roster.entry(1));
}

// an entry of itself, of its own life, that is other than its own and not earlier (its count the same, or greater):
// the node says its own above it, and takes nothing of it
TEST(roster_its_own_said_above_another_of_its_life)
{
	End a(1, Life{ 1, 5 }), b(2, Life{ 1, 6 });
	a.own(3);
	Datagram d;
	d.from = 0;
	d.stamp = Stamp{ Life{ 1, 9 }, 1 };
	d.entries = { Listing{ 1, Life{ 1, 5 }, 1, 2, storing(0), {} } };	// the same count, and it says otherwise
	a.hear(d, 1);
	CHECK(a.roster.entry(1)->seq == 2 && a.roster.entry(1)->shard == 3 && a.roster.entry(1)->storage == OffLayout{});
	d.stamp.t = 2;
	d.entries = { Listing{ 1, Life{ 1, 5 }, 7, 0, {}, {} }, Listing{ 1, Life{ 1, 5 }, 4, 0, {}, {} } };	// greater counts
	a.hear(d, 2);
	CHECK(a.roster.entry(1)->seq == 8 && a.roster.entry(1)->shard == 3);
	const uint64_t changes = a.roster.changes();
	d.stamp.t = 3;
	d.entries = { Listing{ 1, Life{ 1, 5 }, 2, 0, {}, {} }, *a.roster.entry(1) };	// an earlier one, and its own: nothing to say
	a.hear(d, 3);
	CHECK(a.roster.entry(1)->seq == 8 && a.roster.changes() == changes);
	a.own(0);	// (what it says next is above all of them)
	CHECK(a.roster.entry(1)->seq == 9 && meet(a, b, 4) <= 4 && *b.roster.entry(1) == *a.roster.entry(1));
}

// a requester keeps no roster: a node keeps nothing of what it tells or says of one, tells it no entry, and takes none
// it tells
TEST(roster_no_requester_s)
{
	End a(1, Life{ 1, 5 }), b(2, Life{ 1, 6 }), r(requester, Life{});
	a.own(3);
	b.own(3);
	meet(a, b, 1);
	const uint64_t now = 100;
	CHECK(!a.hear(r.to(1, now), now) && a.to(requester, now).entries.empty() && !a.roster.due(requester));
	Datagram d = r.to(1, now + again);
	d.entries = { Listing{ 2, Life{ 1, 6 }, 9, 0, {}, {} } };
	CHECK(!a.hear(d, now + again) && a.roster.entry(2) && a.roster.entry(2)->shard == 3 && a.roster.digest() == b.roster.digest());
}
