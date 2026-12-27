// Tests of how long ago each node was last known alive (protocol/evidence/hearsay.h): by its own word or another's, only
// with an echo; gone a timeout after, as judged by an endpoint that hears others; the column a datagram carries of it.
#include "protocol/evidence/hearsay.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const uint64_t T = 4000, A = 50, P = 1000;	// the timeout, what an answer takes, the poll period
const Timing times{ 0, P, T };		// (no tick: an answer takes the trip there and back)
const Link link{ A / 2, 20 };

Datagram from(int32_t x, uint64_t stamp, uint64_t echo, int32_t cache)
{
	Datagram d;
	d.from = x;
	d.stamp = Stamp{ Life{ 1, 5 }, stamp };
	d.echo = Stamp{ Life{}, echo };
	d.self.shard = 2;
	d.section.rec.cache = cache;
	return d;
}

const uint64_t any_time = 0;	// when a datagram is heard, where the test reads nothing of since when the endpoint hears

}	// namespace

// Who is gone is judged by one that hears others, and by the time since it does. The timetable as it is set, a requester
// that speaks each poll period, as late as its call may be, and no node: a timeout after its first word each node is gone,
// and not before. With no word for ten seconds since it began, and then the first of one node's, the others are not gone:
// a timeout after. A silence as long as Hearsay::silence, by a cut or a stop, takes back who was gone, and it begins
// anew; a shorter one changes nothing. A word with no echo is none
TEST(hearsay_gone_of_the_time_it_hears)
{
	const Timing set;
	const Link l;
	const uint64_t start = ms_ns(5000), every = set.poll + set.tick;
	const auto fresh = [&] { return Hearsay(set, l, 10); };
	const auto gone = [](const Hearsay &ev, uint64_t now) {	// how many of the ten
		int n = 0;
		for (int32_t x = 0; x < 10; x++)
			n += ev.gone(x, now);
		return n;
	};
	Hearsay alone = fresh();
	const uint64_t first = start + ms_ns(30);
	uint64_t last = first;
	for (uint64_t t = first; t < first + set.timeout; t += every) {
		CHECK(gone(alone, t) == 0);
		alone.heard(from(10, t, t - 1, 0), last = t);
	}
	CHECK(gone(alone, first + set.timeout - 1) == 0 && gone(alone, first + set.timeout) == 10);
	// it falls silent: as they were judged until the silence is seen, then none is gone; nor by a word with no echo
	const uint64_t silent = last + alone.silence;
	CHECK(gone(alone, silent - 1) == 10 && gone(alone, silent) == 0 && gone(alone, silent + 9 * set.timeout) == 0);
	alone.heard(from(3, silent, 0, 0), silent + 1);
	CHECK(gone(alone, silent + 1) == 0);

	Hearsay late = fresh();
	const uint64_t heard = start + ms_ns(10000);
	CHECK(gone(late, heard) == 0);
	for (uint64_t t = heard; t <= heard + set.timeout; t += set.meet) {
		late.heard(from(1, t, t - 1, 0), t);
		CHECK(gone(late, t) == (t < heard + set.timeout ? 0 : 9));	// (node 1 is there)
	}

	// cut off, then heard again: longer than a silence, they are gone a timeout after it hears again; shorter, a timeout
	// after they were known alive
	for (const uint64_t cut : { late.silence, late.silence - 1 }) {
		Hearsay ev = fresh();
		for (int32_t x = 0; x < 10; x++)
			ev.heard(from(x, first, first, 0), first);
		const uint64_t again = first + cut, since = cut == ev.silence ? again : first;
		uint64_t t = again;
		for (; t < since + set.timeout; t += set.meet) {
			ev.heard(from(1, t, t, 0), t);
			CHECK(gone(ev, t) == 0);
		}
		ev.heard(from(1, t, t, 0), t);
		CHECK(gone(ev, since + set.timeout) == 9);
	}
}

// How long ago each node was alive: by its own word, as late as the stamp of this node's it echoes; by another's, so much
// before the stamp that one echoes; of all, the latest. Rounded up, never down; a word with no echo, and one that says it
// does not know, change nothing. Gone a timeout after, while this node hears others
TEST(hearsay_alive)
{
	Hearsay ev(times, link, 10);
	const uint64_t U = ago_unit;
	const uint64_t S = 1000 * U;
	ev.heard(from(10, 1, S, 0), S);		// (a requester: it hears others since then)
	ev.heard(from(5, 100, 0, 3), S + 8);
	CHECK(ev.alive_at(5) == 0);
	ev.heard(from(5, 101, S + 7, 3), S + 8);
	CHECK(ev.alive_at(5) == S + 7);
	Hearsay hearing = ev;
	for (uint64_t t = S + P; t <= S + T; t += P)
		hearing.heard(from(10, t, t, 0), t);
	CHECK(!hearing.gone(5, S + 7 + T - 1) && hearing.gone(5, S + 7 + T));
	// node 6 tells of nodes 4 to 8, a word that echoes S + 9: node 5's is older than its own, node 7's is known, and node
	// 8's not
	Datagram d = from(6, 50, S + 9, 0);
	d.ago_from = 4;
	d.ago = { 2, 1, 0, 0, ago_unknown };
	ev.heard(d, any_time);
	CHECK(ev.alive_at(4) == S + 9 - 2 * U && ev.alive_at(5) == S + 7 && ev.alive_at(6) == S + 9 && ev.alive_at(7) == S + 9 && ev.alive_at(8) == 0);
	// the same with no echo: nothing; one that comes late, of an earlier stamp, takes nothing back
	d.echo.t = 0;
	d.stamp.t = 60;
	d.ago = { 0, 0, 0, 0, 0 };
	ev.heard(d, any_time);
	d.echo.t = S + 1;
	d.ago = { 3, 3, 3, 3, 3 };
	ev.heard(d, any_time);
	CHECK(ev.alive_at(4) == S + 9 - 2 * U && ev.alive_at(7) == S + 9 && ev.alive_at(8) == S + 1 - 3 * U);
	// what it tells: itself alive now, a part of a unit a whole one, longer than a byte says not known
	const uint64_t now = S + 9 + 3 * U;
	const std::vector<uint8_t> tells = ev.ago(3, 9, now);
	CHECK(tells == (std::vector<uint8_t>{ ago_unknown, 5, 4, 3, 3, 7, 0 }));
	CHECK(ev.ago(3, 9, S + 300 * U) == (std::vector<uint8_t>{ ago_unknown, ago_unknown, ago_unknown, ago_unknown, ago_unknown, ago_unknown, 0 }));
	// one more hop: a node that hears that word, later, has none alive later than this one has
	Hearsay other(times, link, 10);
	Datagram on = from(9, 1, 40 * U, 0);	// (it echoes what the other sent at 40 of its clock, at or before `now` here)
	on.ago_from = 3;
	on.ago = tells;
	other.heard(on, any_time);
	for (int x = 4; x < 9; x++)
		CHECK(40 * U - other.alive_at(x) >= now - ev.alive_at(x) && 40 * U - other.alive_at(x) < now - ev.alive_at(x) + U);
}
