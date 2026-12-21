// Tests of what a node has heard of the others (protocol/evidence.h): a node is believed while its echo of this node's
// stamp is within the timeout, absent once asked and not heard for longer; what it says before it echoes is a hint; a
// node's stamps go by its life first, and an echo of another life is none.
#include "protocol/evidence.h"
#include "tests/check.h"

using namespace protocol;

namespace {

Datagram from(int32_t x, uint64_t stamp, uint64_t echo, int32_t cache)
{
	Datagram d;
	d.from = x;
	d.stamp = Stamp{ Life{ 1, 5 }, stamp };
	d.echo = Stamp{ Life{}, echo };
	d.self.shard = 2;
	Section s;
	s.lane = 0;
	s.rec.cache = cache;
	d.sections = { s };
	return d;
}

int32_t cache_of(const Entry &e) { return e.said.at(0).rec.cache; }

}	// namespace

TEST(evidence)
{
	const uint64_t T = 4000;
	Evidence ev(T, 10, 1);	// ten nodes, one lane
	CHECK(!ev.fresh(5, 10) && !ev.absent(5, 10) && !ev.heard_of(5) && ev.echo_for(5) == Stamp{});
	// before it echoes anything: kept as a hint, neither fresh nor absent
	CHECK(!ev.heard(from(5, 100, 0, 3), 110));
	CHECK(!ev.fresh(5, 110) && ev.heard_of(5) && ev.echo_for(5) == (Stamp{ Life{ 1, 5 }, 100 }) && cache_of(ev.seen.at(5)) == 3);
	// asked: absent once a timeout passes with nothing heard
	ev.asking(5, 200);
	CHECK(!ev.absent(5, 200 + T) && ev.absent(5, 201 + T) && !ev.settled(-1, 201 + T));	// the others not asked
	// it echoes this node's stamp of 300: believed until 300 + T, what it said as old as that at most
	CHECK(ev.heard(from(5, 400, 300, 4), 350));
	CHECK(ev.fresh(5, 300 + T) && !ev.fresh(5, 301 + T) && !ev.absent(5, 350) && cache_of(*ev.fresh_entry(5, 350)) == 4);
	// an older one (a lower echo, or the same echo and an older stamp) does not take its place
	CHECK(!ev.heard(from(5, 390, 250, 2), 360) && !ev.heard(from(5, 399, 300, 2), 360) && cache_of(ev.seen.at(5)) == 4);
	CHECK(ev.heard(from(5, 401, 300, 5), 360) && cache_of(ev.seen.at(5)) == 5 && ev.echo_for(5) == (Stamp{ Life{ 1, 5 }, 401 }));
	// fresh, asking does not start a timeout; once it is not, the first ask does, and a later one does not move it
	ev.asking(5, 1000);
	CHECK(ev.seen.at(5).asked == 0);
	ev.asking(5, 300 + T + 10);
	ev.asking(5, 300 + T + 500);
	CHECK(ev.seen.at(5).asked == 300 + T + 10 && ev.absent(5, 300 + 2 * T + 11) && !ev.absent(5, 300 + 2 * T + 10));
	// heard again, within the timeout of its echo: no longer asked
	CHECK(ev.heard(from(5, 9000, 8800, 6), 9000) && ev.seen.at(5).asked == 0 && ev.fresh(5, 9000));
}

// lives: node 5's device restarts, its clock back near its start, its incarnation one more: its stamps of the new life
// are the newer, and the one echoed back to it. An echo of this endpoint's life is of its clock; one of another (an
// earlier life's, on its way since; one of its incarnation but another draw, a process before its storage was wiped)
// is none
TEST(evidence_lives)
{
	const uint64_t T = 4000;
	Evidence ev(T, 10, 1);	// ten nodes, one lane
	ev.life = Life{ 2, 7 };
	Datagram d = from(5, 9000, 0, 3);
	ev.heard(d, 100);
	d = from(5, 50, 0, 4);
	d.stamp.life = Life{ 2, 1 };
	ev.heard(d, 200);
	CHECK(ev.echo_for(5) == (Stamp{ Life{ 2, 1 }, 50 }) && cache_of(ev.seen.at(5)) == 4);
	d = from(5, 9500, 0, 9);	// its earlier life's, late: older
	ev.heard(d, 210);
	CHECK(ev.echo_for(5) == (Stamp{ Life{ 2, 1 }, 50 }) && cache_of(ev.seen.at(5)) == 4);
	for (Life other : { Life{ 1, 7 }, Life{ 2, 8 } }) {
		d = from(5, 60, 300, 5);
		d.stamp.life = Life{ 2, 1 };
		d.echo.life = other;
		ev.own_echo(d);
		CHECK(d.echo == Stamp{} && !ev.heard(d, 400) && !ev.fresh(5, 400));
	}
	d = from(5, 61, 300, 6);
	d.stamp.life = Life{ 2, 1 };
	d.echo.life = Life{ 2, 7 };
	ev.own_echo(d);
	CHECK(d.echo == (Stamp{ Life{ 2, 7 }, 300 }) && ev.heard(d, 400) && ev.fresh(5, 400) && cache_of(ev.seen.at(5)) == 6);
}

// whom to ask: by the record, a node that holds the value (here: cache 9 or more), then one that makes it (cache 5 to
// 8), then one not heard lately, then one taken as absent, then one that says it does neither (cache under 5); of
// several alike, the one at the turn
TEST(whom_to_ask)
{
	const uint64_t T = 4000, now = 10000;
	Evidence ev(T, 10, 1);	// ten nodes, one lane
	auto holds = [&](int32_t, const Entry &e) { return cache_of(e) >= 9; };
	auto makes = [&](int32_t, const Entry &e) { return cache_of(e) >= 5; };
	auto ask = [&](std::vector<int32_t> xs, uint32_t turn) { return ev.whom_to_ask(xs, 0, now, holds, makes, turn); };
	ev.heard(from(1, 1, now, 2), now);	// says it can neither hold nor make it
	ev.asking(2, now - T - 1);		// absent
	ev.heard(from(4, 1, now, 6), now);	// makes it
	ev.heard(from(5, 1, now, 7), now);	// makes it
	ev.heard(from(6, 1, now, 9), now);	// holds it
	CHECK(ev.absent(2, now) && !ev.fresh(3, now) && !ev.absent(3, now));
	CHECK(ask({ 1, 2, 3, 4, 5, 6 }, 0) == 6 && ask({ 1, 2, 3, 4, 5, 6 }, 7) == 6);
	CHECK(ask({ 1, 2, 3, 4, 5 }, 0) == 4 && ask({ 1, 2, 3, 4, 5 }, 1) == 5 && ask({ 1, 2, 3, 4, 5 }, 2) == 4);
	CHECK(ask({ 1, 2, 3 }, 5) == 3);
	// one that says it cannot does not keep an absent one from being asked: asking it is how it is heard again
	CHECK(ask({ 1, 2 }, 0) == 2 && ask({ 2, 1 }, 1) == 2);
	CHECK(ask({ 1 }, 3) == 1 && ask({}, 0) == -1);
}

// lanes: what a node says of each has the echo of the datagram that carried it, and is as old as that: one its newer
// datagrams have no room for stays as it was, and is no longer evidence a timeout after its own echo, though the node is
// fresh. Settled: every node absent, or fresh (on a lane: of it). A requester says one thing, its request's
TEST(evidence_lanes)
{
	const uint64_t T = 4000;
	Evidence ev(T, 3, 2);
	Datagram d = from(1, 100, 50, 3);
	Section other = d.sections[0];
	other.lane = 1;
	other.rec.cache = 7;
	d.sections.push_back(other);
	CHECK(ev.heard(d, 100));
	CHECK(ev.heard(from(1, 3000, 2900, 4), 3000));	// of lane 0 alone
	CHECK(ev.fresh_said(1, 0, 3000)->rec.cache == 4 && ev.fresh_said(1, 1, 3000)->rec.cache == 7);
	CHECK(ev.fresh(1, 5000) && ev.fresh_said(1, 0, 5000) && !ev.fresh_said(1, 1, 5000));
	auto holds = [](int32_t, const Entry &) { return true; };
	ev.asking(2, 500);	// absent from 4501 on
	CHECK(ev.whom_to_ask({ 1, 2 }, 0, 5000, holds, holds, 0) == 1 && ev.whom_to_ask({ 1, 2 }, 1, 4500, holds, holds, 1) == 2);
	CHECK(!ev.settled(0, 4500) && ev.settled(0, 5000) && ev.settled_on(0, 0, 5000) && !ev.settled_on(1, 0, 5000) && !ev.settled(1, 5000));
	d = from(7, 10, 4000, 0);
	d.sections[0].lane = 1;
	d.sections[0].told.collected = 6;
	CHECK(ev.heard(d, 4100) && ev.fresh_said(7, 0, 4100)->told.collected == 6 && ev.seen.at(7).said.size() == 1);
}
