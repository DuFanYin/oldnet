// Tests of what a node has heard of the others (protocol/evidence/evidence.h): a node is believed while its echo of this node's
// stamp is within the timeout; asked, it is quiet once it has not answered for a few times what an answer takes, absent
// once for the timeout; an ask not answered is asked again, twice as long after each; what a node says before it echoes
// is a hint; a node's stamps go by its life first, and an echo of another life is none; the candidate a classifier takes
// and the one whose turn it is, put together as a node asks for a value.
#include "protocol/evidence/evidence.h"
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

int32_t cache_of(const Entry &e) { return e.said.rec.cache; }

// What a test's classifier takes a candidate for, and the node asked as a node goes about it (Asking::ask): one that
// holds the value, a fact, before any that is to make it; of those, one that is to make it soon before one later, the
// asker's own that said nothing counted as soon; with none, the next whose turn it is
enum What { nothing, maker, soon, holder };
struct Target {
	int32_t node = -1;
	What as = nothing;
};
template <class Of>
Target ask_target(const Evidence &ev, const std::vector<int32_t> &xs, uint64_t now, Of of, int32_t asked_last, uint32_t turn, int32_t own = -1,
		  int32_t hint = -1)
{
	Classified c = ev.classified(
		xs, now, [&](int32_t x, const Entry &e) { return of(x, e) == holder ? 1 : 0; }, asked_last, turn, own);
	if (c.node >= 0)
		return { c.node, holder };
	c = ev.classified(
		xs, now, [&](int32_t x, const Entry &e) { return of(x, e) == holder ? 0 : (int)of(x, e); }, asked_last, turn, own, soon);
	if (c.node >= 0)
		return { c.node, (What)c.kind };
	return { ev.next_in_turn(xs, now, turn, asked_last, hint), nothing };
}

// when a datagram is heard, in a test that reads nothing of what it changed (Change: evidence_change does)
const uint64_t any_time = 0;

}	// namespace

TEST(evidence)
{
	Evidence ev(times, link, 10);	// ten nodes
	CHECK(!ev.fresh(5, 10) && !ev.absent(5, 10) && !ev.quiet(5, 10) && !ev.heard_of(5) && ev.echo_for(5) == Stamp{} && ev.ask_due(5, 10));
	// before it echoes anything: kept as a hint, neither fresh nor absent
	CHECK(!ev.heard(from(5, 100, 0, 3), any_time));
	CHECK(!ev.fresh(5, 110) && ev.heard_of(5) && ev.echo_for(5) == (Stamp{ Life{ 1, 5 }, 100 }) && cache_of(ev.seen.at(5)) == 3);
	// asked: quiet once a few times what an answer takes pass with no answer, absent once the timeout does
	ev.asking(5, 200);
	CHECK(!ev.quiet(5, 200 + 4 * A) && ev.quiet(5, 201 + 4 * A));
	CHECK(!ev.absent(5, 200 + T) && ev.absent(5, 201 + T) && !ev.settled_on(-1, 201 + T));	// the others not asked
	// it echoes this node's stamp of 300, one sent after the ask: answered; believed until 300 + T
	CHECK(ev.heard(from(5, 400, 300, 4), any_time));
	CHECK(ev.seen.at(5).asked == 0 && !ev.quiet(5, 9000) && !ev.absent(5, 9000));
	CHECK(ev.fresh(5, 300 + T) && !ev.fresh(5, 301 + T) && cache_of(*ev.fresh_entry(5, 350)) == 4);
	// an older one (a lower echo, or the same echo and an older stamp) does not take its place
	CHECK(!ev.heard(from(5, 390, 250, 2), any_time) && !ev.heard(from(5, 399, 300, 2), any_time) && cache_of(ev.seen.at(5)) == 4);
	CHECK(ev.heard(from(5, 401, 300, 5), any_time) && cache_of(ev.seen.at(5)) == 5 && ev.echo_for(5) == (Stamp{ Life{ 1, 5 }, 401 }));
	// asked again while believed: it is judged by this ask from then on. An echo of a stamp before the ask does not answer
	// it; of two asks, an echo between them leaves the later not answered, and the ask after it as long off as it was
	// (an answer that comes late does not bring the asks back to their shortest interval)
	ev.asking(5, 1000);
	CHECK(ev.heard(from(5, 402, 900, 6), any_time) && ev.seen.at(5).asked == 1000);
	ev.asking(5, 1500);
	CHECK(ev.seen.at(5).asked == 1000 && ev.seen.at(5).asks_since == 1);
	CHECK(ev.heard(from(5, 403, 1200, 6), any_time) && ev.seen.at(5).asked == 1500 && ev.seen.at(5).asks_since == 1);
	CHECK(!ev.absent(5, 1500 + T) && ev.absent(5, 1501 + T));
	CHECK(ev.heard(from(5, 9000, 8800, 6), any_time) && ev.seen.at(5).asked == 0 && ev.fresh(5, 9000) && !ev.absent(5, 9000));
}

// an ask not answered is asked again by itself, twice as long after each, until the node is taken as absent: from then on
// it is asked when its turn comes (ask_due), a timeout apart at most. One that answered is due a poll period after it was
// asked. One believed that does not answer an ask is quiet: no value is asked of it by what it said
TEST(evidence_asks_repeated)
{
	Evidence ev(times, link, 10);
	std::vector<uint64_t> at;
	ev.asking(3, 1000);
	for (uint64_t now = 1000; now <= 9000; now += 25)
		ev.repeat_unanswered_asks(now, [&](int32_t x) {
			CHECK(x == 3);
			at.push_back(now);
			ev.asking(x, now);
		});
	CHECK(at == (std::vector<uint64_t>{ 1050, 1150, 1350, 1750, 2550, 4150 }));
	CHECK(!ev.absent(3, 1000 + T) && ev.absent(3, 1001 + T) && !ev.ask_due(3, 7349) && ev.ask_due(3, 7350));

	ev.asking(4, 1000);
	CHECK(ev.heard(from(4, 1, 1000, 0), any_time));
	int asks = 0;
	for (uint64_t now = 1000; now <= 9000; now += 25)
		ev.repeat_unanswered_asks(now, [&](int32_t) { asks++; });
	CHECK(asks == 0 && !ev.ask_due(4, 999 + P) && ev.ask_due(4, 1000 + P) && ev.ask_due(6, 1000));

	ev.asking(4, 2000);
	CHECK(ev.fresh_entry(4, 2001 + 4 * A) && ev.quiet(4, 2001 + 4 * A) && !ev.answering_entry(4, 2001 + 4 * A) && ev.answering_entry(4, 2000 + 4 * A));
}

// a node taken as absent that answers in the life it had was cut off, not gone: the nodes taken as absent meanwhile are
// then as never asked (forget_absences). One that answers in a new life (its process began again) tells nothing of the
// others; nor does one that answers within the timeout
TEST(evidence_absence_refuted)
{
	for (bool restarted : { false, true }) {
		Evidence ev(times, link, 10);
		for (int32_t x : { 1, 2, 3 }) {
			ev.asking(x, 100);
			CHECK(ev.heard(from(x, 10, 100, 0), any_time));
		}
		ev.heard(from(12, 5, 0, 0), any_time);	// a requester, heard with no echo
		ev.judge_from(12, 900);
		for (int32_t x : { 1, 2, 3 })
			ev.asking(x, 1000);
		CHECK(ev.heard(from(3, 20, 1000, 0), any_time));
		const uint64_t now = 1001 + T;
		CHECK(ev.absent(1, now) && ev.absent(2, now) && !ev.absent(3, now) && ev.absent(12, now));
		Datagram d = from(1, 20, 1000, 0);
		if (restarted)
			d.stamp.life = Life{ 2, 5 };
		CHECK(!ev.refutes_absence(d, now - 1));				// within the timeout
		CHECK(!ev.refutes_absence(from(1, 20, 900, 0), now));		// an echo of a stamp before the ask: no answer to it
		CHECK(!ev.refutes_absence(from(3, 30, 1000, 0), now));		// of one not taken as absent
		CHECK(ev.refutes_absence(d, now).has_value() == !restarted);
		if (restarted)
			continue;
		CHECK(ev.refutes_absence(d, now) == 100u);	// what it echoed last before: the network was not cut until then
		CHECK(ev.heard(d, any_time));
		CHECK(ev.forget_absences(now) == (std::vector<int32_t>{ 2 }));	// node 1 has answered; the requester is none of them
		CHECK(!ev.absent(1, now) && !ev.absent(2, now) && ev.seen.at(2).asked == 0 && ev.ask_due(2, now) && ev.absent(12, now));
		CHECK(!ev.settled_on(0, now + T));	// asked anew, each has its timeout again
		ev.asking(2, now);
		CHECK(!ev.absent(2, now + T) && ev.absent(2, now + T + 1));
	}
}

// ... but one taken as absent before the cut stays so: its timeout had run out while the node whose absence is refuted
// still answered, so the cut had no part in its silence. Node 4 does not answer from 500 on; node 1 answers an ask of
// 5000, a timeout later and more; then nodes 1 and 2 answer no more, and node 1 is heard again in the life it had. Node
// 2 was judged meanwhile and is as never asked; node 4 is absent still. With nothing known of when (a coordinator told
// what another decided), every one is void
TEST(evidence_absence_before_the_cut_stands)
{
	for (bool known : { true, false }) {
		Evidence ev(times, link, 10);
		for (int32_t x : { 1, 2, 4 }) {
			ev.asking(x, 100);
			CHECK(ev.heard(from(x, 10, 100, 0), any_time));
		}
		ev.asking(4, 500);
		ev.asking(1, 500 + T + 500);
		CHECK(ev.heard(from(1, 20, 500 + T + 500, 0), any_time));
		for (int32_t x : { 1, 2 })
			ev.asking(x, 500 + T + 700);
		const uint64_t now = 500 + T + 701 + T;
		CHECK(ev.absent(1, now) && ev.absent(2, now) && ev.absent(4, now));
		const Datagram d = from(1, 30, 500 + T + 700, 0);
		const std::optional<uint64_t> until = ev.refutes_absence(d, now);
		CHECK(until == 500 + T + 500);
		CHECK(ev.heard(d, any_time));
		if (known) {
			CHECK(ev.forget_absences(now, *until) == (std::vector<int32_t>{ 2 }));
			CHECK(!ev.absent(1, now) && !ev.absent(2, now) && ev.absent(4, now) && ev.seen.at(4).asked == 500);
		} else {
			CHECK(ev.forget_absences(now) == (std::vector<int32_t>{ 2, 4 }));
			CHECK(!ev.absent(2, now) && !ev.absent(4, now));
		}
	}
}

// a requester is not asked: one not heard lately is judged from then on by whether it speaks again
TEST(evidence_requester)
{
	Evidence ev(times, link, 10);
	CHECK(ev.heard(from(12, 5, 100, 0), any_time));
	ev.judge_from(12, 100 + T);	// believed still: not judged
	CHECK(ev.seen.at(12).asked == 0);
	ev.judge_from(12, 101 + T);
	ev.judge_from(12, 500 + T);	// judged already: from the first
	CHECK(ev.seen.at(12).asked == 101 + T && !ev.absent(12, 101 + 2 * T) && ev.absent(12, 102 + 2 * T));
	CHECK(ev.heard(from(12, 6, 200 + T, 0), any_time) && ev.seen.at(12).asked == 0 && ev.fresh(12, 102 + 2 * T));
	// one taken as absent is known no more, but one that is to be kept: and one that was asked by a datagram and never
	// answered is no more among those whose asks are repeated (its entry gone, the repeating would look it up)
	ev.asking(12, 300 + T);
	ev.asking(13, 300 + T);
	int asked = 0;
	ev.repeat_unanswered_asks(300 + T + A, [&](int32_t) { asked++; });
	CHECK(asked == 2 && ev.absent(12, 301 + 2 * T) && ev.absent(13, 301 + 2 * T));
	ev.forget_absent_requesters(301 + 2 * T, [](int32_t x) { return x == 13; });
	CHECK(!ev.seen.count(12) && ev.seen.count(13));
	asked = 0;
	ev.repeat_unanswered_asks(301 + 2 * T, [&](int32_t) { asked++; });
	CHECK(asked == 0);
}

// lives: node 5's device restarts, its clock back near its start, its incarnation one more: its stamps of the new life
// are the newer, and the one echoed back to it. An echo of this endpoint's life is of its clock; one of another (an
// earlier life's, on its way since; one of its incarnation but another draw, a process before its storage was wiped)
// is none
TEST(evidence_lives)
{
	Evidence ev(times, link, 10);	// ten nodes
	ev.life = Life{ 2, 7 };
	Datagram d = from(5, 9000, 0, 3);
	ev.heard(d, any_time);
	d = from(5, 50, 0, 4);
	d.stamp.life = Life{ 2, 1 };
	ev.heard(d, any_time);
	CHECK(ev.echo_for(5) == (Stamp{ Life{ 2, 1 }, 50 }) && cache_of(ev.seen.at(5)) == 4);
	d = from(5, 9500, 0, 9);	// its earlier life's, late: older
	ev.heard(d, any_time);
	CHECK(ev.echo_for(5) == (Stamp{ Life{ 2, 1 }, 50 }) && cache_of(ev.seen.at(5)) == 4);
	for (Life other : { Life{ 1, 7 }, Life{ 2, 8 } }) {
		d = from(5, 60, 300, 5);
		d.stamp.life = Life{ 2, 1 };
		d.echo.life = other;
		ev.own_echo(d);
		CHECK(d.echo == Stamp{} && !ev.heard(d, any_time) && !ev.fresh(5, 400));
	}
	d = from(5, 61, 300, 6);
	d.stamp.life = Life{ 2, 1 };
	d.echo.life = Life{ 2, 7 };
	ev.own_echo(d);
	CHECK(d.echo == (Stamp{ Life{ 2, 7 }, 300 }) && ev.heard(d, any_time) && ev.fresh(5, 400) && cache_of(ev.seen.at(5)) == 6);
}

// the node a value is asked of: one that answers and holds it by its record (here: cache 9 or more), else one that makes
// it (cache 5 to 8); the node asked last as long as it is one of them, else the
// asker's own (its counterpart by the layout) if it is among the best, else the one at its turn among them. With neither
// known, the candidates each in the value's turn, whatever each said and whatever else each was asked; first the hint
TEST(ask_target)
{
	const uint64_t now = 10000;
	Evidence ev(times, link, 10);
	auto source_of = [](int32_t, const Entry &e) {
		const int32_t c = cache_of(e);
		return c >= 9 ? holder : c >= 5 ? maker : nothing;
	};
	auto target_at = [&](uint64_t t, const std::vector<int32_t> &xs, int32_t asked_last, uint32_t turn) {
		return ask_target(ev, xs, t, source_of, asked_last, turn);
	};
	auto target = [&](const std::vector<int32_t> &xs, int32_t asked_last, uint32_t turn) { return target_at(now, xs, asked_last, turn); };
	auto answers = [&](int32_t x, int32_t cache, uint64_t at) {
		ev.asking(x, at);
		CHECK(ev.heard(from(x, 1, at, cache), any_time));
	};
	answers(1, 2, now - 10);	// neither
	ev.asking(2, now - T - 1);	// absent
	answers(4, 6, now - 10);	// makes it
	answers(5, 7, now - 10);	// makes it
	answers(6, 9, now - 300);	// holds it
	answers(7, 9, now - 10);	// holds it
	CHECK(ev.absent(2, now) && !ev.fresh(3, now) && !ev.absent(3, now));
	const std::vector<int32_t> all{ 1, 2, 3, 4, 5, 6, 7 }, no_holder{ 1, 2, 3, 4, 5 }, neither{ 1, 2, 3 };
	// a holder before a maker; of several, the one at the turn, and the one asked last while it is one
	Target a = target(all, -1, 0);
	CHECK(a.node == 6 && a.as == holder && target(all, -1, 1).node == 7 && target(all, -1, 2).node == 6);
	CHECK(target(all, 7, 0).node == 7 && target(all, 7, 2).node == 7 && target(all, 4, 0).node == 6);
	// the asker's own while it is among them, whatever its turn; the node asked last before it
	auto own_target = [&](const std::vector<int32_t> &xs, int32_t asked_last, uint32_t turn, int32_t own) {
		return ask_target(ev, xs, now, source_of, asked_last, turn, own);
	};
	CHECK(own_target(all, -1, 0, 7).node == 7 && own_target(all, -1, 1, 6).node == 6 && own_target(all, 6, 1, 7).node == 6);
	// its own makes it only, or does not answer, or is none of the candidates: a holder, by the turn
	CHECK(own_target(all, -1, 1, 4).node == 7 && own_target(all, -1, 0, 2).node == 6 && own_target(all, -1, 1, 99).node == 7);
	CHECK(own_target(all, -1, 0, 3).node == 6 && own_target(no_holder, -1, 0, 3).node == 3);	// (not heard: before a maker, not a holder)
	// no holder: a maker, by the turn; the one asked last stays, and the asker's own goes before the turn's
	a = target(no_holder, -1, 0);
	CHECK(a.node == 4 && a.as == maker && target(no_holder, -1, 1).node == 5 && target(no_holder, 4, 1).node == 4);
	CHECK(own_target(no_holder, -1, 0, 5).node == 5);
	// a holder that does not answer (quiet) is not asked for the value by what it said: another is, or a maker
	ev.asking(6, now - 4 * A - 1);
	CHECK(ev.fresh(6, now) && target(all, 6, 0).node == 7 && target({ 1, 4, 6 }, 6, 0).node == 4);
	// neither known: the value is asked of its candidates each in its turn, whatever each said: first of the one at the
	// asker's turn, then each time of the one after the one it was asked of last. One taken as absent too (asking it is
	// how it is heard again); a node asked last that is a candidate no more: from the asker's turn again
	a = target(neither, -1, 0);
	CHECK(a.node == 1 && a.as == nothing && target(neither, -1, 1).node == 2 && target(neither, -1, 2).node == 3 && target(neither, -1, 3).node == 1);
	CHECK(target(neither, 1, 0).node == 2 && target(neither, 2, 0).node == 3 && target(neither, 3, 0).node == 1 && target(neither, 7, 2).node == 3);
	CHECK(target({ 1 }, 1, 0).node == 1 && target({}, -1, 0).node == -1);
	// the turn is the value's: a candidate asked just now, for whatever else, answered since or not yet, is asked for it
	// all the same (by when each node was last asked, a value whose candidates are asked for others would wait for ever)
	ev.asking(3, now);
	answers(1, 2, now);
	CHECK(target(neither, 2, 0).node == 3 && target(neither, 3, 0).node == 1 && target({ 1 }, 1, 0).node == 1 && target({ 3 }, 3, 0).node == 3);
	// what is the node's is whether it answers: one that does not (quiet) is passed over until an ask of it is due, twice
	// as long after each, and the one after it is asked
	ev.asking(2, now);
	CHECK(target(neither, 1, 0).node == 3 && target({ 2 }, -1, 0).node == -1);
	CHECK(target_at(now + 2 * A - 1, neither, 1, 0).node == 3 && target_at(now + 2 * A, neither, 1, 0).node == 2);
	// the hint, a node likely to hold it, first if it is a candidate, and the turn goes on from it; no candidate: from the
	// asker's turn; one that does not answer: the one after it
	auto hinted = [&](const std::vector<int32_t> &xs, int32_t asked_last, int32_t hint) { return ask_target(ev, xs, now, source_of, asked_last, 0, -1, hint).node; };
	CHECK(hinted({ 1, 2, 3, 8 }, -1, 3) == 3 && hinted({ 1, 2, 3, 8 }, 3, 3) == 8 && hinted({ 1, 2, 3, 8 }, 8, 3) == 1);
	CHECK(hinted({ 1, 3 }, -1, 8) == 1 && hinted({ 1, 2, 3 }, -1, 2) == 3);
}

// a holder before a maker, and of the makers one that makes the value soon before one that makes it later: the node
// asked last stays only while none is of a kind before its own
TEST(ask_target_maker_soon)
{
	const uint64_t now = 10000;
	Evidence ev(times, link, 10);
	auto source_of = [](int32_t, const Entry &e) {
		const int32_t c = cache_of(e);
		return c >= 9 ? holder : c >= 7 ? soon : c >= 5 ? maker : nothing;
	};
	auto target = [&](const std::vector<int32_t> &xs, int32_t asked_last, uint32_t turn, int32_t own) {
		return ask_target(ev, xs, now, source_of, asked_last, turn, own);
	};
	for (const auto &[x, cache] : std::vector<std::pair<int32_t, int32_t>>{ { 1, 9 }, { 2, 7 }, { 3, 5 }, { 4, 7 } }) {
		ev.asking(x, now - 10);
		CHECK(ev.heard(from(x, 1, now - 10, cache), any_time));
	}
	const std::vector<int32_t> all{ 1, 2, 3, 4 }, makers{ 2, 3, 4 };
	// the holder, though the asker's own or the node asked last is about to make it: it has it, they may wait for it too
	Target a = target(all, 4, 0, 2);
	CHECK(a.node == 1 && a.as == holder && target(all, -1, 1, 4).node == 1);
	// no holder: of those that make it soon its own, the node asked last before it; not one that makes it later
	a = target(makers, -1, 0, 2);
	CHECK(a.node == 2 && a.as == soon && target(makers, 4, 0, 2).node == 4 && target(makers, -1, 1, -1).node == 4);
	CHECK(target(makers, 3, 0, 3).node == 2 && target(makers, 3, 1, 3).node == 4);
	a = target({ 3 }, -1, 0, -1);
	CHECK(a.node == 3 && a.as == maker && target({ 3 }, 3, 5, -1).node == 3);
}

// the asker's own that has said nothing: by the layout about to make the value, and asked before the makers it happens
// to have heard; until it is found quiet, or says what it is to the value. A holder before it, as before any maker
TEST(ask_target_own_by_the_layout)
{
	const uint64_t now = 10000;
	Evidence ev(times, link, 10);
	auto source_of = [](int32_t, const Entry &e) {
		const int32_t c = cache_of(e);
		return c >= 9 ? holder : c >= 7 ? soon : c >= 5 ? maker : nothing;
	};
	auto target = [&](uint64_t t, int32_t asked_last, int32_t own) { return ask_target(ev, { 1, 2, 3 }, t, source_of, asked_last, 0, own); };
	ev.asking(1, now - 10);
	CHECK(ev.heard(from(1, 1, now - 10, 7), any_time));	// 1 makes it soon; 2 and 3 were not heard
	Target a = target(now, -1, 2);
	CHECK(a.node == 2 && a.as == soon && target(now, -1, 3).node == 3 && target(now, -1, -1).node == 1);
	CHECK(target(now, 1, 2).node == 1 && ask_target(ev, { 1, 3 }, now, source_of, -1, 0, 2).node == 1);	// (asked last; not a candidate)
	// asked, it is its own while an answer may come; found quiet, not: the other
	ev.asking(2, now);
	CHECK(target(now + 4 * A, 2, 2).node == 2 && target(now + 4 * A + 1, 2, 2).node == 1 && target(now + T - 20, -1, 2).node == 1);
	// it answers: what it says stands. It makes the value later: the other; soon: asked on, and before the other
	CHECK(ev.heard(from(2, 1, now, 5), any_time));
	CHECK(target(now + 20, 2, 2).node == 1 && target(now + 20, -1, 2).node == 1);
	CHECK(ev.heard(from(2, 2, now, 7), any_time));
	a = target(now + 20, 2, 2);
	CHECK(a.node == 2 && a.as == soon && target(now + 20, -1, 2).node == 2);
	// a node that holds the value: before its own, heard or not
	ev.asking(3, now);
	CHECK(ev.heard(from(3, 1, now, 9), any_time));
	a = target(now + 20, 2, 2);
	CHECK(a.node == 3 && a.as == holder && ask_target(ev, { 1, 3 }, now + 20, source_of, -1, 0, 2).node == 3);
}

// with no holder or maker known every candidate is asked once a turn through them, though one of them answers at once
// each time and says it is neither, and the others have not answered yet: by whom the value was asked of last, not by
// what each is taken for
TEST(ask_target_reaches_every_candidate)
{
	Evidence ev(times, link, 10);
	auto none = [](int32_t, const Entry &) { return nothing; };
	std::vector<int32_t> asked;
	for (uint64_t now = 1000; now < 1000 + 6 * A; now += A) {
		const int32_t x = ask_target(ev, { 1, 2, 3 }, now, none, asked.empty() ? -1 : asked.back(), 0).node;
		CHECK(x >= 0);
		asked.push_back(x);
		ev.asking(x, now);
		if (x == 1)
			CHECK(ev.heard(from(1, now, now, 0), any_time));
	}
	CHECK(asked == (std::vector<int32_t>{ 1, 2, 3, 1, 2, 3 }));
}

// what a node says of its lane is as old as the echo of the datagram that carried it, as what it says of itself; and of
// another admission it is as at the request's start. Settled: every node absent, or fresh. A requester says its request's
TEST(evidence_of_the_lane)
{
	Evidence ev(times, link, 3);
	const Admission a{ 1, { 7, 1 } }, b{ 2, { 8, 1 } };
	Datagram d = from(1, 100, 50, 3);
	d.section.told.admission = a;
	ev.asking(1, 50);
	CHECK(ev.heard(d, any_time) && ev.fresh_record(1, a.request, 100)->cache == 3 && ev.fresh_record(1, b.request, 100) == &at_start && !ev.fresh_record(2, a.request, 100));
	CHECK(ev.fresh_record(1, a.request, 50 + T) && !ev.fresh_record(1, a.request, 51 + T));
	ev.asking(2, 500);	// absent from 4501 on
	ev.asking(1, 2900);
	CHECK(ev.heard(from(1, 3000, 2900, 4), any_time));
	CHECK(!ev.settled_on(0, 4500) && ev.settled_on(0, 5000) && !ev.settled_on(1, 5000));
	d = from(7, 10, 4000, 0);
	d.section.told.collected = 6;
	CHECK(ev.heard(d, any_time) && ev.fresh_entry(7, 4100)->said.told.collected == 6);
}

// A request over for every node there: each absent, or fresh and computing another, or none
TEST(evidence_settled_over)
{
	Evidence ev(times, link, 3);
	const auto says = [&](int32_t x, uint64_t now, const Told &told) {
		Datagram d = from(x, now, now, 0);
		d.section.told = told;
		ev.asking(x, now);
		CHECK(ev.heard(d, any_time));
	};
	const RequestId r{ 7, 1 }, next{ 8, 1 };
	Told live, done, later;
	live.admission = done.admission = Admission{ 1, r };
	done.done = true;
	later.admission = Admission{ 2, next };
	says(1, 100, done);
	CHECK(!ev.settled_over(r, 0, 200));	// node 2 not heard
	says(2, 200, live);
	CHECK(!ev.settled_over(r, 0, 300));
	says(2, 300, later);
	CHECK(ev.settled_over(r, 0, 400) && !ev.settled_over(next, 0, 400));
	CHECK(!ev.settled_over(r, 0, 6000));	// what they said is too old, and neither is absent
}

// what a datagram heard changed of its sender, as whoever reads the evidence sees it: of what is believed
TEST(evidence_change)
{
	Evidence ev(times, link, 10);
	auto on_3 = [](uint64_t stamp, uint64_t echo) {
		Datagram d = from(5, stamp, echo, 4);
		d.self.shard = 3;
		return d;
	};
	// a hint (no echo) does not stand; all it says is other than what was believed, nothing
	Change c = ev.heard(from(5, 100, 0, 3), 150);
	CHECK(!c && c.self && c.lane && !c.answers && !c.life);
	// with an echo it stands, and the node answers
	c = ev.heard(from(5, 200, 180, 3), 220);
	CHECK(c && c.self && c.lane && c.answers && !c.life);
	// the same words later: it stands, and changes nothing
	c = ev.heard(from(5, 300, 280, 3), 320);
	CHECK(c && !c.self && !c.lane && !c.answers);
	// its record moved on: its lane, nothing of itself
	c = ev.heard(from(5, 400, 380, 4), 420);
	CHECK(c && !c.self && c.lane && !c.answers);
	// on another shard, its record as it was
	Datagram d = on_3(500, 480);
	c = ev.heard(d, 520);
	CHECK(c && c.self && !c.lane);
	// how long ago it heard its coordinator is a clock's reading, no change; one older than what stands changes nothing
	d = on_3(600, 580);
	d.self.coordinator_age = 77;
	c = ev.heard(d, 620);
	CHECK(c && !c.self && !c.lane);
	c = ev.heard(from(5, 550, 500, 9), 630);
	CHECK(!c && !c.self && !c.lane && !c.answers && cache_of(ev.seen.at(5)) == 4);
	// believed no more, a timeout past its echo, then heard in the same words: believed again, which is a change
	CHECK(!ev.fresh(5, 580 + T + 100));
	c = ev.heard(on_3(700, 580 + T + 80), 580 + T + 100);
	CHECK(c && c.self && c.lane && c.answers);
	// asked and quiet, then it answers: of what it says nothing changed
	const uint64_t asked = 580 + T + 120, later = asked + times.quiet_after(link) + 1;
	ev.asking(5, asked);
	CHECK(ev.quiet(5, later) && !ev.answering_entry(5, later));
	c = ev.heard(on_3(800, asked), later);
	CHECK(c && !c.self && !c.lane && c.answers && ev.answering_entry(5, later));
	// a later life of its
	d = on_3(1, asked + 10);
	d.stamp.life = Life{ 2, 5 };
	c = ev.heard(d, later + 10);
	CHECK(c.life && !ev.heard(on_3(2, asked + 20), later + 20).life);
}

// Who is gone is judged by one that hears others, and by the time since it does. The timetable as it is set, a requester
// that speaks each poll period, as late as its call may be, and no node: a timeout after its first word each node is gone,
// and not before. With no word for ten seconds since it began, and then the first of one node's, the others are not gone:
// a timeout after. A silence as long as Evidence::silence, by a cut or a stop, takes back who was gone, and it begins
// anew; a shorter one changes nothing. A word with no echo is none
TEST(evidence_gone_of_the_time_it_hears)
{
	const Timing set;
	const Link l;
	const uint64_t start = ms_ns(5000), every = set.poll + set.tick;
	const auto fresh = [&] {
		Evidence ev(set, l, 10);
		ev.born = start;
		return ev;
	};
	const auto gone = [](const Evidence &ev, uint64_t now) {	// how many of the ten
		int n = 0;
		for (int32_t x = 0; x < 10; x++)
			n += ev.gone(x, now);
		return n;
	};
	Evidence alone = fresh();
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

	Evidence late = fresh();
	const uint64_t heard = start + ms_ns(10000);
	CHECK(gone(late, heard) == 0);
	for (uint64_t t = heard; t <= heard + set.timeout; t += set.meet) {
		late.heard(from(1, t, t - 1, 0), t);
		CHECK(gone(late, t) == (t < heard + set.timeout ? 0 : 9));	// (node 1 is there)
	}

	// cut off, then heard again: longer than a silence, they are gone a timeout after it hears again; shorter, a timeout
	// after they were known alive
	for (const uint64_t cut : { late.silence, late.silence - 1 }) {
		Evidence ev = fresh();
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
TEST(evidence_alive)
{
	Evidence ev(times, link, 10);
	const uint64_t U = ago_unit;
	const uint64_t S = 1000 * U;
	ev.heard(from(10, 1, S, 0), S);		// (a requester: it hears others since then)
	ev.heard(from(5, 100, 0, 3), S + 8);
	CHECK(ev.alive_at(5) == 0);
	ev.heard(from(5, 101, S + 7, 3), S + 8);
	CHECK(ev.alive_at(5) == S + 7);
	Evidence hearing = ev;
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
	Evidence other(times, link, 10);
	Datagram on = from(9, 1, 40 * U, 0);	// (it echoes what the other sent at 40 of its clock, at or before `now` here)
	on.ago_from = 3;
	on.ago = tells;
	other.heard(on, any_time);
	for (int x = 4; x < 9; x++)
		CHECK(40 * U - other.alive_at(x) >= now - ev.alive_at(x) && 40 * U - other.alive_at(x) < now - ev.alive_at(x) + U);
}
