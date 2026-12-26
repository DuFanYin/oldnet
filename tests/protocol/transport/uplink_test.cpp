// Tests of a node's link up (protocol/transport/uplink.h): the pieces given leave in the order given, as many as the link takes
// by the next tick, and each run of them is followed by its parity: a value's pieces that leave one after another,
// each while the next waits, however many asks gave them. They leave class by class, each class in the order asked, and
// what waits before a value of its class is said and only goes down.
#include <cstdint>
#include <format>
#include <string>
#include <vector>

#include "protocol/transport/uplink.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const RequestId r1{ 9, 1 };
const uint32_t P = piece_bytes;
const Link nominal{ ms_ns(24), 20, 0.001 };	// the link's profile: a run of 91 pieces at most

struct Left {
	int32_t to;
	Piece piece;
};

// what leaves by the tick after `now`: a datagram a piece, of a piece's bytes and a header's
std::vector<Left> leave(Uplink &up, uint64_t now, uint64_t tick, int32_t absent = -1)
{
	std::vector<Left> out;
	up.drain(
		now, tick, [&](int32_t to) { return to == absent; },
		[&](int32_t to, Piece &&p, bool bulk) -> uint64_t {
			up.sent(p.bytes.size() + 100, now);
			out.push_back(Left{ to, std::move(p) });
			return bulk ? 0 : now + 1;	// (a stamp: never 0)
		});
	return out;
}

// the pieces and parities that left, as "offset in pieces" and "offset x count" of a parity
std::string said(const std::vector<Left> &left, const Name &n, int32_t to)
{
	std::string s;
	for (const Left &l : left)
		if (l.to == to && l.piece.name == n)
			s += l.piece.parity ? std::format("{}x{} ", l.piece.off / P, l.piece.parity) : std::format("{} ", l.piece.off / P);
	return s;
}

Uplink::Bytes value(size_t n)
{
	std::vector<char> b(n);
	for (size_t k = 0; k < n; k++)
		b[k] = (char)(k * 31 + k / 7);
	return std::make_shared<const std::vector<char>>(std::move(b));
}

const uint64_t long_tick = ms_ns(1000);	// all that waits leaves

}	// namespace

// One ask's pieces, all leaving together: one run and its parity behind them; a value of one piece, the piece and the
// piece again. Two values to two nodes, their pieces given one value after the other: each run's parity goes behind
// what waited when the run's last piece left. Without the parity (Switches::parity), the pieces alone
TEST(uplink_parity_follows_a_run)
{
	const Timing times;
	const Name a = handed_name(r1, 0, 0), b = handed_name(r1, 1, 0), one = request_name(r1);
	const Uplink::Bytes four = value(3 * P + 100), single = value(40);
	{
		Uplink up(times, nominal,true);
		up.give(3, Ask{ a, 0, 0 }, four, 0, 0, nominal, Class::step);
		const std::vector<Left> left = leave(up, 0, long_tick);
		CHECK(said(left, a, 3) == "0 1 2 3 0x4 ", said(left, a, 3));
		CHECK(left.size() == 5 && left[4].piece == parity_at(a, *four, 0, 4));
	}
	{
		Uplink up(times, nominal,true);
		up.give(3, Ask{ one, 0, 0 }, single, 0, 0, nominal, Class::step);
		const std::vector<Left> left = leave(up, 0, long_tick);
		CHECK(said(left, one, 3) == "0 0x1 " && left.size() == 2 && left[1].piece.bytes == *single);
	}
	{
		Uplink up(times, nominal,true);
		up.give(3, Ask{ a, 0, 0 }, four, 0, 0, nominal, Class::step);
		up.give(4, Ask{ b, 0, 0 }, four, 0, 0, nominal, Class::step);
		const std::vector<Left> left = leave(up, 0, long_tick);
		CHECK(left.size() == 10);
		std::string order;
		for (const Left &l : left)
			order += std::format("{}{} ", l.to, l.piece.parity ? "p" : "");
		CHECK(order == "3 3 3 3 4 4 4 4 3p 4p ", order);
	}
	{
		Uplink up(times, nominal,false);
		up.give(3, Ask{ a, 0, 0 }, four, 0, 0, nominal, Class::step);
		up.give(3, Ask{ one, 0, 0 }, single, 0, 0, nominal, Class::step);
		const std::vector<Left> left = leave(up, 0, long_tick);
		CHECK(left.size() == 5 && said(left, a, 3) == "0 1 2 3 " && said(left, one, 3) == "0 ");
	}
}

// A value asked for a window at a time, the next asked while pieces of the one before wait still: its pieces leave
// without a stop and are one run, however many asks gave them, a parity to every 91 (Timing::run) and one to what is
// left. A stop (all that was given left before more was) ends a run. A piece asked again alone is its own run
TEST(uplink_runs_go_on_over_asks)
{
	const Timing times;
	const Name a = handed_name(r1, 0, 0);
	const Uplink::Bytes big = value(200 * P);
	CHECK(times.run(nominal) == 91);
	Uplink up(times, nominal,true);
	std::vector<Left> left;
	auto more = [&](const std::vector<Left> &m) { left.insert(left.end(), m.begin(), m.end()); };
	uint64_t now = 0;
	// ten pieces given at a time, five or six leaving by the next (a piece's datagram takes the link about 0.4 ms)
	const uint64_t tick = 5 * times.on_link(nominal,P + 100);
	for (uint32_t k = 0; k < 200; k += 10) {
		up.give(3, Ask{ a, k * P, 10 * P }, big, 0, now, nominal, Class::step);
		more(leave(up, now, tick));
		now += tick;
	}
	more(leave(up, now, long_tick));
	size_t pieces = 0;
	std::vector<std::string> parities;
	for (const Left &l : left)
		if (l.piece.parity)
			parities.push_back(std::format("{}x{}", l.piece.off / P, l.piece.parity));
		else
			pieces++;
	CHECK(pieces == 200);
	CHECK(parities == (std::vector<std::string>{ "0x91", "91x91", "182x18" }), std::format("{} parities", parities.size()));
	for (const Left &l : left)
		if (l.piece.parity)
			CHECK(l.piece == parity_at(a, *big, l.piece.off, l.piece.parity));
	// a stop: what was given left, then more is
	Uplink stop(times, nominal,true);
	stop.give(3, Ask{ a, 0, 3 * P }, big, 0, 0, nominal, Class::step);
	std::vector<Left> first = leave(stop, 0, long_tick);
	stop.give(3, Ask{ a, 3 * P, 2 * P }, big, 0, ms_ns(2000), nominal, Class::step);
	std::vector<Left> second = leave(stop, ms_ns(2000), long_tick);
	CHECK(said(first, a, 3) == "0 1 2 0x3 " && said(second, a, 3) == "3 4 3x2 ", said(first, a, 3) + "| " + said(second, a, 3));
	// a piece of the middle given behind later ones (asked again: it was lost), while a run is under way: the run ends
	// where the value's order does, and the piece is a run of its own
	Uplink again(times, nominal,true);
	again.give(3, Ask{ a, 10 * P, 2 * P }, big, 0, 0, nominal, Class::step);
	again.give(3, Ask{ a, 4 * P, P }, big, 0, 0, nominal, Class::step);
	again.give(3, Ask{ a, 12 * P, 2 * P }, big, 0, 0, nominal, Class::step);
	const std::vector<Left> mixed = leave(again, 0, long_tick);
	CHECK(said(mixed, a, 3) == "10 11 4 12 13 10x2 4x1 12x2 ", said(mixed, a, 3));
	// to one absent: its pieces are dropped, and nothing of a run of them follows
	Uplink gone(times, nominal,true);
	gone.give(3, Ask{ a, 0, 2 * P }, big, 0, 0, nominal, Class::step);
	gone.give(4, Ask{ a, 0, 2 * P }, big, 0, 0, nominal, Class::step);
	const std::vector<Left> kept = leave(gone, 0, long_tick, 3);
	CHECK(said(kept, a, 3).empty() && said(kept, a, 4) == "0 1 0x2 " && kept.size() == 3);
}

// A snapshot's pieces go when none a step waits for does, and only as the link comes free: handed to it no more than
// twice a call's lateness ahead (Timing::late), whatever the tick, so that a step's piece given a moment later has next
// to none of them before it. With them alone waiting, the node is to be called a lateness before the link has sent what
// it was given (wanted_at); called then each time, the link takes them one after another until none is left. A step's
// pieces go as far ahead as the tick and ask for no call
TEST(uplink_bulk_waits_for_the_link)
{
	const Timing times;
	const Name snap = snapshot_name(r1, 2, 16), part = part_name(r1, 0, 0, 3);
	const Uplink::Bytes big = value(100 * P), small = value(2 * P);
	const uint64_t piece = times.on_link(nominal, P + 100), tick = ms_ns(25);
	Uplink up(times, nominal, false);
	CHECK(up.wanted_at() == 0);
	up.give(8, Ask{ snap, 0, 100 * P }, big, 0, 0, nominal, Class::bulk);
	std::vector<Left> left = leave(up, 0, tick);
	size_t of_snap = left.size();
	CHECK(of_snap == (size_t)(2 * times.late / piece) + 1 && of_snap < 10, std::format("{} left", of_snap));
	CHECK(up.wanted_at() == up.free_at() - times.late);
	// a step's pieces given now: the next on the link, all of them, and no more of the snapshot with them
	up.give(3, Ask{ part, 0, 0 }, small, 0, 0, nominal, Class::step);
	CHECK(up.wanted_at() == 0);
	left = leave(up, 0, tick);
	CHECK(left.size() == 2 && said(left, part, 3) == "0 1 ", std::format("{} left", left.size()));
	// the rest of the snapshot, the node called when the link asks: each time some leave, the link has not stood still,
	// and is given no more than twice the lateness ahead
	size_t calls = 0;
	for (uint64_t now = up.wanted_at(); now != 0; now = up.wanted_at()) {
		CHECK(up.free_at() == now + times.late);
		left = leave(up, now, tick);
		CHECK(!left.empty() && said(left, part, 3).empty() && up.free_at() < now + 2 * times.late + piece);
		of_snap += left.size();
		if (++calls > 1000)
			break;
	}
	CHECK(of_snap == 100 && calls < 100, std::format("{} pieces in {} calls", of_snap, calls));
}

// Three classes, whatever the order the pieces were given in: those a step waits for first, then a shard's weights for one
// on that shard, then what is only one more copy for its asker. One more copy's go as the others that no step waits for:
// handed to the link no more than twice a call's lateness ahead, the node to be called a lateness before the link has
// sent what it was given
TEST(uplink_one_more_copy_goes_last)
{
	const Timing times;
	const Name part = part_name(r1, 0, 0, 3), weights = weights_name(2, 0);
	const Uplink::Bytes big = value(20 * P), small = value(2 * P);
	const uint64_t piece = times.on_link(nominal, P + 100);
	Uplink up(times, nominal, false);
	up.give(7, Ask{ weights, 0, 20 * P }, big, 0, 0, nominal, Class::spare);
	CHECK(up.wanted_at() > 0);
	up.give(8, Ask{ weights, 0, 2 * P }, big, 0, 0, nominal, Class::bulk);
	up.give(3, Ask{ part, 0, 0 }, small, 0, 0, nominal, Class::step);
	std::vector<Left> left = leave(up, 0, ms_ns(25));
	std::string order;
	for (const Left &l : left)
		order += std::format("{} ", l.to);
	const size_t ahead = left.size();
	CHECK(order.starts_with("3 3 8 8 7 ") && ahead < 10, order);
	size_t calls = 0;
	for (uint64_t now = up.wanted_at(); now != 0 && calls < 1000; now = up.wanted_at(), calls++) {
		CHECK(up.free_at() == now + times.late);
		const std::vector<Left> more = leave(up, now, ms_ns(25));
		CHECK(!more.empty() && up.free_at() < now + 2 * times.late + piece);
		left.insert(left.end(), more.begin(), more.end());
	}
	CHECK(left.size() == 24 && calls > 0 && calls < 24, std::format("{} pieces in {} calls", left.size(), calls));
}

// Pieces that wait as one more copy for a node, asked for since as of a class before (the node is on that shard now), go
// with those of that class, behind what waits there; asked for as one more copy again, they stay there
TEST(uplink_moves_up_what_is_asked_for_as_of_a_class_before)
{
	const Timing times;
	const Name w = weights_name(2, 0);
	const Uplink::Bytes two = value(2 * P);
	Uplink up(times, nominal, false);
	for (int32_t to : { 6, 7 })
		up.give(to, Ask{ w, 0, 0 }, two, 0, 0, nominal, Class::spare);
	up.give(8, Ask{ w, 0, 0 }, two, 0, 0, nominal, Class::bulk);
	CHECK(up.give(7, Ask{ w, 0, 0 }, two, 0, 0, nominal, Class::bulk) == 2 * P);
	CHECK(up.give(7, Ask{ w, 0, 0 }, two, 0, 0, nominal, Class::spare) == 2 * P);
	CHECK(up.give(6, Ask{ w, 0, 0 }, two, 0, 0, nominal, Class::spare) == 0);
	std::string order;
	for (const Left &l : leave(up, 0, long_tick))
		order += std::format("{}:{} ", l.to, l.piece.off / P);
	for (uint64_t now = up.wanted_at(), k = 0; now != 0 && k < 100; now = up.wanted_at(), k++)
		for (const Left &l : leave(up, now, long_tick))
			order += std::format("{}:{} ", l.to, l.piece.off / P);
	CHECK(order == "8:0 8:1 7:0 7:1 6:0 6:1 ", order);
}

// What waits before a value (Uplink::give, ahead): the bytes of its class given before it that have not left. It goes down
// as they leave, and never up: not for what is asked later, whose place is behind, nor for what is of a class before,
// which goes first all the same. A value still to be read has its place from when it was asked: read, it is given there,
// before what was asked after it; while it is not, what is behind it leaves, and what waits before it goes to nothing
TEST(uplink_says_what_waits_before_a_value)
{
	const Timing times;
	const Name a = handed_name(r1, 0, 1), b = handed_name(r1, 0, 2), c = handed_name(r1, 0, 3), snap = snapshot_name(r1, 2, 16);
	const uint64_t piece = times.on_link(nominal, P + 100);
	Uplink up(times, nominal, false);
	CHECK(up.give(1, Ask{ a, 0, 0 }, value(3 * P), 0, 0, nominal, Class::step) == 0);
	Uplink::Place read = up.keep(Class::step, nominal);	// (b, asked by node 2)
	CHECK(up.ahead(read) == 3 * P);
	const uint32_t window = pieces_of(times.window(nominal)) * P;
	CHECK(up.give(3, Ask{ c, 0, 0 }, value(P + 10), 0, 0, nominal, Class::step) == 3 * P + window);
	CHECK(up.give(8, Ask{ snap, 0, 0 }, value(2 * P), 0, 0, nominal, Class::bulk) == 0);
	// two pieces leave; asked again, what waits keeps its place
	CHECK(said(leave(up, 0, 2 * piece - 1), a, 1) == "0 1 ");
	CHECK(up.ahead(read) == P && up.give(3, Ask{ c, 0, 0 }, value(P + 10), 0, 0, nominal, Class::step) == P + window);
	CHECK(up.give(8, Ask{ snap, 0, 0 }, value(2 * P), 0, 0, nominal, Class::bulk) == 0);
	// b read: it leaves before c, asked for after it
	CHECK(up.give(2, Ask{ b, 0, 0 }, value(2 * P), 0, 0, nominal, Class::step, &read) == P);
	CHECK(read.bytes == window - 2 * P);
	up.let_go(read);
	std::string order;
	for (const Left &l : leave(up, 0, long_tick))
		order += std::format("{} ", l.to);
	CHECK(order.starts_with("1 2 2 3 3 "), order);
	// not read, the line goes on past it, and nothing waits before it; let go of, it is as if it had left
	Uplink on(times, nominal, false);
	on.give(1, Ask{ a, 0, 0 }, value(3 * P), 0, 0, nominal, Class::step);
	const Uplink::Place kept = on.keep(Class::step, nominal), then = on.keep(Class::step, nominal);
	on.give(3, Ask{ c, 0, 0 }, value(P + 10), 0, 0, nominal, Class::step);
	CHECK(on.ahead(kept) == 3 * P && on.ahead(then) == 3 * P + window);
	CHECK(leave(on, 0, long_tick).size() == 5 && on.ahead(kept) == 0 && on.ahead(then) == window);
	on.let_go(kept);
	CHECK(on.ahead(then) == 0);
	// what a place kept has over what was given in it takes nothing off what waits before another's
	Uplink over(times, nominal, false);
	over.give(1, Ask{ a, 0, 0 }, value(3 * P), 0, 0, nominal, Class::step);
	for (int32_t to : { 2, 3 }) {
		Uplink::Place of = over.keep(Class::step, nominal);
		CHECK(over.give(to, Ask{ b, 0, 0 }, value(P), 0, 0, nominal, Class::step, &of) == 3 * P + (to == 3 ? window : 0));
		over.let_go(of);
	}
	CHECK(over.give(3, Ask{ b, 0, 0 }, value(P), 0, 0, nominal, Class::step) == 3 * P + window);
	CHECK(said(leave(over, 0, 4 * piece - 1), b, 2) == "0 " && over.give(3, Ask{ b, 0, 0 }, value(P), 0, 0, nominal, Class::step) == 0);
	// what waits is of its class alone: a step's pieces go before a snapshot's place, and are not counted in it
	Uplink two(times, nominal, false);
	const Uplink::Place place = two.keep(Class::bulk, nominal);
	two.give(1, Ask{ a, 0, 0 }, value(3 * P), 0, 0, nominal, Class::step);
	CHECK(two.ahead(place) == 0 && two.waiting(Class::bulk) == window && two.waiting(Class::step) == 3 * P);
	// what is next to leave of a class is to be read: the place kept first is before all that waits there
	CHECK(two.reads_next(Class::bulk) && !two.reads_next(Class::step));
	two.give(2, Ask{ snap, 0, 0 }, value(P), 0, 0, nominal, Class::bulk);
	CHECK(two.reads_next(Class::bulk));
	two.let_go(place);
	const Uplink::Place last = two.keep(Class::bulk, nominal);
	CHECK(!two.reads_next(Class::bulk));
	two.let_go(last);
}

// A piece asked again less than two trips after it left crossed its ask, and is not given again: a step's, if the ask
// echoes a datagram before the piece's (one that echoes the piece's, or a later, did not get it: it was lost); a
// snapshot's, whose datagram has no stamp, whatever the ask echoes. Asked later than that, either was lost
TEST(uplink_gives_no_piece_again_that_crossed_its_ask)
{
	const Timing times;
	const Name part = part_name(r1, 0, 0, 3), snap = snapshot_name(r1, 2, 16);
	const Uplink::Bytes one = value(P);
	Uplink up(times, nominal, false);
	up.give(3, Ask{ part, 0, 0 }, one, 0, 0, nominal, Class::step);
	up.give(8, Ask{ snap, 0, 0 }, one, 0, 0, nominal, Class::bulk);
	CHECK(leave(up, 0, long_tick).size() == 2);	// (the step's with stamp 1, the snapshot's with none)
	const uint64_t soon = times.crossing(nominal) / 2, late = up.free_at() + times.crossing(nominal);
	up.give(3, Ask{ part, 0, 0 }, one, 0, soon, nominal, Class::step);
	up.give(8, Ask{ snap, 0, 0 }, one, 7, soon, nominal, Class::bulk);
	CHECK(leave(up, soon, long_tick).empty());
	up.give(3, Ask{ part, 0, 0 }, one, 1, soon, nominal, Class::step);
	CHECK(said(leave(up, soon, long_tick), part, 3) == "0 ");
	up.give(8, Ask{ snap, 0, 0 }, one, 7, late, nominal, Class::bulk);
	CHECK(said(leave(up, late, long_tick), snap, 8) == "0 ");
}
