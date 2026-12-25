// Tests of a node's link up (protocol/transport/uplink.h): the pieces given leave in the order given, as many as the link takes
// by the next tick, and each run of them is followed by its parity: a value's pieces that leave one after another,
// each while the next waits, however many asks gave them.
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
		up.give(3, Ask{ a, 0, 0 }, four, 0, 0, nominal, false);
		const std::vector<Left> left = leave(up, 0, long_tick);
		CHECK(said(left, a, 3) == "0 1 2 3 0x4 ", said(left, a, 3));
		CHECK(left.size() == 5 && left[4].piece == parity_at(a, *four, 0, 4));
	}
	{
		Uplink up(times, nominal,true);
		up.give(3, Ask{ one, 0, 0 }, single, 0, 0, nominal, false);
		const std::vector<Left> left = leave(up, 0, long_tick);
		CHECK(said(left, one, 3) == "0 0x1 " && left.size() == 2 && left[1].piece.bytes == *single);
	}
	{
		Uplink up(times, nominal,true);
		up.give(3, Ask{ a, 0, 0 }, four, 0, 0, nominal, false);
		up.give(4, Ask{ b, 0, 0 }, four, 0, 0, nominal, false);
		const std::vector<Left> left = leave(up, 0, long_tick);
		CHECK(left.size() == 10);
		std::string order;
		for (const Left &l : left)
			order += std::format("{}{} ", l.to, l.piece.parity ? "p" : "");
		CHECK(order == "3 3 3 3 4 4 4 4 3p 4p ", order);
	}
	{
		Uplink up(times, nominal,false);
		up.give(3, Ask{ a, 0, 0 }, four, 0, 0, nominal, false);
		up.give(3, Ask{ one, 0, 0 }, single, 0, 0, nominal, false);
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
		up.give(3, Ask{ a, k * P, 10 * P }, big, 0, now, nominal, false);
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
	stop.give(3, Ask{ a, 0, 3 * P }, big, 0, 0, nominal, false);
	std::vector<Left> first = leave(stop, 0, long_tick);
	stop.give(3, Ask{ a, 3 * P, 2 * P }, big, 0, ms_ns(2000), nominal, false);
	std::vector<Left> second = leave(stop, ms_ns(2000), long_tick);
	CHECK(said(first, a, 3) == "0 1 2 0x3 " && said(second, a, 3) == "3 4 3x2 ", said(first, a, 3) + "| " + said(second, a, 3));
	// a piece of the middle given behind later ones (asked again: it was lost), while a run is under way: the run ends
	// where the value's order does, and the piece is a run of its own
	Uplink again(times, nominal,true);
	again.give(3, Ask{ a, 10 * P, 2 * P }, big, 0, 0, nominal, false);
	again.give(3, Ask{ a, 4 * P, P }, big, 0, 0, nominal, false);
	again.give(3, Ask{ a, 12 * P, 2 * P }, big, 0, 0, nominal, false);
	const std::vector<Left> mixed = leave(again, 0, long_tick);
	CHECK(said(mixed, a, 3) == "10 11 4 12 13 10x2 4x1 12x2 ", said(mixed, a, 3));
	// to one absent: its pieces are dropped, and nothing of a run of them follows
	Uplink gone(times, nominal,true);
	gone.give(3, Ask{ a, 0, 2 * P }, big, 0, 0, nominal, false);
	gone.give(4, Ask{ a, 0, 2 * P }, big, 0, 0, nominal, false);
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
	up.give(8, Ask{ snap, 0, 100 * P }, big, 0, 0, nominal, false);
	std::vector<Left> left = leave(up, 0, tick);
	size_t of_snap = left.size();
	CHECK(of_snap == (size_t)(2 * times.late / piece) + 1 && of_snap < 10, std::format("{} left", of_snap));
	CHECK(up.wanted_at() == up.free_at() - times.late);
	// a step's pieces given now: the next on the link, all of them, and no more of the snapshot with them
	up.give(3, Ask{ part, 0, 0 }, small, 0, 0, nominal, false);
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

// A piece asked again less than two trips after it left crossed its ask, and is not given again: a step's, if the ask
// echoes a datagram before the piece's (one that echoes the piece's, or a later, did not get it: it was lost); a
// snapshot's, whose datagram has no stamp, whatever the ask echoes. Asked later than that, either was lost
TEST(uplink_gives_no_piece_again_that_crossed_its_ask)
{
	const Timing times;
	const Name part = part_name(r1, 0, 0, 3), snap = snapshot_name(r1, 2, 16);
	const Uplink::Bytes one = value(P);
	Uplink up(times, nominal, false);
	up.give(3, Ask{ part, 0, 0 }, one, 0, 0, nominal, false);
	up.give(8, Ask{ snap, 0, 0 }, one, 0, 0, nominal, false);
	CHECK(leave(up, 0, long_tick).size() == 2);	// (the step's with stamp 1, the snapshot's with none)
	const uint64_t soon = times.crossing(nominal) / 2, late = up.free_at() + times.crossing(nominal);
	up.give(3, Ask{ part, 0, 0 }, one, 0, soon, nominal, false);
	up.give(8, Ask{ snap, 0, 0 }, one, 7, soon, nominal, false);
	CHECK(leave(up, soon, long_tick).empty());
	up.give(3, Ask{ part, 0, 0 }, one, 1, soon, nominal, false);
	CHECK(said(leave(up, soon, long_tick), part, 3) == "0 ");
	up.give(8, Ask{ snap, 0, 0 }, one, 7, late, nominal, false);
	CHECK(said(leave(up, late, long_tick), snap, 8) == "0 ");
}
