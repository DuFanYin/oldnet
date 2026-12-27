// Tests of a node's link up (protocol/transport/uplink.h): the pieces given leave in the order given, handed to the link
// as it comes free, and each run of them is followed by its parity: a value's pieces that leave one after another,
// each while the next waits, however many asks gave them. They leave class by class, in each class value by value in the
// order asked, and what waits before a value of its class is said and only goes down.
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
const uint64_t longest = 300 * P;	// a value still to be read is taken to be as long
const Link nominal{ ms_ns(24), 20, 0.001 };	// the link's profile: a run of 91 pieces at most

struct Left {
	int32_t to;
	Piece piece;
};

// what is handed to the link at `now`: a datagram a piece, of a piece's bytes and a header's
std::vector<Left> leave(Uplink &up, uint64_t now, int32_t absent = -1)
{
	std::vector<Left> out;
	up.drain(
		now, [&](int32_t to) { return to == absent; },
		[&](int32_t to, Piece &&p) {
			up.sent(p.bytes.size() + 100, now);
			out.push_back(Left{ to, std::move(p) });
		});
	return out;
}

// ... and from then on, the node called each time the link asks to be given more, until nothing waits
std::vector<Left> leave_all(Uplink &up, uint64_t now, int32_t absent = -1)
{
	std::vector<Left> out;
	for (uint64_t t = now, calls = 0; calls < 100000; t = std::max(up.wanted_at(), t), calls++) {
		for (Left &l : leave(up, t, absent))
			out.push_back(std::move(l));
		if (up.wanted_at() == 0)
			break;
	}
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

}	// namespace

// One ask's pieces, all leaving together: one run and its parity behind them; a value of one piece, the piece and the
// piece again. Two values to two nodes, their pieces given one value after the other: each run's parity goes behind
// what waited for a step when the run's last piece left; of values no step waits for, behind its own value's. Without the
// parity (Switches::parity), the pieces alone
TEST(uplink_parity_follows_a_run)
{
	const Timing times;
	const Name a = handed_name(r1, 0, 0), b = handed_name(r1, 1, 0), one = request_name(r1);
	const Uplink::Bytes four = value(3 * P + 100), single = value(40);
	{
		Uplink up(times, nominal, times.run(nominal), longest);
		up.give(3, Ask{ a, 0, 0 }, four, 0, nominal, Class::step);
		const std::vector<Left> left = leave_all(up, 0);
		CHECK(said(left, a, 3) == "0 1 2 3 0x4 ", said(left, a, 3));
		CHECK(left.size() == 5 && left[4].piece == parity_at(a, *four, 0, 4));
	}
	{
		Uplink up(times, nominal, times.run(nominal), longest);
		up.give(3, Ask{ one, 0, 0 }, single, 0, nominal, Class::step);
		const std::vector<Left> left = leave_all(up, 0);
		CHECK(said(left, one, 3) == "0 0x1 " && left.size() == 2 && left[1].piece.bytes == *single);
	}
	for (Class of : { Class::step, Class::bulk, Class::spare }) {
		Uplink up(times, nominal, times.run(nominal), longest);
		up.give(3, Ask{ a, 0, 0 }, four, 0, nominal, of);
		up.give(4, Ask{ b, 0, 0 }, four, 0, nominal, of);
		const std::vector<Left> left = leave_all(up, 0);
		CHECK(left.size() == 10);
		std::string order;
		for (const Left &l : left)
			order += std::format("{}{} ", l.to, l.piece.parity ? "p" : "");
		CHECK(order == (of == Class::step ? "3 3 3 3 4 4 4 4 3p 4p " : "3 3 3 3 3p 4 4 4 4 4p "), order);
	}
	{
		Uplink up(times, nominal, 0, longest);
		up.give(3, Ask{ a, 0, 0 }, four, 0, nominal, Class::step);
		up.give(3, Ask{ one, 0, 0 }, single, 0, nominal, Class::step);
		const std::vector<Left> left = leave_all(up, 0);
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
	Uplink up(times, nominal, times.run(nominal), longest);
	std::vector<Left> left;
	auto more = [&](const std::vector<Left> &m) { left.insert(left.end(), m.begin(), m.end()); };
	uint64_t now = 0;
	// ten pieces given at a time, five or six leaving by the next (a piece's datagram takes the link about 0.4 ms)
	const uint64_t tick = 5 * times.on_link(nominal,P + 100);
	for (uint32_t k = 0; k < 200; k += 10) {
		up.give(3, Ask{ a, k * P, 10 * P }, big, now, nominal, Class::step);
		more(leave(up, now));
		now += tick;
	}
	more(leave_all(up, now));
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
	Uplink stop(times, nominal, times.run(nominal), longest);
	stop.give(3, Ask{ a, 0, 3 * P }, big, 0, nominal, Class::step);
	std::vector<Left> first = leave_all(stop, 0);
	stop.give(3, Ask{ a, 3 * P, 2 * P }, big, ms_ns(2000), nominal, Class::step);
	std::vector<Left> second = leave_all(stop, ms_ns(2000));
	CHECK(said(first, a, 3) == "0 1 2 0x3 " && said(second, a, 3) == "3 4 3x2 ", said(first, a, 3) + "| " + said(second, a, 3));
	// a piece of the middle given behind later ones (asked again: it was lost), while a run is under way: the run ends
	// where the value's order does, and the piece is a run of its own
	Uplink again(times, nominal, times.run(nominal), longest);
	again.give(3, Ask{ a, 10 * P, 2 * P }, big, 0, nominal, Class::step);
	again.give(3, Ask{ a, 4 * P, P }, big, 0, nominal, Class::step);
	again.give(3, Ask{ a, 12 * P, 2 * P }, big, 0, nominal, Class::step);
	const std::vector<Left> mixed = leave_all(again, 0);
	CHECK(said(mixed, a, 3) == "10 11 4 12 13 10x2 4x1 12x2 ", said(mixed, a, 3));
	// to one absent: its pieces are dropped, and nothing of a run of them follows
	Uplink gone(times, nominal, times.run(nominal), longest);
	gone.give(3, Ask{ a, 0, 2 * P }, big, 0, nominal, Class::step);
	gone.give(4, Ask{ a, 0, 2 * P }, big, 0, nominal, Class::step);
	const std::vector<Left> kept = leave_all(gone, 0, 3);
	CHECK(said(kept, a, 3).empty() && said(kept, a, 4) == "0 1 0x2 " && kept.size() == 3);
}

// Pieces are handed to the link only as it comes free, whatever their class: no more than twice a call's lateness
// ahead (Timing::late), so that a piece given a moment later that is to go first has next to nothing before it. With
// pieces waiting, the node is to be called a lateness before the link has sent what it was given (wanted_at); called
// then each time, the link takes them one after another until none is left. A step's pieces given while a log's wait
// are the next handed over, before any more of the log's, and go no further ahead themselves
TEST(uplink_waits_for_the_link)
{
	const Timing times;
	const Name log = sum_name(r1, 1, 0, 16), part = part_name(r1, 0, 0, 3);
	const Uplink::Bytes big = value(100 * P), small = value(2 * P), long_part = value(20 * P);
	const uint64_t piece = times.on_link(nominal, P + 100);
	const size_t at_once = (size_t)(2 * times.late / piece) + 1;
	for (Class of : { Class::step, Class::bulk, Class::spare }) {
		Uplink up(times, nominal, 0, longest);
		CHECK(up.wanted_at() == 0);
		up.give(8, Ask{ log, 0, 100 * P }, big, 0, nominal, of);
		std::vector<Left> left = leave(up, 0);
		size_t of_log = left.size();
		CHECK(of_log == at_once && of_log < 10, std::format("{} left", of_log));
		CHECK(up.wanted_at() == up.free_at() - times.late);
		if (of == Class::step)
			continue;
		// a step's pieces given now: nothing more is handed over until the link asks; then they are, all of them, and no
		// more of the log's with them
		up.give(3, Ask{ part, 0, 0 }, small, 0, nominal, Class::step);
		CHECK(up.wanted_at() == up.free_at() - times.late && leave(up, 0).empty());
		left = leave(up, up.wanted_at());
		CHECK(left.size() >= 2 && said(left, part, 3) == "0 1 " && left[0].to == 3 && left[1].to == 3, std::format("{} left", left.size()));
		of_log += left.size() - 2;
		// the rest of the log's, the node called when the link asks: each time some leave, the link has not stood still,
		// and is given no more than twice the lateness ahead
		size_t calls = 0;
		for (uint64_t now = up.wanted_at(); now != 0; now = up.wanted_at()) {
			CHECK(up.free_at() == now + times.late);
			left = leave(up, now);
			CHECK(!left.empty() && said(left, part, 3).empty() && up.free_at() < now + 2 * times.late + piece);
			of_log += left.size();
			if (++calls > 1000)
				break;
		}
		CHECK(of_log == 100 && calls < 100, std::format("{} pieces in {} calls", of_log, calls));
	}
	// a step's own, more than go at once: handed over as the link asks, never further ahead
	Uplink up(times, nominal, 0, longest);
	up.give(3, Ask{ part, 0, 0 }, long_part, 0, nominal, Class::step);
	size_t pieces = 0, calls = 0;
	for (uint64_t now = 0; calls < 1000; now = up.wanted_at(), calls++) {
		const size_t left = leave(up, now).size();
		CHECK(left > 0 && left <= at_once && up.free_at() < now + 2 * times.late + piece);
		pieces += left;
		if (up.wanted_at() == 0)
			break;
	}
	CHECK(pieces == 20 && calls >= 3 && calls < 20, std::format("{} pieces in {} calls", pieces, calls));
}

// Three classes, whatever the order the pieces were given in: those a step waits for first, then a shard's weights for one
// on that shard, then what is only one more copy for its asker. One more copy's go as the others: handed to the link no
// more than twice a call's lateness ahead, the node to be called a lateness before the link has sent what it was given
TEST(uplink_one_more_copy_goes_last)
{
	const Timing times;
	const Name part = part_name(r1, 0, 0, 3), weights = weights_name(2, 0);
	const Uplink::Bytes big = value(20 * P), small = value(2 * P);
	const uint64_t piece = times.on_link(nominal, P + 100);
	Uplink up(times, nominal, 0, longest);
	up.give(7, Ask{ weights, 0, 20 * P }, big, 0, nominal, Class::spare);
	CHECK(up.wanted_at() > 0);
	up.give(8, Ask{ weights, 0, 2 * P }, big, 0, nominal, Class::bulk);
	up.give(3, Ask{ part, 0, 0 }, small, 0, nominal, Class::step);
	std::vector<Left> left = leave(up, 0);
	std::string order;
	for (const Left &l : left)
		order += std::format("{} ", l.to);
	const size_t ahead = left.size();
	CHECK(order.starts_with("3 3 8 8 7 ") && ahead < 10, order);
	size_t calls = 0;
	for (uint64_t now = up.wanted_at(); now != 0 && calls < 1000; now = up.wanted_at(), calls++) {
		CHECK(up.free_at() == now + times.late);
		const std::vector<Left> more = leave(up, now);
		CHECK(!more.empty() && up.free_at() < now + 2 * times.late + piece);
		left.insert(left.end(), more.begin(), more.end());
	}
	CHECK(left.size() == 24 && calls > 0 && calls < 24, std::format("{} pieces in {} calls", left.size(), calls));
}

// What no step waits for leaves only while it is asked for: its pieces still waiting when the asker has not asked for
// the value for said_still are dropped, each as its turn comes, and nothing more of it leaves; asked for again in that
// time, by the time the last ask was heard, they leave; asked for again after it, what did not leave is queued anew and
// leaves. What a step waits for leaves however long ago it was asked
TEST(uplink_gives_no_more_of_what_is_asked_no_more)
{
	const Timing times;
	const Name part = part_name(r1, 0, 0, 3), weights = weights_name(2, 0);
	const Uplink::Bytes big = value(40 * P);
	const uint64_t still = times.said_still(nominal);
	const auto count = [&](const std::vector<Left> &left, int32_t to) { return std::count_if(left.begin(), left.end(), [&](const Left &l) { return l.to == to; }); };
	{
		Uplink up(times, nominal, 0, longest);
		up.give(8, Ask{ weights, 0, 40 * P }, big, 0, nominal, Class::bulk);
		up.give(3, Ask{ part, 0, 40 * P }, big, 0, nominal, Class::step);
		std::vector<Left> left = leave_all(up, still + 1);
		CHECK(count(left, 3) == 40 && count(left, 8) == 0 && up.wanted_at() == 0, std::format("{} and {}", count(left, 3), count(left, 8)));
		// asked for again: all of it, none having left
		up.give(8, Ask{ weights, 0, 40 * P }, big, 2 * still, nominal, Class::bulk);
		left = leave_all(up, 2 * still);
		CHECK(count(left, 8) == 40, std::format("{}", count(left, 8)));
	}
	{
		Uplink up(times, nominal, 0, longest);
		up.give(8, Ask{ weights, 0, 40 * P }, big, 0, nominal, Class::spare);
		up.give(8, Ask{ weights, 0, 40 * P }, big, still / 2, nominal, Class::spare);	// (said again: nothing queued twice)
		CHECK(count(leave_all(up, still + 1), 8) == 40);
	}
	{	// one more copy alike: not asked for again, none of it leaves
		Uplink up(times, nominal, 0, longest);
		up.give(8, Ask{ weights, 0, 40 * P }, big, 0, nominal, Class::spare);
		CHECK(count(leave_all(up, still + 1), 8) == 0 && up.wanted_at() == 0);
	}
	{	// some left, and the asker says no more: the rest does not leave, though the link is free
		Uplink up(times, nominal, 0, longest);
		up.give(8, Ask{ weights, 0, 40 * P }, big, 0, nominal, Class::bulk);
		const std::vector<Left> first = leave(up, 0);
		const std::vector<Left> rest = leave_all(up, still + 1);
		CHECK(!first.empty() && first.size() < 40 && rest.empty() && up.wanted_at() == 0, std::format("{} then {}", first.size(), rest.size()));
	}
}

// Pieces that wait as one more copy for a node, asked for since as of a class before (the node is on that shard now), go
// with those of that class, behind what waits there; asked for as one more copy again, with those, behind what waits there
TEST(uplink_moves_what_is_asked_for_as_of_another_class)
{
	const Timing times;
	const Name w = weights_name(2, 0);
	const Uplink::Bytes two = value(2 * P);
	Uplink up(times, nominal, 0, longest);
	for (int32_t to : { 6, 7 })
		up.give(to, Ask{ w, 0, 0 }, two, 0, nominal, Class::spare);
	up.give(8, Ask{ w, 0, 0 }, two, 0, nominal, Class::bulk);
	CHECK(up.give(7, Ask{ w, 0, 0 }, two, 0, nominal, Class::bulk) == 2 * P);
	CHECK(up.waiting(Class::bulk) == 4 * P && up.ahead(6, w) == 0);
	CHECK(up.give(7, Ask{ w, 0, 0 }, two, 0, nominal, Class::spare) == 2 * P);
	CHECK(up.waiting(Class::bulk) == 2 * P);
	CHECK(up.give(6, Ask{ w, 0, 0 }, two, 0, nominal, Class::spare) == 0);
	std::string order;
	for (const Left &l : leave_all(up, 0))
		order += std::format("{}:{} ", l.to, l.piece.off / P);
	CHECK(order == "8:0 8:1 6:0 6:1 7:0 7:1 ", order);
}

// What waits before a value (Uplink::give, ahead): the bytes of its class given before it that have not left. It goes down
// as they leave, and never up: not for what is asked later, whose place is behind, nor for what is of a class before,
// which goes first all the same. A value still to be read has its place from when it was asked: read, it is given there,
// before what was asked after it; while it is not, what is behind it leaves, and what waits before it goes to nothing
TEST(uplink_says_what_waits_before_a_value)
{
	Timing times;
	const Name a = handed_name(r1, 0, 1), b = handed_name(r1, 0, 2), c = handed_name(r1, 0, 3), log = sum_name(r1, 1, 0, 16);
	const uint64_t piece = times.on_link(nominal, P + 100);
	times.late = piece - 1;	// (two pieces are handed to the link at a time)
	Uplink up(times, nominal, 0, longest);
	CHECK(up.give(1, Ask{ a, 0, 0 }, value(3 * P), 0, nominal, Class::step) == 0);
	up.asked(2, Ask{ b, 0, 0 }, Class::step, 0);
	CHECK(up.ahead(2, b) == 3 * P);
	CHECK(up.give(3, Ask{ c, 0, 0 }, value(P + 10), 0, nominal, Class::step) == 3 * P + longest);
	CHECK(up.give(8, Ask{ log, 0, 0 }, value(2 * P), 0, nominal, Class::bulk) == 0);
	// two pieces leave; asked again, what waits keeps its place
	CHECK(said(leave(up, 0), a, 1) == "0 1 ");
	CHECK(up.ahead(2, b) == P && up.give(3, Ask{ c, 0, 0 }, value(P + 10), 0, nominal, Class::step) == P + longest);
	CHECK(up.give(8, Ask{ log, 0, 0 }, value(2 * P), 0, nominal, Class::bulk) == 0);
	// b read, it is as long as it is: it leaves before c, asked for after it
	CHECK(up.give(2, Ask{ b, 0, 0 }, value(2 * P), 0, nominal, Class::step) == P && up.ahead(3, c) == 3 * P);
	std::string order;
	for (const Left &l : leave_all(up, 0))
		order += std::format("{} ", l.to);
	CHECK(order.starts_with("1 2 2 3 3 "), order);
	// not read, the line goes on past it, and nothing waits before it; let go of, it is as if it had left
	Uplink on(times, nominal, 0, longest);
	on.give(1, Ask{ a, 0, 0 }, value(3 * P), 0, nominal, Class::step);
	for (int32_t to : { 2, 4 })
		on.asked(to, Ask{ b, 0, 0 }, Class::step, 0);
	on.give(3, Ask{ c, 0, 0 }, value(P + 10), 0, nominal, Class::step);
	CHECK(on.ahead(2, b) == 3 * P && on.ahead(4, b) == 3 * P + longest);
	CHECK(leave_all(on, 0).size() == 5 && on.ahead(2, b) == 0 && on.ahead(4, b) == longest);
	on.let_go(2, b);
	CHECK(on.ahead(4, b) == 0);
	// what waits is of its class alone: a step's pieces go before a log's place, and are not counted in it
	Uplink two(times, nominal, 0, longest);
	two.asked(8, Ask{ log, 0, 0 }, Class::bulk, 0);
	two.give(1, Ask{ a, 0, 0 }, value(3 * P), 0, nominal, Class::step);
	CHECK(two.ahead(8, log) == 0 && two.waiting(Class::bulk) == longest && two.waiting(Class::step) == 3 * P);
	// what is next to leave of a class is to be read: the value asked for first is before all that waits there
	CHECK(two.reads_next(Class::bulk) && !two.reads_next(Class::step));
	two.give(2, Ask{ log, 0, 0 }, value(P), 0, nominal, Class::bulk);
	CHECK(two.reads_next(Class::bulk));
	two.let_go(8, log);
	two.asked(8, Ask{ log, 0, 0 }, Class::bulk, 0);
	CHECK(!two.reads_next(Class::bulk) && two.ahead(8, log) == P);
}

// Two values of four windows each, asked for a window at a time, the next once half of one came: the one asked for first
// leaves whole before the other, though the other's first window waited before its second was asked for. What waits before
// the other only goes down. A piece of the first that was lost, asked for again, goes before the other's
TEST(uplink_a_value_leaves_whole_before_the_next)
{
	const Timing times;
	const uint32_t window = pieces_of(times.window(nominal)) * P;
	const Name n[] = { weights_name(2, 0), weights_name(2, 1) };
	const Uplink::Bytes whole = value(4 * window);
	Uplink up(times, nominal, 0, 4 * window);
	uint32_t got[2] = {}, asked[2] = {};
	const auto asks = [&](int k, uint64_t now) {
		up.give(k, Ask{ n[k], got[k], window }, whole, now, nominal, Class::bulk);
		asked[k] = std::min(got[k] + window, 4 * window);
	};
	for (int k : { 0, 1 })
		asks(k, 0);
	uint32_t before = up.ahead(1, n[1]);
	CHECK(before == 4 * window && up.waiting(Class::bulk) == 8 * window);
	std::string order;	// whose pieces left, without repeats
	size_t pieces = 0;
	uint64_t said = 0;
	for (uint64_t now = 0; now < s_ns(5) && (got[0] < 4 * window || got[1] < 4 * window); now = std::max(up.wanted_at(), now + ms_ns(1))) {
		// (the asker that has nothing of its value yet says its ask again, as one that lacks a value does)
		if (got[1] == 0 && now >= said + times.ask_again(nominal)) {
			asks(1, now);
			said = now;
		}
		for (const Left &l : leave(up, now)) {
			if (order.empty() || order.back() != (char)('0' + l.to))
				order += (char)('0' + l.to);
			if (l.to == 0 && pieces++ == 10)	// lost
				continue;
			got[l.to] += (uint32_t)l.piece.bytes.size();
		}
		const uint32_t waits = up.ahead(1, n[1]);
		CHECK(waits <= before);
		before = waits;
		for (int k : { 0, 1 })
			if (asked[k] < 4 * window && got[k] + window / 2 >= asked[k])
				asks(k, now);
		if (got[0] == 4 * window - P && got[1] == 0) {	// all of the first but the one lost: asked for again
			up.give(0, Ask{ n[0], 10 * P, P }, whole, up.free_at() + times.crossing(nominal), nominal, Class::bulk);
			const std::vector<Left> next = leave(up, up.free_at());
			CHECK(!next.empty() && next[0].to == 0 && next[0].piece.off == 10 * P);
			got[0] += P;
			for (const Left &l : next)
				got[1] += l.to == 1 ? (uint32_t)l.piece.bytes.size() : 0;
		}
	}
	CHECK(got[0] == 4 * window && got[1] == 4 * window && before == 0, std::format("{} {}", got[0], got[1]));
}

// While a value's next window is not asked for the next value leaves, and the link does not wait; asked for in time again,
// it goes on before the other. Not asked for any more, its place goes once an ask that is wanted still would have been said
// again, and what it had yet to be given waits before nothing
TEST(uplink_a_value_asked_for_no_more_has_no_place)
{
	const Timing times;
	const uint32_t window = pieces_of(times.window(nominal)) * P;
	const Name n = weights_name(2, 0), m = weights_name(2, 1), k = weights_name(2, 2);
	const Uplink::Bytes whole = value(4 * window);
	const auto all_leaves = [&](Uplink &up, uint64_t &now) {
		std::string order;
		do {
			now = std::max(up.wanted_at(), now);
			for (const Left &l : leave(up, now))
				if (order.empty() || order.back() != (char)('0' + l.to))
					order += (char)('0' + l.to);
		} while (up.wanted_at() != 0);
		return order;
	};
	Uplink up(times, nominal, 0, 4 * window);
	uint64_t now = 0;
	up.give(1, Ask{ n, 0, window }, whole, now, nominal, Class::bulk);
	up.give(2, Ask{ m, 0, window }, whole, now, nominal, Class::bulk);
	up.asked(3, Ask{ k, 0, window }, Class::bulk, now);
	CHECK(all_leaves(up, now) == "12" && up.ahead(3, k) == 6 * window);
	up.give(2, Ask{ m, window, window }, whole, now, nominal, Class::bulk);
	up.give(1, Ask{ n, window, window }, whole, now, nominal, Class::bulk);
	CHECK(all_leaves(up, now) == "12" && up.ahead(3, k) == 4 * window);
	up.asked(3, Ask{ k, 0, window }, Class::bulk, now);
	up.forget(now, times.timeout);
	CHECK(up.ahead(3, k) == 4 * window && up.ahead(2, m) == 2 * window);
	now = up.free_at() + times.said_still(nominal) + 1;
	up.give(2, Ask{ m, 2 * window, window }, whole, now, nominal, Class::bulk);
	up.asked(3, Ask{ k, 0, window }, Class::bulk, now);
	up.forget(now, times.timeout);
	CHECK(up.ahead(3, k) == 2 * window && up.ahead(2, m) == 0);
}

// A piece asked again less than two trips after it left crossed its ask, and is not given again, whatever it is wanted
// for; asked later than that, it was lost, and is. Asked as lost, by an asker that knows so by what came after it, it is
// given again however lately it left
TEST(uplink_gives_no_piece_again_that_crossed_its_ask)
{
	const Timing times;
	const Name part = part_name(r1, 0, 0, 3), log = sum_name(r1, 1, 0, 16);
	const Uplink::Bytes one = value(P);
	Uplink up(times, nominal, 0, longest);
	up.give(3, Ask{ part, 0, 0 }, one, 0, nominal, Class::step);
	up.give(8, Ask{ log, 0, 0 }, one, 0, nominal, Class::bulk);
	CHECK(leave_all(up, 0).size() == 2);
	const uint64_t soon = times.crossing(nominal) / 2;
	up.give(3, Ask{ part, 0, 0 }, one, soon, nominal, Class::step);
	up.give(8, Ask{ log, 0, 0 }, one, soon, nominal, Class::bulk);
	CHECK(leave_all(up, soon).empty());
	up.give(3, Ask{ part, 0, 0, false, Class::step, true }, one, soon, nominal, Class::step);
	up.give(3, Ask{ part, 0, 0, false, Class::step, true }, one, soon, nominal, Class::step);	// (said twice: it waits once)
	CHECK(said(leave_all(up, soon), part, 3) == "0 ");
	const uint64_t late = up.free_at() + times.crossing(nominal);
	up.give(3, Ask{ part, 0, 0 }, one, late, nominal, Class::step);
	up.give(8, Ask{ log, 0, 0 }, one, late, nominal, Class::bulk);
	const std::vector<Left> again = leave_all(up, late);
	CHECK(said(again, part, 3) == "0 " && said(again, log, 8) == "0 ");
}
