// Tests of a node's uplink (protocol/transport/uplink.h).
#include <cstdint>
#include <format>
#include <string>
#include <vector>

#include "protocol/transport/pieces.h"
#include "protocol/transport/uplink.h"
#include "tests/check.h"
#include "tests/protocol/times.h"

using namespace protocol;

namespace {

const RequestId r1{ 9, 1 };
const uint64_t assumed_bytes = 300 * piece_bytes;           // the size assumed for a value still to be read
const Link nominal{ ns(common::ms_to_ns(24)), 20, 0.001 };  // a parity covers at most 91 pieces of it

struct SentPiece {
	int32_t asker;
	Piece piece;
};

// what is given to the link at `now`: a datagram per piece, with 100 bytes for its header
std::vector<SentPiece> send_ready(Uplink &uplink, uint64_t now, int32_t absent_node = -1)
{
	std::vector<SentPiece> out;
	uplink.send_ready_pieces(
		at(now), [&](int32_t asker) { return asker == absent_node; }, [&](int32_t asker, Piece &&piece) {
		uplink.occupy_link(piece.bytes.size() + 100, at(now));
		out.push_back(SentPiece{ asker, std::move(piece) });
	});
	return out;
}

// the same from `now` on, called each time the uplink asks to be, until nothing is queued
std::vector<SentPiece> send_all(Uplink &uplink, uint64_t now, int32_t absent_node = -1)
{
	std::vector<SentPiece> out;
	uint64_t time = now;
	for (int calls = 0; calls < 100000; calls++) {
		for (SentPiece &sent_piece : send_ready(uplink, time, absent_node))
			out.push_back(std::move(sent_piece));
		if (!uplink.next_wakeup_at())
			break;
		time = std::max(uplink.next_wakeup_at()->ns(), time);
	}
	return out;
}

// the pieces and parities of a value that left for a node: a piece as its index, a parity as "first index x count"
std::string describe_sent(const std::vector<SentPiece> &sent, const ValueName &name, int32_t asker)
{
	std::string text;
	for (const SentPiece &sent_piece : sent)
		if (sent_piece.asker == asker && sent_piece.piece.name == name)
			text += sent_piece.piece.parity_count
				? std::format("{}x{} ", sent_piece.piece.offset / piece_bytes,
					  sent_piece.piece.parity_count)
				: std::format("{} ", sent_piece.piece.offset / piece_bytes);
	return text;
}

// An ask that comes at `time`, of a node that has read all that was sent to it until then.
AskTimes asked_at(uint64_t time) { return { .came_at = at(time), .read_through = at(time) }; }

SharedBytes value(size_t size)
{
	std::vector<char> bytes(size);
	for (size_t k = 0; k < size; k++)
		bytes[k] = static_cast<char>(k * 31 + k / 7);
	return share(std::move(bytes));
}

}  // namespace

// With two values queued for two nodes, a parity goes behind everything queued at its priority if steps wait for that,
// and right behind its own value if none does.
TEST(uplink_sends_a_parity_after_each_group)
{
	const Timing timing;
	const ValueName value_a = stage_output_name(r1, 0, 0), value_b = stage_output_name(r1, 1, 0),
			one = request_name(r1);
	const SharedBytes four = value(3 * piece_bytes + 100), single = value(40);
	{
		Uplink uplink(timing, nominal, timing.max_parity_group(nominal), assumed_bytes);
		uplink.enqueue_pieces(3, Ask{ value_a, 0, 0 }, four, asked_at(0), nominal);
		const std::vector<SentPiece> sent = send_all(uplink, 0);
		CHECK(describe_sent(sent, value_a, 3) == "0 1 2 3 0x4 ", describe_sent(sent, value_a, 3));
		CHECK(sent.size() == 5 && sent[4].piece == make_parity(value_a, *four, 0, 4));
	}
	{
		Uplink uplink(timing, nominal, timing.max_parity_group(nominal), assumed_bytes);
		uplink.enqueue_pieces(3, Ask{ one, 0, 0 }, single, asked_at(0), nominal);
		const std::vector<SentPiece> sent = send_all(uplink, 0);
		CHECK(describe_sent(sent, one, 3) == "0 0x1 " && sent.size() == 2 && sent[1].piece.bytes == *single);
	}
	for (Priority priority : all_priorities) {
		Uplink uplink(timing, nominal, timing.max_parity_group(nominal), assumed_bytes);
		uplink.enqueue_pieces(3, Ask{ .name = value_a, .priority = priority }, four, asked_at(0), nominal);
		uplink.enqueue_pieces(4, Ask{ .name = value_b, .priority = priority }, four, asked_at(0), nominal);
		const std::vector<SentPiece> sent = send_all(uplink, 0);
		CHECK(sent.size() == 10);
		std::string order;
		for (const SentPiece &sent_piece : sent)
			order += std::format("{}{} ", sent_piece.asker, sent_piece.piece.parity_count ? "p" : "");
		CHECK(order == (is_for_step(priority) ? "3 3 3 3 4 4 4 4 3p 4p " : "3 3 3 3 3p 4 4 4 4 4p "), order);
	}
	{
		Uplink uplink(timing, nominal, 0, assumed_bytes);
		uplink.enqueue_pieces(3, Ask{ value_a, 0, 0 }, four, asked_at(0), nominal);
		uplink.enqueue_pieces(3, Ask{ one, 0, 0 }, single, asked_at(0), nominal);
		const std::vector<SentPiece> sent = send_all(uplink, 0);
		CHECK(sent.size() == 5 && describe_sent(sent, value_a, 3) == "0 1 2 3 " &&
			describe_sent(sent, one, 3) == "0 ");
	}
}

// A parity that waits behind what is queued after it holds its own bytes alone: whoever provided the value may let it
// go once its pieces have left.
TEST(uplink_a_waiting_parity_does_not_hold_the_value)
{
	const Timing timing;
	Uplink uplink(timing, nominal, timing.max_parity_group(nominal), assumed_bytes);
	const ValueName first = stage_output_name(r1, 0, 0), next = stage_output_name(r1, 1, 0);
	const SharedBytes provided = value(3 * piece_bytes + 100), long_value = value(60 * piece_bytes);
	const Piece parity = make_parity(first, *provided, 0, 4);
	uplink.enqueue_pieces(3, Ask{ first, 0, 0 }, provided, asked_at(0), nominal);
	uplink.enqueue_pieces(4, Ask{ next, 0, 0 }, long_value, asked_at(0), nominal);
	std::vector<SentPiece> sent;
	for (uint64_t time = 0; sent.size() < 10; time = std::max(uplink.next_wakeup_at()->ns(), time))
		for (SentPiece &sent_piece : send_ready(uplink, time))
			sent.push_back(std::move(sent_piece));
	CHECK(describe_sent(sent, first, 3) == "0 1 2 3 ", "its parity waits");
	CHECK_EQ(provided.use_count(), 1);
	for (SentPiece &sent_piece : send_all(uplink, common::s_to_ns(1)))
		sent.push_back(std::move(sent_piece));
	CHECK(std::ranges::any_of(sent, [&](const SentPiece &sent_piece) { return sent_piece.piece == parity; }));
}

// There is one parity for every 91 pieces (Timing::max_parity_group), and one for the rest.
TEST(uplink_parity_group_goes_on_over_several_asks)
{
	const Timing timing;
	const ValueName value_a = stage_output_name(r1, 0, 0);
	const SharedBytes big = value(200 * piece_bytes);
	CHECK(timing.max_parity_group(nominal) == 91);
	Uplink uplink(timing, nominal, timing.max_parity_group(nominal), assumed_bytes);
	std::vector<SentPiece> sent;
	auto add_all = [&](const std::vector<SentPiece> &batch) {
		sent.insert(sent.end(), batch.begin(), batch.end());
	};
	uint64_t now = 0;
	// Each ask covers ten pieces, and five or six leave before the next ask (a piece's datagram takes the link
	// about 0.4 ms).
	const uint64_t tick = (5 * timing.transmit_time(nominal, piece_bytes + 100)).ns();
	for (uint32_t first_piece = 0; first_piece < 200; first_piece += 10) {
		uplink.enqueue_pieces(
			3, Ask{ value_a, first_piece * piece_bytes, 10 * piece_bytes }, big, asked_at(now), nominal);
		add_all(send_ready(uplink, now));
		now += tick;
	}
	add_all(send_all(uplink, now));
	size_t pieces = 0;
	std::vector<std::string> parities;
	for (const SentPiece &sent_piece : sent)
		if (sent_piece.piece.parity_count)
			parities.push_back(std::format(
				"{}x{}", sent_piece.piece.offset / piece_bytes, sent_piece.piece.parity_count));
		else
			pieces++;
	CHECK(pieces == 200);
	CHECK(parities == (std::vector<std::string>{ "0x91", "91x91", "182x18" }),
		std::format("{} parities", parities.size()));
	for (const SentPiece &sent_piece : sent)
		if (sent_piece.piece.parity_count)
			CHECK(sent_piece.piece ==
				make_parity(value_a, *big, sent_piece.piece.offset, sent_piece.piece.parity_count));
	// a break: what was queued has left before more is
	Uplink with_break(timing, nominal, timing.max_parity_group(nominal), assumed_bytes);
	with_break.enqueue_pieces(3, Ask{ value_a, 0, 3 * piece_bytes }, big, asked_at(0), nominal);
	std::vector<SentPiece> first = send_all(with_break, 0);
	with_break.enqueue_pieces(
		3, Ask{ value_a, 3 * piece_bytes, 2 * piece_bytes }, big, asked_at(common::ms_to_ns(2000)), nominal);
	std::vector<SentPiece> second = send_all(with_break, common::ms_to_ns(2000));
	CHECK(describe_sent(first, value_a, 3) == "0 1 2 0x3 " && describe_sent(second, value_a, 3) == "3 4 3x2 ",
		describe_sent(first, value_a, 3) + "| " + describe_sent(second, value_a, 3));
	// A lost piece from before is asked for again and queued while a group is open: that group ends there, and the
	// piece is a group of its own.
	Uplink again(timing, nominal, timing.max_parity_group(nominal), assumed_bytes);
	again.enqueue_pieces(3, Ask{ value_a, 10 * piece_bytes, 2 * piece_bytes }, big, asked_at(0), nominal);
	again.enqueue_pieces(3, Ask{ value_a, 4 * piece_bytes, piece_bytes }, big, asked_at(0), nominal);
	again.enqueue_pieces(3, Ask{ value_a, 12 * piece_bytes, 2 * piece_bytes }, big, asked_at(0), nominal);
	const std::vector<SentPiece> mixed = send_all(again, 0);
	CHECK(describe_sent(mixed, value_a, 3) == "10 11 4 12 13 10x2 4x1 12x2 ", describe_sent(mixed, value_a, 3));
	// pieces for an absent node are dropped, and no parity of them follows
	Uplink one_absent(timing, nominal, timing.max_parity_group(nominal), assumed_bytes);
	one_absent.enqueue_pieces(3, Ask{ value_a, 0, 2 * piece_bytes }, big, asked_at(0), nominal);
	one_absent.enqueue_pieces(4, Ask{ value_a, 0, 2 * piece_bytes }, big, asked_at(0), nominal);
	const std::vector<SentPiece> kept = send_all(one_absent, 0, 3);
	CHECK(describe_sent(kept, value_a, 3).empty() && describe_sent(kept, value_a, 4) == "0 1 0x2 " &&
		kept.size() == 3);
}

// The link is given pieces at most two wakeup delays ahead (Timing::max_wakeup_delay), so that a more urgent piece
// queued a moment later hardly waits.
TEST(uplink_waits_for_the_link)
{
	const Timing timing;
	const ValueName log_value = sum_name(r1, 1, 0, 16), partial_sum = partial_sum_name(r1, 0, 0, 3);
	const SharedBytes big = value(100 * piece_bytes), small = value(2 * piece_bytes),
			  long_part = value(20 * piece_bytes);
	const uint64_t piece_time = timing.transmit_time(nominal, piece_bytes + 100).ns();
	const size_t max_pieces_ahead = 2 * timing.max_wakeup_delay.ns() / piece_time + 1;
	for (Priority priority : all_priorities) {
		Uplink uplink(timing, nominal, 0, assumed_bytes);
		CHECK(!uplink.next_wakeup_at());
		uplink.enqueue_pieces(8, Ask{ .name = log_value, .length = 100 * piece_bytes, .priority = priority },
			big, asked_at(0), nominal);
		std::vector<SentPiece> sent = send_ready(uplink, 0);
		size_t of_log = sent.size();
		CHECK(of_log == max_pieces_ahead && of_log < 10, std::format("{} left", of_log));
		const uint64_t wakeup_at = uplink.next_wakeup_at()->ns();
		CHECK(wakeup_at == of_log * piece_time - timing.max_wakeup_delay.ns());
		if (priority == Priority::step)
			continue;
		// The link has all it may be given, so a step's pieces queued at this moment wait. At the next call
		// they go first, before any more of the log's.
		uplink.enqueue_pieces(3, Ask{ partial_sum, 0, 0 }, small, asked_at(0), nominal);
		CHECK(uplink.next_wakeup_at() == at(wakeup_at) && send_ready(uplink, 0).empty());
		sent = send_ready(uplink, wakeup_at);
		CHECK(sent.size() >= 2 && describe_sent(sent, partial_sum, 3) == "0 1 " && sent[0].asker == 3 &&
				sent[1].asker == 3,
			std::format("{} left", sent.size()));
		of_log += sent.size() - 2;
		// The rest of the log's: at each call some leave, the link has not stood still, and it is given no more
		// than two delays ahead.
		const auto link_free_at = [&] { return (of_log + 2) * piece_time; };  // 2: the partial sum's pieces
		size_t calls = 0;
		for (std::optional<Time> wakeup = uplink.next_wakeup_at(); wakeup; wakeup = uplink.next_wakeup_at()) {
			const uint64_t now = wakeup->ns();
			CHECK(link_free_at() == now + timing.max_wakeup_delay.ns());
			sent = send_ready(uplink, now);
			of_log += sent.size();
			CHECK(!sent.empty() && describe_sent(sent, partial_sum, 3).empty() &&
				link_free_at() < now + 2 * timing.max_wakeup_delay.ns() + piece_time);
			if (++calls > 1000)
				break;
		}
		CHECK(of_log == 100 && calls < 100, std::format("{} pieces in {} calls", of_log, calls));
	}
	// more of a step's pieces than go at once: they too are given only as the link asks
	Uplink uplink(timing, nominal, 0, assumed_bytes);
	uplink.enqueue_pieces(3, Ask{ partial_sum, 0, 0 }, long_part, asked_at(0), nominal);
	size_t pieces = 0, calls = 0;
	uint64_t now = 0;
	for (; calls < 1000; calls++) {
		const size_t sent = send_ready(uplink, now).size();
		pieces += sent;
		CHECK(sent > 0 && sent <= max_pieces_ahead &&
			pieces * piece_time < now + 2 * timing.max_wakeup_delay.ns() + piece_time);
		if (!uplink.next_wakeup_at())
			break;
		now = uplink.next_wakeup_at()->ns();
	}
	CHECK(pieces == 20 && calls >= 3 && calls < 20, std::format("{} pieces in {} calls", pieces, calls));
}

TEST(uplink_sends_extra_copies_last)
{
	const Timing timing;
	const ValueName partial_sum = partial_sum_name(r1, 0, 0, 3), weights = weights_name(2, 0);
	const SharedBytes big = value(20 * piece_bytes), small = value(2 * piece_bytes);
	const uint64_t piece_time = timing.transmit_time(nominal, piece_bytes + 100).ns();
	Uplink uplink(timing, nominal, 0, assumed_bytes);
	uplink.enqueue_pieces(7, Ask{ .name = weights, .length = 20 * piece_bytes, .priority = Priority::extra_copy },
		big, asked_at(0), nominal);
	CHECK(uplink.next_wakeup_at().has_value());
	uplink.enqueue_pieces(8, Ask{ .name = weights, .length = 2 * piece_bytes, .priority = Priority::background },
		big, asked_at(0), nominal);
	uplink.enqueue_pieces(3, Ask{ partial_sum, 0, 0 }, small, asked_at(0), nominal);
	std::vector<SentPiece> sent = send_ready(uplink, 0);
	std::string order;
	for (const SentPiece &sent_piece : sent)
		order += std::format("{} ", sent_piece.asker);
	const size_t first_count = sent.size();
	CHECK(order.starts_with("3 3 8 8 7 ") && first_count < 10, order);
	size_t calls = 0;
	for (std::optional<Time> wakeup = uplink.next_wakeup_at(); wakeup && calls < 1000;
		wakeup = uplink.next_wakeup_at()) {
		const uint64_t now = wakeup->ns();
		calls++;
		CHECK(sent.size() * piece_time == now + timing.max_wakeup_delay.ns());
		const std::vector<SentPiece> more_sent = send_ready(uplink, now);
		sent.insert(sent.end(), more_sent.begin(), more_sent.end());
		CHECK(!more_sent.empty() &&
			sent.size() * piece_time < now + 2 * timing.max_wakeup_delay.ns() + piece_time);
	}
	CHECK(sent.size() == 24 && calls > 0 && calls < 24, std::format("{} pieces in {} calls", sent.size(), calls));
}

// What a step waits for leaves however old its ask is.
TEST(uplink_drops_pieces_no_longer_asked_for)
{
	const Timing timing;
	const ValueName partial_sum = partial_sum_name(r1, 0, 0, 3), weights = weights_name(2, 0);
	const SharedBytes big = value(40 * piece_bytes);
	const uint64_t expires_after = timing.ask_expires_after(nominal).ns();
	const auto count = [&](const std::vector<SentPiece> &sent, int32_t asker) {
		return std::count_if(sent.begin(), sent.end(),
			[&](const SentPiece &sent_piece) { return sent_piece.asker == asker; });
	};
	{
		Uplink uplink(timing, nominal, 0, assumed_bytes);
		uplink.enqueue_pieces(8,
			Ask{ .name = weights, .length = 40 * piece_bytes, .priority = Priority::background }, big,
			asked_at(0), nominal);
		uplink.enqueue_pieces(3, Ask{ partial_sum, 0, 40 * piece_bytes }, big, asked_at(0), nominal);
		std::vector<SentPiece> sent = send_all(uplink, expires_after + 1);
		CHECK(count(sent, 3) == 40 && count(sent, 8) == 0 && !uplink.next_wakeup_at(),
			std::format("{} and {}", count(sent, 3), count(sent, 8)));
		// asked for again: all of it leaves, as none had before
		uplink.enqueue_pieces(8,
			Ask{ .name = weights, .length = 40 * piece_bytes, .priority = Priority::background }, big,
			asked_at(2 * expires_after), nominal);
		sent = send_all(uplink, 2 * expires_after);
		CHECK(count(sent, 8) == 40, std::format("{}", count(sent, 8)));
	}
	{
		Uplink uplink(timing, nominal, 0, assumed_bytes);
		uplink.enqueue_pieces(8,
			Ask{ .name = weights, .length = 40 * piece_bytes, .priority = Priority::extra_copy }, big,
			asked_at(0), nominal);
		// repeated: nothing is queued twice
		uplink.enqueue_pieces(8,
			Ask{ .name = weights, .length = 40 * piece_bytes, .priority = Priority::extra_copy }, big,
			asked_at(expires_after / 2), nominal);
		CHECK(count(send_all(uplink, expires_after + 1), 8) == 40);
	}
	{  // an extra copy too: not asked for again, none of it leaves
		Uplink uplink(timing, nominal, 0, assumed_bytes);
		uplink.enqueue_pieces(8,
			Ask{ .name = weights, .length = 40 * piece_bytes, .priority = Priority::extra_copy }, big,
			asked_at(0), nominal);
		CHECK(count(send_all(uplink, expires_after + 1), 8) == 0 && !uplink.next_wakeup_at());
	}
	{  // some left before the asker stopped asking: the rest does not leave, though the link is free
		Uplink uplink(timing, nominal, 0, assumed_bytes);
		uplink.enqueue_pieces(8,
			Ask{ .name = weights, .length = 40 * piece_bytes, .priority = Priority::background }, big,
			asked_at(0), nominal);
		const std::vector<SentPiece> first = send_ready(uplink, 0);
		const std::vector<SentPiece> rest = send_all(uplink, expires_after + 1);
		CHECK(!first.empty() && first.size() < 40 && rest.empty() && !uplink.next_wakeup_at(),
			std::format("{} then {}", first.size(), rest.size()));
	}
}

// What a node is to give of a step leaves first, parities and all, however late it is asked for: a node that shares
// another's counterpart, or asks this node only as a holder, waits behind.
TEST(uplink_sends_what_it_is_to_give_before_what_it_only_holds)
{
	const Timing timing;
	const ValueName output = stage_output_name(r1, 0, 3), slice = slice_name(partial_sum_name(r1, 0, 0, 3), 0);
	const SharedBytes big = value(40 * piece_bytes), small = value(2 * piece_bytes);
	Uplink uplink(timing, nominal, timing.max_parity_group(nominal), assumed_bytes);
	const auto ask = [&](int32_t asker, const ValueName &name, const SharedBytes &bytes, Priority priority) {
		return uplink.enqueue_pieces(
			asker, Ask{ .name = name, .priority = priority }, bytes, asked_at(0), nominal);
	};
	// Nodes 6 and 7 ask for the whole output as of a holder, before the nodes ask that this one is to give it to.
	CHECK(ask(6, output, big, Priority::unpaired_step) == 0 &&
		ask(7, output, big, Priority::unpaired_step) == 40 * piece_bytes);
	CHECK(ask(3, output, big, Priority::step) == 0 && ask(4, slice, small, Priority::step) == 40 * piece_bytes);
	// What goes before does not count as ahead: of its own priority nothing is.
	CHECK(uplink.bytes_ahead_of(6, output) == 0 && uplink.bytes_ahead_of(7, output) == 40 * piece_bytes);
	CHECK(uplink.queued_bytes(Priority::step) == 42 * piece_bytes &&
		uplink.queued_bytes(Priority::unpaired_step) == 80 * piece_bytes);
	// A node that turns out to be paired with this one goes behind those before it at that priority.
	CHECK(ask(7, output, big, Priority::step) == 42 * piece_bytes && uplink.bytes_ahead_of(6, output) == 0);
	std::string order;  // whose pieces left, without repeats
	for (const SentPiece &sent_piece : send_all(uplink, 0)) {
		const std::string who =
			std::format("{}{} ", sent_piece.asker, sent_piece.piece.parity_count ? "p" : "");
		if (!order.ends_with(" " + who) && order != who)
			order += who;
	}
	CHECK(order == "3 4 7 3p 4p 7p 6 6p ", order);
}

// Asked for with its first priority again, the value goes to the end of that queue.
TEST(uplink_moves_a_value_asked_for_at_another_priority)
{
	const Timing timing;
	const ValueName weights = weights_name(2, 0);
	const SharedBytes two_pieces = value(2 * piece_bytes);
	Uplink uplink(timing, nominal, 0, assumed_bytes);
	for (int32_t asker : { 6, 7 })
		uplink.enqueue_pieces(asker, Ask{ .name = weights, .priority = Priority::extra_copy }, two_pieces,
			asked_at(0), nominal);
	uplink.enqueue_pieces(
		8, Ask{ .name = weights, .priority = Priority::background }, two_pieces, asked_at(0), nominal);
	CHECK(uplink.enqueue_pieces(7, Ask{ .name = weights, .priority = Priority::background }, two_pieces,
		      asked_at(0), nominal) == 2 * piece_bytes);
	CHECK(uplink.queued_bytes(Priority::background) == 4 * piece_bytes && uplink.bytes_ahead_of(6, weights) == 0);
	CHECK(uplink.enqueue_pieces(7, Ask{ .name = weights, .priority = Priority::extra_copy }, two_pieces,
		      asked_at(0), nominal) == 2 * piece_bytes);
	CHECK(uplink.queued_bytes(Priority::background) == 2 * piece_bytes);
	CHECK(uplink.enqueue_pieces(6, Ask{ .name = weights, .priority = Priority::extra_copy }, two_pieces,
		      asked_at(0), nominal) == 0);
	std::string order;
	for (const SentPiece &sent_piece : send_all(uplink, 0))
		order += std::format("{}:{} ", sent_piece.asker, sent_piece.piece.offset / piece_bytes);
	CHECK(order == "8:0 8:1 6:0 6:1 7:0 7:1 ", order);
}

// A value still to be read has its place from when it was asked for. What is behind it leaves meanwhile.
TEST(uplink_reports_the_bytes_ahead_of_a_value)
{
	Timing timing;
	const ValueName value_a = stage_output_name(r1, 0, 1), value_b = stage_output_name(r1, 0, 2),
			value_c = stage_output_name(r1, 0, 3), log_value = sum_name(r1, 1, 0, 16);
	const uint64_t piece_time = timing.transmit_time(nominal, piece_bytes + 100).ns();
	timing.max_wakeup_delay = ns(piece_time - 1);  // two pieces are given to the link at a time
	Uplink uplink(timing, nominal, 0, assumed_bytes);
	CHECK(uplink.enqueue_pieces(1, Ask{ value_a, 0, 0 }, value(3 * piece_bytes), asked_at(0), nominal) == 0);
	uplink.reserve_place(2, Ask{ value_b, 0, 0 }, at(0));
	CHECK(uplink.bytes_ahead_of(2, value_b) == 3 * piece_bytes);
	CHECK(uplink.enqueue_pieces(3, Ask{ value_c, 0, 0 }, value(piece_bytes + 10), asked_at(0), nominal) ==
		3 * piece_bytes + assumed_bytes);
	CHECK(uplink.enqueue_pieces(8, Ask{ .name = log_value, .priority = Priority::background },
		      value(2 * piece_bytes), asked_at(0), nominal) == 0);
	// two pieces leave; asked for again, a value keeps its place
	CHECK(describe_sent(send_ready(uplink, 0), value_a, 1) == "0 1 ");
	CHECK(uplink.bytes_ahead_of(2, value_b) == piece_bytes &&
		uplink.enqueue_pieces(3, Ask{ value_c, 0, 0 }, value(piece_bytes + 10), asked_at(0), nominal) ==
			piece_bytes + assumed_bytes);
	CHECK(uplink.enqueue_pieces(8, Ask{ .name = log_value, .priority = Priority::background },
		      value(2 * piece_bytes), asked_at(0), nominal) == 0);
	// value_b is read and counts with its real size: it leaves before value_c, which was asked for after it
	CHECK(uplink.enqueue_pieces(2, Ask{ value_b, 0, 0 }, value(2 * piece_bytes), asked_at(0), nominal) ==
			piece_bytes &&
		uplink.bytes_ahead_of(3, value_c) == 3 * piece_bytes);
	std::string order;
	for (const SentPiece &sent_piece : send_all(uplink, 0))
		order += std::format("{} ", sent_piece.asker);
	CHECK(order.starts_with("1 2 2 3 3 "), order);
	// value_b is not read: what is behind it leaves, and nothing is ahead of it. Once released, it does not count.
	Uplink not_read(timing, nominal, 0, assumed_bytes);
	not_read.enqueue_pieces(1, Ask{ value_a, 0, 0 }, value(3 * piece_bytes), asked_at(0), nominal);
	for (int32_t asker : { 2, 4 })
		not_read.reserve_place(asker, Ask{ value_b, 0, 0 }, at(0));
	not_read.enqueue_pieces(3, Ask{ value_c, 0, 0 }, value(piece_bytes + 10), asked_at(0), nominal);
	CHECK(not_read.bytes_ahead_of(2, value_b) == 3 * piece_bytes &&
		not_read.bytes_ahead_of(4, value_b) == 3 * piece_bytes + assumed_bytes);
	CHECK(send_all(not_read, 0).size() == 5 && not_read.bytes_ahead_of(2, value_b) == 0 &&
		not_read.bytes_ahead_of(4, value_b) == assumed_bytes);
	not_read.release_place(2, value_b);
	CHECK(not_read.bytes_ahead_of(4, value_b) == 0);
	// only its own priority counts: a step's pieces go before a log's place and are not counted ahead of it
	Uplink two_priorities(timing, nominal, 0, assumed_bytes);
	two_priorities.reserve_place(8, Ask{ .name = log_value, .priority = Priority::background }, at(0));
	two_priorities.enqueue_pieces(1, Ask{ value_a, 0, 0 }, value(3 * piece_bytes), asked_at(0), nominal);
	CHECK(two_priorities.bytes_ahead_of(8, log_value) == 0 &&
		two_priorities.queued_bytes(Priority::background) == assumed_bytes &&
		two_priorities.queued_bytes(Priority::step) == 3 * piece_bytes);
	// the first value in the queue is still to be read, so it is ahead of all that is queued
	CHECK(two_priorities.is_preparing_ahead_of_queue(Priority::background) &&
		!two_priorities.is_preparing_ahead_of_queue(Priority::step));
	two_priorities.enqueue_pieces(2, Ask{ .name = log_value, .priority = Priority::background }, value(piece_bytes),
		asked_at(0), nominal);
	CHECK(two_priorities.is_preparing_ahead_of_queue(Priority::background));
	two_priorities.release_place(8, log_value);
	two_priorities.reserve_place(8, Ask{ .name = log_value, .priority = Priority::background }, at(0));
	CHECK(!two_priorities.is_preparing_ahead_of_queue(Priority::background) &&
		two_priorities.bytes_ahead_of(8, log_value) == piece_bytes);
}

// Something of a value is owed to its asker from the first ask, whether or not the value is here, until its last piece
// has left or its place is given up.
TEST(uplink_owes_a_value_until_its_last_piece_has_left)
{
	const Timing timing;
	const ValueName held = stage_output_name(r1, 0, 1), read_later = stage_output_name(r1, 0, 2);
	Uplink uplink(timing, nominal, 0, assumed_bytes);
	CHECK(!uplink.owes(1, held));
	uplink.enqueue_pieces(1, Ask{ held, 0, 0 }, value(2 * piece_bytes), asked_at(0), nominal);
	uplink.reserve_place(2, Ask{ read_later, 0, 0 }, at(0));
	CHECK(uplink.owes(1, held) && uplink.owes(2, read_later) && !uplink.owes(2, held) &&
		!uplink.owes(1, read_later));
	CHECK(send_all(uplink, 0).size() == 2);
	CHECK(!uplink.owes(1, held) && uplink.owes(2, read_later));
	uplink.release_place(2, read_later);
	CHECK(!uplink.owes(2, read_later));
}

// A value that was sent in part and must be read from storage again keeps its place and its size: the bytes ahead of
// the value behind it do not grow.
TEST(uplink_keeps_the_size_of_a_value_that_is_read_again)
{
	Timing timing;
	timing.max_wakeup_delay = timing.transmit_time(nominal, piece_bytes + 100) - ns(1);  // two pieces a call
	const ValueName value_a = stage_output_name(r1, 0, 0), value_b = stage_output_name(r1, 1, 0);
	Uplink uplink(timing, nominal, 0, assumed_bytes);
	uplink.enqueue_pieces(1, Ask{ value_a, 0, 0 }, value(4 * piece_bytes), asked_at(0), nominal);
	uplink.enqueue_pieces(2, Ask{ value_b, 0, 0 }, value(piece_bytes), asked_at(0), nominal);
	CHECK(uplink.bytes_ahead_of(2, value_b) == 4 * piece_bytes);
	CHECK(describe_sent(send_ready(uplink, 0), value_a, 1) == "0 1 ");
	CHECK(uplink.bytes_ahead_of(2, value_b) == 2 * piece_bytes);
	// the node has dropped the first value meanwhile, and is asked for it again
	uplink.reserve_place(1, Ask{ value_a, 0, 0 }, at(0));
	CHECK(uplink.bytes_ahead_of(2, value_b) == 2 * piece_bytes);
	// and again while it is read: its place still has its size
	uplink.reserve_place(1, Ask{ value_a, 0, 0 }, at(0));
	CHECK(uplink.bytes_ahead_of(2, value_b) == 2 * piece_bytes);
	// a value that never was there counts for the size assumed, as before
	uplink.reserve_place(3, Ask{ stage_output_name(r1, 2, 0), 0, 0 }, at(0));
	CHECK(uplink.queued_bytes(Priority::step) == 2 * piece_bytes + piece_bytes + assumed_bytes);
}

// Two values of four windows each are asked for a window at a time, the next once half of one has arrived. A lost piece
// of the first value, asked for again, goes before the second value.
TEST(uplink_sends_a_value_whole_before_the_next)
{
	const Timing timing;
	const uint32_t window = count_pieces(timing.window_bytes(nominal)) * piece_bytes;
	const ValueName names[] = { weights_name(2, 0), weights_name(2, 1) };
	const SharedBytes whole = value(4 * window);
	Uplink uplink(timing, nominal, 0, 4 * window);
	uint32_t received[2] = {}, asked[2] = {};
	const auto ask = [&](int32_t node, uint64_t now) {
		uplink.enqueue_pieces(node,
			Ask{ .name = names[node],
				.offset = received[node],
				.length = window,
				.priority = Priority::background },
			whole, asked_at(now), nominal);
		asked[node] = std::min(received[node] + window, 4 * window);
	};
	for (int32_t node : { 0, 1 })
		ask(node, 0);
	uint32_t ahead_before = uplink.bytes_ahead_of(1, names[1]);
	CHECK(ahead_before == 4 * window && uplink.queued_bytes(Priority::background) == 8 * window);
	std::string order;  // whose pieces left, without repeats
	size_t pieces = 0;
	uint64_t last_asked_at = 0;
	for (uint64_t now = 0; now < common::s_to_ns(5) && (received[0] < 4 * window || received[1] < 4 * window);
		now = std::max(uplink.next_wakeup_at().value_or(no_time).ns(), now + common::ms_to_ns(1))) {
		// The asker that has nothing of its value yet repeats its ask.
		if (received[1] == 0 && at(now) >= at(last_asked_at) + timing.retry_interval(nominal)) {
			ask(1, now);
			last_asked_at = now;
		}
		for (const SentPiece &sent_piece : send_ready(uplink, now)) {
			if (order.empty() || order.back() != static_cast<char>('0' + sent_piece.asker))
				order += static_cast<char>('0' + sent_piece.asker);
			if (sent_piece.asker == 0 && pieces++ == 10)  // lost
				continue;
			received[sent_piece.asker] += static_cast<uint32_t>(sent_piece.piece.bytes.size());
		}
		const uint32_t ahead = uplink.bytes_ahead_of(1, names[1]);
		CHECK(ahead <= ahead_before);
		ahead_before = ahead;
		for (int32_t node : { 0, 1 })
			if (asked[node] < 4 * window && received[node] + window / 2 >= asked[node])
				ask(node, now);
		// the first value lacks only the lost piece: it is asked for again
		if (received[0] == 4 * window - piece_bytes && received[1] == 0) {
			const uint64_t link_free_at = (*uplink.next_wakeup_at() + timing.max_wakeup_delay).ns();
			uplink.enqueue_pieces(0,
				Ask{ .name = names[0],
					.offset = 10 * piece_bytes,
					.length = piece_bytes,
					.priority = Priority::background },
				whole, asked_at((at(link_free_at) + timing.in_flight_time(nominal)).ns()), nominal);
			const std::vector<SentPiece> next = send_ready(uplink, link_free_at);
			CHECK(!next.empty() && next[0].asker == 0 && next[0].piece.offset == 10 * piece_bytes);
			received[0] += piece_bytes;
			for (const SentPiece &sent_piece : next)
				received[1] += sent_piece.asker == 1
					? static_cast<uint32_t>(sent_piece.piece.bytes.size())
					: 0;
		}
	}
	CHECK(received[0] == 4 * window && received[1] == 4 * window && ahead_before == 0,
		std::format("{} {}", received[0], received[1]));
}

// While a value's next window is not asked for, the next value leaves. Asked for again in time, the first keeps its
// place before the others.
TEST(uplink_frees_the_place_of_a_value_no_longer_asked_for)
{
	const Timing timing;
	const uint32_t window = count_pieces(timing.window_bytes(nominal)) * piece_bytes;
	const ValueName first = weights_name(2, 0), second = weights_name(2, 1), third = weights_name(2, 2);
	const SharedBytes whole = value(4 * window);
	const auto senders_order = [&](Uplink &uplink, uint64_t &now) {
		std::string order;
		do {
			now = std::max(uplink.next_wakeup_at().value_or(no_time).ns(), now);
			for (const SentPiece &sent_piece : send_ready(uplink, now))
				if (order.empty() || order.back() != static_cast<char>('0' + sent_piece.asker))
					order += static_cast<char>('0' + sent_piece.asker);
		} while (uplink.next_wakeup_at());
		return order;
	};
	Uplink uplink(timing, nominal, 0, 4 * window);
	uint64_t now = 0;
	uplink.enqueue_pieces(1, Ask{ .name = first, .length = window, .priority = Priority::background }, whole,
		asked_at(now), nominal);
	uplink.enqueue_pieces(2, Ask{ .name = second, .length = window, .priority = Priority::background }, whole,
		asked_at(now), nominal);
	uplink.reserve_place(3, Ask{ .name = third, .length = window, .priority = Priority::background }, at(now));
	CHECK(senders_order(uplink, now) == "12" && uplink.bytes_ahead_of(3, third) == 6 * window);
	uplink.enqueue_pieces(2,
		Ask{ .name = second, .offset = window, .length = window, .priority = Priority::background }, whole,
		asked_at(now), nominal);
	uplink.enqueue_pieces(1,
		Ask{ .name = first, .offset = window, .length = window, .priority = Priority::background }, whole,
		asked_at(now), nominal);
	CHECK(senders_order(uplink, now) == "12" && uplink.bytes_ahead_of(3, third) == 4 * window);
	uplink.reserve_place(3, Ask{ .name = third, .length = window, .priority = Priority::background }, at(now));
	uplink.expire_records(at(now));
	CHECK(uplink.bytes_ahead_of(3, third) == 4 * window && uplink.bytes_ahead_of(2, second) == 2 * window);
	// The link is given pieces at most two wakeup delays ahead, and one piece more.
	now += (2 * timing.max_wakeup_delay + timing.transmit_time(nominal, piece_bytes + 100) +
		timing.ask_expires_after(nominal))
		       .ns();
	uplink.enqueue_pieces(2,
		Ask{ .name = second, .offset = 2 * window, .length = window, .priority = Priority::background }, whole,
		asked_at(now), nominal);
	uplink.reserve_place(3, Ask{ .name = third, .length = window, .priority = Priority::background }, at(now));
	uplink.expire_records(at(now));
	CHECK(uplink.bytes_ahead_of(3, third) == 2 * window && uplink.bytes_ahead_of(2, second) == 0);
}

// What left after that is on its way to the asker, or waits there. An ask that comes late says what its asker had read
// when it asked. A piece may also come after what left behind it, by a jitter, unless the ask says that it was lost.
TEST(uplink_sends_again_only_what_left_before_the_asker_had_read)
{
	const Timing timing;
	const Link link{ .one_way_delay = ns(common::ms_to_ns(24)),
		.up_mbit = 20,
		.loss = 0.001,
		.max_jitter = ns(common::ms_to_ns(4)) };
	const ValueName partial_sum = partial_sum_name(r1, 0, 0, 3);
	const SharedBytes one_piece = value(piece_bytes);
	Uplink uplink(timing, link, 0, assumed_bytes);
	const auto pieces_after = [&](Time came_at, Time read_through, bool is_for_lost_bytes) {
		const Ask ask{ .name = partial_sum, .is_for_lost_bytes = is_for_lost_bytes };
		const AskTimes times{ .came_at = came_at, .read_through = read_through };
		CHECK(uplink.enqueue_pieces(3, ask, one_piece, times, link) == 0);
		uplink.enqueue_pieces(3, ask, one_piece, times, link);  // asked for twice: it is queued once
		return send_all(uplink, came_at.ns()).size();
	};
	const auto left_after = [&](Time sent_at) { return sent_at + timing.transmit_time(link, piece_bytes + 100); };
	Time now = at(common::s_to_ns(1.0));
	CHECK_EQ(pieces_after(now, no_time, false), 1, "none was sent before");
	Time left_at = left_after(now);
	now += ns(common::ms_to_ns(200));
	CHECK_EQ(pieces_after(now, no_time, false), 0, "it has heard nothing yet");
	CHECK_EQ(pieces_after(now, left_at, false), 0, "the piece may be late by a jitter");
	CHECK_EQ(pieces_after(now, left_at + link.max_jitter, false), 1);
	left_at = left_after(now);
	now += ns(common::ms_to_ns(100));
	const Time earliest = no_time + (left_at - (no_time + timing.max_read_through_error(link)));
	CHECK_EQ(pieces_after(now, at(earliest.ns() - 1), true), 0, "an ask that comes late");
	CHECK_EQ(pieces_after(now, earliest, true), 1);
}
