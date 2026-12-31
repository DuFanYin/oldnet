// Tests of one node (protocol/node/node.h): a value in pieces. What is asked for next, a lost piece made again from a
// parity, pieces lost on their way. And the counts of the words that only an optimization says.
#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/node/node.h"
#include "tests/check.h"
#include "tests/protocol/node/harness.h"
#include "tests/protocol/times.h"

using namespace node_tests;

namespace {

// Stage 0's output for a step of one token, in four pieces, the last one short.
Bytes four_piece_output()
{
	Bytes bytes = stage_output_bytes(11, 'a');
	for (size_t k = bytes.size(); k < 3 * piece_bytes + 100; k++)
		bytes.push_back(static_cast<char>(k * 31 + k / 7));
	return bytes;
}

// Node 1, on the last of two stages of one shard, computes a request and lacks stage 0's output of step 0, which has
// four pieces.
struct MissingStageOutput : OneNode {
	const RequestId request_a{ 5, 1 };
	const ValueName stage_output = stage_output_name(request_a, 0, 0),
			next_stage_output = stage_output_name(request_a, 0, 1);
	const Bytes bytes = four_piece_output();

	MissingStageOutput() { begin_request(short_request(request_a)); }
	Piece piece(uint32_t index) const { return make_piece(stage_output, bytes, index * piece_bytes); }
	Piece parity(uint32_t first, uint32_t count) const
	{
		return make_parity(stage_output, bytes, first * piece_bytes, count);
	}
	bool has_computed_with_it() const
	{
		return compute.jobs.size() == 1 &&
			compute.jobs[0].hidden_state == Bytes(bytes.begin() + 8, bytes.end());
	}
};

}  // namespace

// When half of a window has come, the rest is asked for together with as much again. A value's last window has nothing
// after it, so it is not asked for again. These four pieces are one window.
TEST(node_asks_for_nothing_past_the_last_window_of_a_value)
{
	MissingStageOutput fixture;
	CHECK(fixture.network.asked(0, fixture.stage_output));
	Bytes bytes = stage_output_bytes(11, 'a');
	bytes.resize(4 * piece_bytes, 'a');
	fixture.network.sent.clear();
	fixture.receive_value(make_piece(fixture.stage_output, bytes, 0));
	CHECK(!fixture.network.asked_any(fixture.stage_output));
	fixture.receive_value(make_piece(fixture.stage_output, bytes, piece_bytes));
	CHECK(!fixture.network.asked_any(fixture.stage_output));
}

// ---- parities

TEST(node_rebuilds_the_only_missing_piece_of_a_parity_group)
{
	for (uint32_t lost = 0; lost < 4; lost++) {
		MissingStageOutput fixture;
		for (uint32_t index = 0; index < 4; index++)
			if (index != lost)
				fixture.receive_value(fixture.piece(index));
		CHECK(fixture.compute.jobs.empty());
		const uint64_t unused = fixture.unused_pieces();
		fixture.receive_value(fixture.parity(0, 4));
		CHECK(fixture.has_computed_with_it() && fixture.unused_pieces() == unused, std::to_string(lost));
	}
}

// Two parities are not kept: one whose pieces have all come, and one whose group is not in the value.
TEST(node_keeps_a_parity_until_only_one_piece_of_its_group_is_missing)
{
	MissingStageOutput fixture;
	fixture.receive_value(fixture.piece(0));
	fixture.receive_value(fixture.piece(3));
	const uint64_t memory_before = fixture.node.held_bytes().values(), unused = fixture.unused_pieces();
	fixture.receive_value(fixture.parity(3, 1));  // its piece has come
	Piece bad_parity = fixture.parity(0, 4);
	bad_parity.parity_count = 5;  // more pieces than the value has
	fixture.receive_value(bad_parity);
	CHECK(fixture.unused_pieces() == unused + 2 && fixture.node.held_bytes().values() == memory_before &&
		fixture.compute.jobs.empty());
	fixture.receive_value(fixture.parity(0, 4));
	CHECK(fixture.unused_pieces() == unused + 2 &&
		fixture.node.held_bytes().values() == memory_before + piece_bytes && fixture.compute.jobs.empty());
	fixture.receive_value(fixture.piece(2));
	CHECK(fixture.has_computed_with_it());
}

// Both parities come before any piece of their groups, pieces 0 and 1 and pieces 2 and 3. Piece 3 makes piece 2 with
// the later one. Piece 1 would make piece 0 with the first one.
TEST(node_keeps_only_the_later_of_two_parities)
{
	MissingStageOutput fixture;
	fixture.receive_value(fixture.parity(0, 2));
	const uint64_t memory_with_one = fixture.node.held_bytes().values();
	fixture.receive_value(fixture.parity(2, 2));
	CHECK(fixture.node.held_bytes().values() == memory_with_one);
	fixture.receive_value(fixture.piece(1));
	fixture.receive_value(fixture.piece(3));
	CHECK(fixture.compute.jobs.empty());
	fixture.receive_value(fixture.piece(0));
	CHECK(fixture.has_computed_with_it());
}

// The parity of a value of one piece is that piece.
TEST(node_takes_a_value_of_one_piece_from_its_parity)
{
	OneNode fixture;
	const RequestId request_a{ 5, 1 };
	set_computed_request(fixture.last_node_message, request_a);
	fixture.hear_last_node();
	fixture.receive_value(make_parity(request_name(request_a), encode_request(short_request(request_a)), 0, 1));
	fixture.finish_mark_writes();
	CHECK(fixture.lane.record().has_request && fixture.unused_pieces() == 0);
}

// Node 2 is asked for its stage's output of step 0, which has four pieces, and for the request, which is one piece: the
// parity of one piece is that piece again. Asks are not kept here, so the parities are the only words of an
// optimization that the node says (Node::Counts).
TEST(node_sends_a_parity_after_the_pieces_of_a_value)
{
	const RequestId request_a{ 9, 1 };
	const ValueName output = stage_output_name(request_a, 1, 0);
	for (const bool parity : { false, true }) {
		OneNode fixture({
			.layout = make_block_layout(2, 2, 9, 1),
			.id = 2,
			.settings = { .kept_asks = 0, .parity = parity },
		});
		fixture.begin_request(short_request(request_a));
		fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
		CHECK(fixture.compute.jobs.size() == 1);
		// (The compute side produces all but the first eight bytes, the number of tokens and the token.)
		const Bytes value = four_piece_output();
		fixture.finish_stage_output(Bytes(value.begin() + 8, value.end()));
		CHECK(fixture.lane.is_in_memory(output));
		// Node 3 asks for the value. Returns the pieces of it that node 3 is sent over the next ticks.
		const auto pieces_sent = [&](const ValueName &name) {
			fixture.network.sent.clear();
			fixture.hear({
				.node = 3,
				.shard = 3,
				.computed_request = request_a,
				.record = { .has_request = true },
				.asks = { Ask{ name } },
				.wants_answer = true,
			});
			fixture.finish_header_reads();
			for (int k = 0; k < 4; k++)
				fixture.tick();
			std::vector<Piece> pieces;
			for (const Sent &datagram : fixture.network.sent)
				if (datagram.to == 3 && datagram.piece && datagram.piece->name == name)
					pieces.push_back(*datagram.piece);
			return pieces;
		};
		const std::vector<Piece> pieces = pieces_sent(output);
		CHECK(pieces.size() == (parity ? 5 : 4), std::format("{} pieces", pieces.size()));
		for (uint32_t index = 0; index < 4; index++)
			CHECK(pieces[index] == make_piece(output, value, index * piece_bytes), std::to_string(index));
		if (parity) {
			CHECK(pieces[4] == make_parity(output, value, 0, 4));
			Bytes without_piece_2 = value;
			std::fill_n(without_piece_2.begin() + 2 * piece_bytes, piece_bytes, 0);
			CHECK(rebuild_piece(pieces[4], without_piece_2, 2) == pieces[2].bytes);
		}
		const Bytes request = encode_request(short_request(request_a));
		const std::vector<Piece> request_pieces = pieces_sent(request_name(request_a));
		CHECK(request_pieces.size() == (parity ? 2 : 1), std::format("{} pieces", request_pieces.size()));
		CHECK(request_pieces[0] == make_piece(request_name(request_a), request, 0));
		if (parity) {
			CHECK(request_pieces[1] == make_parity(request_name(request_a), request, 0, 1));
			CHECK(request_pieces[1].parity_count == 1 && request_pieces[1].bytes == request);
		}
		const uint64_t words = fixture.node.counts().optimization_words;
		CHECK(words == (parity ? 2 : 0), std::to_string(words));
	}
}

// ---- what was lost on its way

namespace {

// The same node. It has also asked for the next step's input, and node 0 is asked for both.
struct LosingPieces : MissingStageOutput {
	void receive_from(int32_t sender, const Piece &piece) { receive_piece(sender, piece); }
	// Node 0 answers that it keeps both asks, or only that it heard them.
	void hear_producer(bool keeps_asks)
	{
		CHECK(network.asked(0, stage_output) && network.asked(0, next_stage_output));
		NodeMessage message{
			.node = 0, .shard = 0, .computed_request = request_a, .echo = network.last_stamps.at(0)
		};
		if (keeps_asks)
			message.answers = { kept_answer(stage_output), kept_answer(next_stage_output) };
		hear(message);
		network.sent.clear();
	}
	// What it asked for as lost that long after: "0:1+2 " is node 0, two pieces from piece 1 on.
	std::string asked_as_lost_after(double ms)
	{
		advance(common::ms_to_ns(ms));
		std::string lost;
		for (const Sent &datagram : network.sent)
			for (const Ask &ask : datagram.asks)
				if (ask.name == stage_output && ask.is_for_lost_bytes)
					lost += std::format("{}:{}+{} ", datagram.to, ask.offset / piece_bytes,
						ask.length / piece_bytes);
		return lost;
	}
};

}  // namespace

// What came after a piece shows that the piece was lost, once the max jitter (4 ms) has passed. Here a parity comes
// with two pieces of its group missing: those two are asked for, and nothing else. If one of them comes within the
// span, nothing is asked for.
TEST(node_asks_at_once_for_the_pieces_a_parity_shows_lost)
{
	for (const bool one_comes_late : { false, true }) {
		LosingPieces fixture;
		fixture.hear_presence(0, 0);
		fixture.receive_from(0, fixture.piece(0));
		fixture.receive_from(0, fixture.piece(3));
		fixture.network.sent.clear();
		fixture.receive_from(0, fixture.parity(0, 4));
		if (one_comes_late) {  // within the span: the parity makes the other piece
			fixture.now += common::ms_to_ns(2);
			fixture.receive_from(0, fixture.piece(2));
			CHECK(fixture.compute.jobs.size() == 1);
			CHECK(fixture.asked_as_lost_after(3) == "");
			CHECK(fixture.asked_as_lost_after(5) == "");
			continue;
		}
		CHECK(fixture.asked_as_lost_after(3) == "");
		CHECK(fixture.asked_as_lost_after(1.5) == "0:1+2 ");
		CHECK(fixture.asked_as_lost_after(5) == "0:1+2 ");  // no second time
	}
}

// The first piece of a value that a node produced later shows that an earlier value of that node was lost, all of it,
// if the node had said that it keeps the ask for it. It shows nothing if the node had not said so (it may send the
// value only now), nor if the piece came from another node.
TEST(node_asks_at_once_for_a_value_that_a_later_one_shows_lost)
{
	const Piece next_piece = make_piece(stage_output_name(RequestId{ 5, 1 }, 0, 1), stage_output_bytes(12, 'b'), 0);
	{
		LosingPieces fixture;
		fixture.hear_producer(true);
		fixture.receive_from(0, next_piece);
		CHECK(fixture.asked_as_lost_after(3) == "");
		const std::string lost = fixture.asked_as_lost_after(1.5);
		CHECK(lost.starts_with("0:0+"), lost);          // from its start: a window
		CHECK(fixture.asked_as_lost_after(5) == lost);  // no second time
	}
	{  // it had not said that it keeps the ask
		LosingPieces fixture;
		fixture.hear_producer(false);
		fixture.receive_from(0, next_piece);
		CHECK(fixture.asked_as_lost_after(3) == "");
		CHECK(fixture.asked_as_lost_after(5) == "");
	}
	{  // the piece came from a node that was not asked for it
		LosingPieces fixture;
		fixture.hear_producer(true);
		fixture.receive_from(2, next_piece);
		CHECK(fixture.asked_as_lost_after(3) == "");
		CHECK(fixture.asked_as_lost_after(5) == "");
	}
}

// ---- the words that only an optimization says

namespace {

// The words of optimizations in all that a node sent, by kind. slot_asks counts asks of the core protocol: only for
// what is held now, for values that need a provider slot.
struct WordCounts {
	uint64_t refreshes = 0, refresh_answers = 0, lost_marks = 0, kept_answers = 0, only_if_held_asks = 0,
		 parities = 0;
	int slot_asks = 0;

	uint64_t total() const
	{
		return refreshes + refresh_answers + lost_marks + kept_answers + only_if_held_asks + parities;
	}
	uint64_t kept_ask_total() const { return total() - (lost_marks + parities); }
};

WordCounts count_words(const OneNode &fixture)
{
	WordCounts counted;
	for (const Sent &datagram : fixture.network.sent) {
		if (datagram.piece) {
			counted.parities += datagram.piece->parity_count != 0;
			continue;
		}
		counted.refreshes += datagram.kept_ask_refresh.has_value();
		counted.refresh_answers += datagram.kept_ask_refresh_answer.has_value();
		for (const Ask &ask : datagram.asks) {
			counted.lost_marks += ask.is_for_lost_bytes;
			const bool is_with_slot = is_range(ask.name) || !is_for_step(ask.priority);
			counted.only_if_held_asks += ask.only_if_held && !is_with_slot;
			counted.slot_asks += ask.only_if_held && is_with_slot;
		}
		for (const Answer &answer : datagram.answers)
			counted.kept_answers += answer.is_ask_kept();
	}
	return counted;
}

// Checks that the node counted each of them once, and those of the kept asks and the parities apart.
WordCounts check_word_counts(const OneNode &fixture)
{
	const WordCounts counted = count_words(fixture);
	const Node::Counts counts = fixture.node.counts();
	CHECK(counts.optimization_words == counted.total(),
		std::format("{} sent, {} counted", counted.total(), counts.optimization_words));
	CHECK(counts.kept_ask_words == counted.kept_ask_total(),
		std::format("{} about kept asks", counts.kept_ask_words));
	CHECK(counts.parity_words == counted.parities, std::format("{} parities", counts.parity_words));
	return counted;
}

// The given node, on its home shard, says that it computes the first step of the request.
NodeMessage message_at_first_step(const OneNode &fixture, int32_t node, const RequestId &request_a)
{
	return { .node = node,
		.shard = node % fixture.layout.S,
		.computed_request = request_a,
		.record = record_at_step(0) };
}

}  // namespace

// Asks for ranges of weights also ask only for what is held, but they are words of the core protocol.
TEST(node_counts_no_words_of_the_core_protocol_as_optimization_words)
{
	OneNode fixture({ .is_storage_empty = true });  // it pulls its shard's weights
	fixture.hear_last_node();
	for (int k = 0; k < 10; k++)
		fixture.advance(fixture.retry_interval());
	const WordCounts words = check_word_counts(fixture);
	CHECK(words.slot_asks > 0 && words.total() == 0,
		std::format("{} asks for slots, {} optimization words", words.slot_asks, words.total()));
}

// Node 3 leaves an ask with the node, refreshes it, and is given the value.
TEST(node_counts_the_optimization_words_about_asks_it_keeps)
{
	OneNode fixture({ .layout = make_block_layout(2, 2, 9, 1), .id = 2 });
	const RequestId request_a{ 9, 1 };
	const ValueName output = stage_output_name(request_a, 1, 0);
	fixture.begin_request(short_request(request_a));
	fixture.receive_value(stage_output_name(request_a, 0, 0), stage_output_bytes(11, 'a'));
	CHECK(fixture.compute.jobs.size() == 1 && check_word_counts(fixture).total() == 0);

	NodeMessage message = message_at_first_step(fixture, 3, request_a);
	message.wants_answer = true;
	message.asks = { Ask{ output } };
	fixture.hear(message);
	CHECK(check_word_counts(fixture).kept_answers == 1 && check_word_counts(fixture).total() == 1);
	message.asks.clear();
	Datagram refresh = fixture.make_datagram(message);
	refresh.kept_ask_refresh = KeptAskRefresh{ .count = 1, .digest = name_digest(output) };
	fixture.receive(refresh);
	CHECK(check_word_counts(fixture).refresh_answers == 1 && check_word_counts(fixture).total() == 2);
	fixture.finish_stage_output();
	for (int k = 0; k < 4; k++)
		fixture.tick();
	CHECK(check_word_counts(fixture).parities == 1 && check_word_counts(fixture).total() == 3);
}

// The node leaves its asks with node 2 for more than a refresh interval, searches for the values elsewhere, and loses
// pieces of one.
TEST(node_counts_the_optimization_words_about_asks_others_keep)
{
	OneNode fixture({ .layout = make_block_layout(2, 1, 9, 1), .id = 3 });
	const RequestId request_a{ 9, 1 };
	const ValueName stage_output = stage_output_name(request_a, 0, 0);
	fixture.begin_request(short_request(request_a));
	CHECK(fixture.network.asked(2, stage_output) && fixture.network.asked(2, stage_output_name(request_a, 0, 1)) &&
		check_word_counts(fixture).total() == 0);
	// (To what it sent, node 2 answers that it keeps each ask made by name. The others answer that they are there.)
	size_t answered_count = 0;
	for (const uint64_t until = (at(fixture.now) + 2 * fixture.node.env.timing.refresh_interval).ns();
		fixture.now < until; fixture.advance(fixture.retry_interval())) {
		NodeMessage message = message_at_first_step(fixture, 2, request_a);
		std::set<int32_t> others;
		for (; answered_count < fixture.network.sent.size(); answered_count++) {
			const Sent &datagram = fixture.network.sent[answered_count];
			if (datagram.to != 2)
				others.insert(datagram.to);
			else
				for (const Ask &ask : datagram.asks)
					message.answers.push_back(kept_answer(ask.name));
		}
		fixture.hear(message);
		for (int32_t node : others)
			fixture.hear_presence(node, node % fixture.layout.S);
	}
	const WordCounts words = check_word_counts(fixture);
	CHECK(words.refreshes > 0 && words.only_if_held_asks > 0 && words.lost_marks == 0,
		std::format("{} refreshes, {} only if held", words.refreshes, words.only_if_held_asks));
	const Bytes bytes = four_piece_output();
	fixture.receive_piece(2, make_piece(stage_output, bytes, 0));
	fixture.receive_piece(2, make_piece(stage_output, bytes, 3 * piece_bytes));
	fixture.receive_piece(2, make_parity(stage_output, bytes, 0, 4));
	fixture.advance(common::ms_to_ns(5));
	CHECK(check_word_counts(fixture).lost_marks > 0);
}

// Bytes changed on the way that still pass the link's checksum make a datagram that no node wrote. Whatever it has, the
// node drops it, or takes it as a word or a piece of the node it comes from, and goes on: it does not end, and it reads
// nothing past the bytes.
TEST(node_goes_on_whatever_bytes_a_datagram_has)
{
	MissingStageOutput fixture;
	const uint32_t group_id = fixture.node.env.group_id;
	const std::vector<std::vector<char>> written = {
		encode(fixture.make_datagram({ .node = 0,
			       .shard = 0,
			       .computed_request = fixture.request_a,
			       .record = record_past_step(0),
			       .request_reports = { { fixture.request_a, 1 } },
			       .asks = { Ask{ token_name(fixture.request_a, 0), 0, 0 } },
			       .wants_answer = true }),
			group_id),
		encode_piece(fixture.piece(1), 0, group_id),
		encode_piece(fixture.parity(0, 2), 0, group_id),
	};
	std::mt19937 random(1229);
	const uint64_t taken_before = fixture.node.counts().datagrams_in;
	for (int round = 0; round < 30000; round++) {
		std::vector<char> bytes = written[static_cast<size_t>(round) % written.size()];
		// The group's identifier comes first. Most rounds leave it as it is: with another one the datagram is
		// dropped before anything else of it is read.
		const size_t from = round % 16 ? 4 : 0;
		for (int changes = 1 + static_cast<int>(random() % 4); changes > 0; changes--)
			bytes[from + random() % (bytes.size() - from)] = static_cast<char>(random());
		if (round % 7 == 0)
			bytes.resize(random() % (bytes.size() + 1));
		else if (round % 11 == 0)
			bytes.insert(bytes.end(), random() % 32, static_cast<char>(random()));
		fixture.node.input(at(fixture.now += common::ms_to_ns(1)),
			DatagramInput{ .sender = 0, .bytes = std::move(bytes) });
	}
	fixture.advance(fixture.node.env.timing.failure_timeout.ns());
	// Enough of them are taken as a datagram for the node's handling of what they say to be tried too.
	const uint64_t taken = fixture.node.counts().datagrams_in - taken_before;
	CHECK(taken > 3000, std::format("{} of 30000 taken", taken));
}
