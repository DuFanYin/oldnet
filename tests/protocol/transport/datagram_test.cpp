// Tests of the two kinds of datagram (protocol/transport/datagram.h).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/pieces.h"
#include "tests/check.h"
#include "tests/protocol/times.h"

using namespace protocol;

namespace {

const RequestId r1{ 640, 7 };

StorageDiff make_diff(uint32_t missing_weights, const std::vector<int32_t> &shards, uint32_t missing_tables = 0)
{
	StorageDiff storage_diff{ missing_weights, missing_tables, {} };
	for (int32_t shard : shards)
		storage_diff.add_extra(shard);
	return storage_diff;
}

Datagram full_datagram()
{
	Datagram datagram;
	datagram.sender = 37;
	datagram.stamp = Stamp{ Incarnation{ 3, 0xdeadbeef }, at(123456789012ULL) };
	datagram.echo = Stamp{ Incarnation{ 2, 0x01234567 }, at(98765432101ULL) };
	datagram.read_past_echo_ms = 0x1234;
	datagram.node_record =
		NodeRecord{ 300, true, make_diff(5, { 301, 7 }, 2) };  // its storage differs from the layout
	NamedLaneRecord &lane = datagram.lane;
	lane.request = r1;
	LaneRecord &lane_record = lane.record;
	lane_record.kv_cache_step = 11;
	lane_record.log_progress = LogProgress{ 14, 9 };
	lane_record.computing_step = 12;
	lane_record.first_missing_token_step = 4;
	lane_record.has_request = true;
	datagram.request_reports = { RequestReport{ r1, 12 }, RequestReport{ { 699, 7 } },
		RequestReport{ { 650, 2 }, 0 } };
	datagram.lowest_free_request_number = 8;
	datagram.roster_digest = 0x0123456789abcdefull;
	datagram.roster_entries = { RosterEntry{ 640, Incarnation{ 3, 77 }, 9, 3, {}, {} },
		RosterEntry{ 2, Incarnation{ 0, 5 }, 0, -1, make_diff(5, { 12, 300 }, 1), { 299, 300 } } };
	datagram.wants_answer = true;
	datagram.asks = { Ask{ partial_sum_name(r1, 300, 41, 12), 896, 65536 },
		Ask{ slice_name(sum_name(r1, 18, 7, 12), 15), 0, 0 }, Ask{ token_name(r1, 8), 1792, 0 },
		Ask{ stage_output_name(r1, 2, 12), 0, 262144, true, Priority::background },
		Ask{ weights_name(3, 7), 0, (1u << 28) - 1, false, Priority::extra_copy, true },
		Ask{ stage_output_name(r1, 3, 12), 0, 0, true, Priority::unpaired_step } };
	return datagram;
}

const Layout layout = make_block_layout(20, 16, 640, 5);
const uint32_t group_id = make_group_id(layout, GroupConfig{}, Timing{});

// ---- the bytes themselves: what is on the wire stays as it is while the code around it changes

// Every byte as two hex digits, so that a failure shows where the two differ.
std::string hex_of(std::span<const char> bytes)
{
	std::string text;
	for (const char byte : bytes)
		text += std::format("{:02x}", static_cast<uint8_t>(byte));
	return text;
}

constexpr uint32_t pinned_group_id = 0xa1b2c3d4;

// A datagram with every part there is.
Datagram datagram_with_every_part()
{
	Datagram datagram = full_datagram();
	datagram.starts_gossip = true;
	datagram.first_age_node = 0x1234;
	datagram.liveness_ages = { 1, 0, age_unknown };
	datagram.answers = { Answer{ partial_sum_name(r1, 300, 41, 12) },
		Answer{ slice_name(sum_name(r1, 18, 7, 12), 15), Answer::Kind::sending, 123456 },
		Answer{ partial_sum_name(r1, 300, 41, 13), Answer::Kind::ask_kept },
		Answer{ stage_output_name(r1, 2, 13), Answer::Kind::preparing } };
	datagram.kept_ask_refresh = KeptAskRefresh{ 517, 0xfeedbeef };
	datagram.kept_ask_refresh_answer = KeptAskRefresh::Answer{ true, 0x01020304 };
	return datagram;
}

// A layout, a configuration and times in which no field has its default, so that no change of a default moves the
// group's identity here.
uint32_t pinned_id_of(Layout pinned_layout, std::vector<int> table_stages)
{
	pinned_layout.table_stages = std::move(table_stages);
	GroupConfig config{ .n_ctx = 1000,
		.range_bytes = 65536,
		.max_requesters = 5,
		.link = { .one_way_delay = ns(11'000'000),
			.up_mbit = 12.5,
			.loss = 0.25,
			.down_mbit = 70,
			.max_jitter = ns(3'000'000) },
		.allreduce_slices = false,
		.compute_threads = 3,
		.model = ModelShape(pinned_layout.G),
		.snapshot_every = 16 };
	config.model.stages[0].allreduces = { { 4, 8 }, { 0, 16 } };
	config.model.stages[0].handoff = { 1, 32 };
	config.model.stages[0].output_bytes_per_token = 300;
	config.model.stages[1].row_history_tokens = 2;
	config.model.stages[1].weights_bytes = 5'000'000'000;
	config.model.stages[1].tables_bytes = 7'000'000;
	config.model.stages[1].snapshot_bytes = 9000;
	config.model.stages[1].snapshot_position_bytes = 70;
	const Timing timing{ .refresh_interval = ns(900'000'000),
		.failure_timeout = ns(5'000'000'000),
		.gossip_interval = ns(200'000'000) };
	return make_group_id(pinned_layout, config, timing);
}

}  // namespace

TEST(datagram_decodes_to_what_was_encoded)
{
	Datagram datagram = full_datagram(), decoded;
	CHECK(decode(encode(datagram, group_id), group_id) == datagram);
	// a storage that lacks the tables of one of its two stages
	Layout two_stages = make_block_layout(2, 1, 5, 2);
	two_stages.table_stages = { 0, 1 };
	Datagram missing_tables = datagram;
	missing_tables.node_record.storage_diff = two_stages.make_storage_diff(4, { 0, 1 }, { 0 });
	decoded = decode(encode(missing_tables, group_id), group_id).value();
	CHECK(decoded == missing_tables);
	CHECK(two_stages.holds_tables(4, decoded.node_record.storage_diff, 0));
	CHECK(!two_stages.holds_tables(4, decoded.node_record.storage_diff, 1));
	CHECK(datagram_bytes(missing_tables) == encode(missing_tables, group_id).size(),
		std::format("{} and {}", datagram_bytes(missing_tables), encode(missing_tables, group_id).size()));
	datagram.wants_answer = false;  // its bit is in one byte with that of the roster entries
	CHECK(decode(encode(datagram, group_id), group_id) == datagram);
	// the six answers: not held; held with bytes ahead; held and next to leave; not held but the ask kept; held
	// but being read; held with no place for the ask
	Datagram with_answers = datagram;
	with_answers.answers = { Answer{ partial_sum_name(r1, 300, 41, 12) },
		Answer{ slice_name(sum_name(r1, 18, 7, 12), 15), Answer::Kind::sending, 123456 },
		Answer{ stage_output_name(r1, 2, 12), Answer::Kind::sending },
		Answer{ partial_sum_name(r1, 300, 41, 13), Answer::Kind::ask_kept },
		Answer{ stage_output_name(r1, 2, 13), Answer::Kind::preparing },
		Answer{ .name = stage_output_name(r1, 2, 14), .kind = Answer::Kind::no_place } };
	decoded = decode(encode(with_answers, group_id), group_id).value();
	CHECK(decoded == with_answers);
	CHECK(decoded.answers[1].bytes_ahead == 123456);
	CHECK(!decoded.answers[0].is_held());
	CHECK(decoded.answers[2].is_held());
	CHECK(!decoded.answers[2].is_preparing());
	CHECK(decoded.answers[3].is_ask_kept());
	CHECK(decoded.answers[4].is_preparing());
	CHECK(decoded.answers[5].has_no_place() && decoded.answers[5].is_held());
	CHECK(datagram_bytes(with_answers) == datagram_bytes(datagram) + 1 + 6 * answer_bytes &&
		datagram_bytes(with_answers) == encode(with_answers, group_id).size());
	// a refresh of the kept asks, and the answer to one
	Datagram with_refresh = with_answers;
	with_refresh.kept_ask_refresh = KeptAskRefresh{ 517, 0xfeedbeef };
	with_refresh.kept_ask_refresh_answer = KeptAskRefresh::Answer{ true, 0x01020304 };
	CHECK(decode(encode(with_refresh, group_id), group_id) == with_refresh);
	CHECK(datagram_bytes(with_refresh) == datagram_bytes(with_answers) + refresh_bytes + refresh_answer_bytes);
	CHECK(datagram_bytes(with_refresh) == encode(with_refresh, group_id).size());
	with_refresh.kept_ask_refresh.reset();
	with_refresh.kept_ask_refresh_answer->matches = false;
	decoded = decode(encode(with_refresh, group_id), group_id).value();
	CHECK(decoded == with_refresh);
	CHECK(!decoded.kept_ask_refresh);
	CHECK(!decoded.kept_ask_refresh_answer->matches);
	std::vector<char> malformed = encode(with_refresh, group_id);
	malformed[malformed.size() - refresh_answer_bytes] = 2;
	CHECK(!decode(malformed, group_id));
	CHECK(name_digest(partial_sum_name(r1, 300, 41, 12)) != name_digest(partial_sum_name(r1, 300, 41, 13)) &&
		name_digest(stage_output_name(r1, 2, 12)) == name_digest(stage_output_name(r1, 2, 12)));
	// Without asks and roster entries, and with the largest storage difference there can be, the header leaves a
	// piece's worth of bytes for what follows it.
	datagram.asks.clear();
	datagram.roster_entries.clear();
	datagram.node_record.storage_diff = make_diff(31, { 0, max_shards - 1 }, 3);
	CHECK(encoded_diff_bytes(datagram.node_record.storage_diff) ==
		storage_diff_bytes + missing_tables_bytes + max_shards / 8);
	CHECK(datagram_bytes(datagram) <= max_header_bytes &&
		datagram_bytes(datagram) == encode(datagram, group_id).size());
	CHECK(decode(encode(datagram, group_id), group_id) == datagram);
	// The most liveness ages fit beside the largest header. More are rejected.
	datagram.starts_gossip = true;
	datagram.first_age_node = 896;
	datagram.liveness_ages.assign(max_age_nodes, 3);
	datagram.liveness_ages.back() = age_unknown;
	CHECK(encode(datagram, group_id).size() <= max_datagram_bytes);
	CHECK(datagram_bytes(datagram) == encode(datagram, group_id).size());
	CHECK(decode(encode(datagram, group_id), group_id) == datagram);
	datagram.liveness_ages.push_back(0);
	CHECK(!decode(encode(datagram, group_id), group_id));
	datagram.liveness_ages.pop_back();
	// more request reports than allowed are rejected too
	datagram.request_reports.push_back(RequestReport{ { 651, 1 }, 0 });
	CHECK(!decode(encode(datagram, group_id), group_id));
	Datagram with_entries = full_datagram();
	CHECK(datagram_bytes(with_entries) == encode(with_entries, group_id).size());
	// lowest_free_request_number is sent without any report too
	with_entries.request_reports.clear();
	CHECK(datagram_bytes(with_entries) == encode(with_entries, group_id).size() &&
		decode(encode(with_entries, group_id), group_id) == with_entries);
	with_entries.lowest_free_request_number = 0;
	CHECK(datagram_bytes(with_entries) == encode(with_entries, group_id).size() &&
		decode(encode(with_entries, group_id), group_id) == with_entries);
}

TEST(datagram_malformed_or_cut_short_is_rejected)
{
	const Datagram datagram = full_datagram();
	std::vector<char> bytes = encode(datagram, group_id);
	for (size_t length : { static_cast<size_t>(0), static_cast<size_t>(1), bytes.size() / 2, bytes.size() - 1 }) {
		std::vector<char> cut(bytes.begin(), bytes.begin() + static_cast<long>(length));
		CHECK(!decode(cut, group_id));
	}
	std::vector<char> too_long = bytes;
	too_long.push_back(0);
	CHECK(!decode(too_long, group_id));
	std::vector<char> other_group = bytes;
	other_group[0] = static_cast<char>(bytes[0] + 1);
	CHECK(!decode(other_group, group_id));
	// an entry with more former shards than allowed
	Datagram with_entry = datagram;
	with_entry.roster_entries = { RosterEntry{ 3, Incarnation{ 1, 5 }, 4, 0, {}, {} } };
	for (int32_t shard = 1; shard <= static_cast<int32_t>(max_former_shards); shard++)
		with_entry.roster_entries[0].former_shards.push_back(shard);
	CHECK(decode(encode(with_entry, group_id), group_id) == with_entry);
	with_entry.roster_entries[0].former_shards.push_back(static_cast<int32_t>(max_former_shards) + 1);
	CHECK(!decode(encode(with_entry, group_id), group_id));
	// Entries that no node writes: a shard past the last one; unknown flags; a missing_weights or missing_tables of
	// zero; extra or former shards that are not strictly ascending or go past the last one. The entry is found in
	// the bytes by its incarnation, which nothing else in the datagram has.
	with_entry.roster_entries = { RosterEntry{
		3, Incarnation{ 0xa5a5a5a5, 0x5a5a5a5a }, 4, 2, make_diff(1, { 20, 30 }, 1), { 7, 9 } } };
	const std::vector<char> good = encode(with_entry, group_id);
	CHECK(decode(good, group_id) == with_entry);
	const uint32_t incarnation[2] = { 0xa5a5a5a5, 0x5a5a5a5a };
	const char *mark = reinterpret_cast<const char *>(incarnation);
	// the node's id comes before the incarnation
	const size_t entry_at =
		static_cast<size_t>(std::search(good.begin(), good.end(), mark, mark + 8) - good.begin()) - 4;
	CHECK(entry_at + 38 <= good.size());
	// node 4 bytes, incarnation 8, version 4, shard 2, flags 1, missing_weights 4, missing_tables 4, extra shards 2
	// + 4, former shards 1 + 4
	const auto is_rejected_with = [&](size_t offset, auto value) {
		std::vector<char> changed = good;
		std::memcpy(changed.data() + entry_at + offset, &value, sizeof(value));
		return !decode(changed, group_id);
	};
	CHECK(is_rejected_with(16, static_cast<int16_t>(-2)) &&
		is_rejected_with(16, static_cast<int16_t>(max_shards)) &&
		!is_rejected_with(16, static_cast<int16_t>(max_shards - 1)));
	CHECK(is_rejected_with(18, static_cast<uint8_t>(7)));
	CHECK(is_rejected_with(19, static_cast<uint32_t>(0)) && is_rejected_with(23, static_cast<uint32_t>(0)));
	CHECK(is_rejected_with(29, static_cast<uint16_t>(30)) && is_rejected_with(31, static_cast<uint16_t>(20)) &&
		is_rejected_with(31, static_cast<uint16_t>(max_shards)));
	CHECK(is_rejected_with(34, static_cast<uint16_t>(9)));
	CHECK(is_rejected_with(36, static_cast<uint16_t>(7)));
	CHECK(is_rejected_with(36, static_cast<uint16_t>(max_shards)));
	CHECK(!is_rejected_with(36, static_cast<uint16_t>(8)));
}

TEST(datagram_piece_count_and_length_of_a_value_of_any_size)
{
	CHECK(count_pieces(0) == 1);
	CHECK(count_pieces(1) == 1);
	CHECK(count_pieces(piece_bytes) == 1);
	CHECK(count_pieces(piece_bytes + 1) == 2);
	CHECK(count_pieces(UINT32_MAX) ==
			static_cast<uint32_t>((UINT32_MAX + static_cast<uint64_t>(piece_bytes) - 1) / piece_bytes) &&
		count_pieces(UINT32_MAX) > 4000000);
	CHECK(piece_length(0, 0) == 0);
	CHECK(piece_length(piece_bytes + 1, 0) == piece_bytes);
	CHECK(piece_length(piece_bytes + 1, piece_bytes) == 1);
	CHECK(piece_length(piece_bytes, 2 * piece_bytes) == 0);
}

TEST(datagram_requests_are_ordered_by_number_then_requester)
{
	const RequestOrder before;
	const RequestId request_a{ 700, 3 }, request_b{ 650, 4 }, request_c{ 701, 3 };
	CHECK(before(request_a, request_b));
	CHECK(!before(request_b, request_a));
	CHECK(before(request_a, request_c));
	CHECK(!before(request_c, request_a));
	CHECK(before(request_c, request_b));
	CHECK(!before(request_a, request_a));
}

TEST(datagram_group_id_changes_with_what_all_nodes_agree_on)
{
	const GroupConfig group_config;
	const Timing timing;
	const Datagram datagram = full_datagram();
	CHECK(group_id == make_group_id(make_block_layout(20, 16, 640, 5), group_config, timing));
	std::set<uint32_t> seen_ids{ group_id };
	auto check_differs = [&](const Layout &layout, const GroupConfig &other_config, const Timing &other_timing) {
		const uint32_t other_id = make_group_id(layout, other_config, other_timing);
		CHECK(seen_ids.insert(other_id).second);
		CHECK(!decode(encode(datagram, group_id), other_id));
		CHECK(decode(encode(datagram, other_id), other_id) == datagram);
	};
	check_differs(make_block_layout(20, 16, 642, 5), group_config, timing);  // one more node
	check_differs(make_block_layout(20, 16, 640, 4), group_config, timing);  // what the storages hold
	check_differs(make_block_layout(16, 20, 640, 5), group_config, timing);
	Layout tables = layout;
	tables.table_stages = { 0, 7 };
	check_differs(tables, group_config, timing);
	for (int setting = 0; setting < 8; setting++) {
		GroupConfig other_config = group_config;
		int *counts[] = { &other_config.n_ctx, &other_config.max_requesters, &other_config.compute_threads };
		if (setting < 3)
			*counts[setting] += 1;
		else if (setting == 3)
			other_config.range_bytes *= 2;
		else if (setting == 4)
			other_config.link.one_way_delay += ns(1);
		else if (setting == 5)
			other_config.link.up_mbit = 20.5;
		else if (setting == 6)
			other_config.link.max_jitter += ns(1);
		else
			other_config.allreduce_slices = false;
		check_differs(layout, other_config, timing);
	}
	// The model's shape: no all-reduce at all; then one, its own bytes, its added bytes, a handoff, the row
	// history, a shard's weights, the stage output.
	for (int item = 0; item < 8; item++) {
		GroupConfig other_config = group_config;
		other_config.model = ModelShape(layout.G);
		ModelShape::StageShape &stage_shape = other_config.model.stages[3];
		if (item >= 1 && item <= 3)
			stage_shape.allreduces.push_back(AllreduceBytes{ item == 2 ? 8u : 0u, item == 3 ? 8u : 0u });
		else if (item == 4)
			stage_shape.handoff.added = 8;
		else if (item == 5)
			stage_shape.row_history_tokens = 2;
		else if (item == 6)
			stage_shape.weights_bytes = 1;
		else if (item == 7)
			stage_shape.output_bytes_per_token = 8;
		check_differs(layout, other_config, timing);
	}
	// Snapshots: how often one is taken, and their bytes at a stage. Where none is taken their bytes say nothing.
	GroupConfig no_snapshots = group_config;
	no_snapshots.model = ModelShape(layout.G);
	GroupConfig snapshots = no_snapshots;
	snapshots.model.stages[3].snapshot_bytes = 8;
	CHECK(make_group_id(layout, snapshots, timing) == make_group_id(layout, no_snapshots, timing));
	snapshots.snapshot_every = 128;
	check_differs(layout, snapshots, timing);
	snapshots.snapshot_every = 64;
	check_differs(layout, snapshots, timing);
	snapshots.model.stages[3].snapshot_position_bytes = 4;
	check_differs(layout, snapshots, timing);
	Timing other_timing = timing;
	other_timing.refresh_interval += ns(1);
	check_differs(layout, group_config, other_timing);
	other_timing = timing;
	other_timing.failure_timeout += ns(1);
	check_differs(layout, group_config, other_timing);
	// how often a node is ticked is its own
	other_timing = timing;
	other_timing.tick_interval += ns(1);
	CHECK(make_group_id(layout, group_config, other_timing) == group_id);
}

TEST(datagram_of_a_piece_is_told_from_a_general_one)
{
	const ValueName sum = sum_name(r1, 18, 7, 12);
	const std::vector<char> value(5000, 'x');
	for (const Piece &piece : { make_piece(sum, value, 0), make_piece(sum, value, 4480),
		     make_parity(sum, value, 0, 4), make_piece(weights_name(3, 9), std::vector<char>{}, 0) }) {
		const std::vector<char> bytes = encode_piece(piece, 640, group_id);
		CHECK(bytes.size() == piece_header_bytes + piece.bytes.size() && bytes.size() <= max_datagram_bytes);
		const std::optional<ReceivedPiece> received = decode_piece(bytes, group_id);
		CHECK(received && received->piece == piece);
		CHECK(received->sender == 640);
		CHECK(find_piece_kind(bytes, group_id) == piece.name.kind);
		CHECK(!decode(bytes, group_id) && !decode_piece(bytes, group_id + 1));
	}
	CHECK(encode_piece(make_parity(sum, value, 0, 4), 37, group_id).size() ==
		encode_piece(make_piece(sum, value, 0), 37, group_id).size());
	CHECK(make_piece(sum, value, 0).bytes.size() == piece_bytes &&
		make_piece(sum, value, 4480).bytes.size() == 520 && make_piece(sum, value, 4480).total_bytes == 5000);
	Datagram general = full_datagram();
	CHECK(!decode_piece(encode(general, group_id), group_id) &&
		!find_piece_kind(encode(general, group_id), group_id) && !find_piece_kind({}, group_id));
	std::vector<char> bytes = encode_piece(make_piece(sum, value, 4480), 37, group_id);
	for (size_t length : { static_cast<size_t>(0), static_cast<size_t>(3), piece_header_bytes - 1 }) {
		std::vector<char> cut(bytes.begin(), bytes.begin() + static_cast<long>(length));
		CHECK(!decode_piece(cut, group_id));
	}
	bytes.push_back(0);  // the value's last piece, and one byte more
	CHECK(!decode_piece(bytes, group_id));
}

TEST(datagram_that_names_what_is_outside_the_layout_is_found)
{
	const Layout layout = make_block_layout(2, 2, 8, 1);
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	const Env env(0, layout, group_config, Timing{}, 0, Duration{});
	const auto is_valid = [&](const Datagram &datagram) {
		return has_valid_names_and_shards(layout, env.graph, datagram);
	};
	const ValueName known = stage_output_name(r1, 0, 3), unknown = stage_output_name(r1, layout.G, 3);
	CHECK(env.graph.is_valid_name(known) && !env.graph.is_valid_name(unknown));
	Datagram datagram;
	datagram.node_record.shard = layout.S - 1;
	datagram.node_record.storage_diff = make_diff(0, { layout.S - 1 });
	datagram.asks = { Ask{ known, 0, 0 } };
	datagram.answers = { Answer{ known, Answer::Kind::sending } };
	datagram.roster_entries = { RosterEntry{
		1, Incarnation{ 1, 5 }, 0, 0, make_diff(0, { 0 }), { 0, layout.S - 1 } } };
	CHECK(is_valid(datagram) && is_valid(Datagram{}));
	datagram.lane.receiver_stage_log = OtherStageLog{ .stage = layout.G, .through = 3 };
	CHECK(!is_valid(datagram));
	datagram.lane.receiver_stage_log->stage = layout.G - 1;
	CHECK(is_valid(datagram));
	const auto is_within_after = [&](auto &&change) {
		Datagram changed_datagram = datagram;
		change(changed_datagram);
		return is_valid(changed_datagram);
	};
	CHECK(!is_within_after([&](Datagram &changed) { changed.asks.push_back(Ask{ unknown, 0, 0 }); }));
	CHECK(!is_within_after([&](Datagram &changed) { changed.answers.push_back(Answer{ unknown }); }));
	CHECK(!is_within_after([&](Datagram &changed) { changed.node_record.shard = layout.S; }) &&
		is_within_after([&](Datagram &changed) { changed.node_record.shard = -1; }));
	CHECK(!is_within_after(
		[&](Datagram &changed) { changed.node_record.storage_diff = make_diff(0, { layout.S }); }));
	CHECK(!is_within_after([&](Datagram &changed) { changed.roster_entries[0].shard = layout.S; }));
	CHECK(!is_within_after(
		[&](Datagram &changed) { changed.roster_entries[0].storage_diff = make_diff(0, { layout.S + 9 }); }));
	CHECK(!is_within_after([&](Datagram &changed) { changed.roster_entries[0].former_shards = { 0, layout.S }; }));
}

// The parts in the order in which they are sent, a line a part or an entry of one.
TEST(datagram_with_every_part_is_these_bytes)
{
	// clang-format off
	const std::string bytes =
		"d4c3b2a1" "25000000"               // the group, the sender
		"03000000efbeadde141a99be1c000000"  // the stamp: number, nonce, time
		"020000006745230125e5e0fe16000000" "3412"  // the echo, and what was read past it
		"2c010000" "0a" "05000000" "a6" "02000000"  // the node record: shard, flags, missing weights, count, tables
		"8000000000000000000000000000000000000000000000000000000000000000000000000020"  // the extra shards' bits
		"8002000007000000" "01" "0b0000000c000000040000000e00000009000000"  // the lane: request, whether it has it
		"efcdab8967452301" "ff"                                             // the roster's digest, the parts
		"02"                                                                // two roster entries
		"80020000030000004d00000009000000" "0300" "00" "0000" "00"
		"02000000000000000500000000000000" "ffff" "03" "05000000" "01000000" "0200" "0c002c01" "02" "2b012c01"
		"03" "08000000"  // three reports, the lowest free number
		"8002000007000000" "0c000000"
		"bb02000007000000" "ffffffff"
		"8a02000002000000" "00000000"
		"3412" "0300" "0100ff"  // the ages: the first node, their count
		"06"                    // six asks: name, offset, length with the three fields in its top bits
		"800200000700000004292c0100000c000000ffff" "80030000" "00000100"
		"80020000070000000507120000000c0000000f00" "00000000" "00000000"
		"800200000700000002000000000008000000ffff" "00070000" "00000000"
		"80020000070000000300020000000c000000ffff" "00000000" "000004c0"
		"ffffffff0000000006000300000007000000ffff" "00000000" "ffffff7f"
		"80020000070000000300030000000c000000ffff" "00000000" "000000a0"
		"04"  // four answers: name, bytes ahead or what stands for them
		"800200000700000004292c0100000c000000ffff" "ffffffff"
		"80020000070000000507120000000c0000000f00" "40e20100"
		"800200000700000004292c0100000d000000ffff" "feffffff"
		"80020000070000000300020000000d000000ffff" "fdffffff"
		"0502" "efbeedfe"  // the refresh: count, digest
		"01" "04030201";   // the answer to one
	// clang-format on
	CHECK_EQ(hex_of(encode(datagram_with_every_part(), pinned_group_id)), bytes);
}

TEST(datagram_of_a_piece_is_these_bytes)
{
	// clang-format off
	const Piece last{ slice_name(sum_name(r1, 18, 7, 12), 15), 2400, 2405, { 'a', '\x80', '\xff', 0, 'z' } };
	CHECK_EQ(hex_of(encode_piece(last, 37, pinned_group_id)),
		"b6b6deca" "25000000"  // the piece's identity, the sender
		"80020000070000000507120000000c0000000f00" "60090000" "65090000" "00"  // name, offset, total, no parity
		"6180ff007a");
	const Piece parity{ weights_name(3, 7), 1200, 524288, { '\x01', '\x02' }, 254 };
	CHECK_EQ(hex_of(encode_piece(parity, 299, pinned_group_id)),
		"b6b6deca" "2b010000" "ffffffff0000000006000300000007000000ffff" "b0040000" "00000800" "fe" "0102");
	// clang-format on
}

// A name of each kind, and a slice. A step below 0 and a range above 65,535 fill the field's upper bytes.
TEST(datagram_digests_of_names_and_roster_entries_are_these_numbers)
{
	const ValueName sum = sum_name(r1, 18, 7, 12);
	CHECK_EQ(name_digest(request_name(r1)), 0xd7396102u);
	CHECK_EQ(name_digest(token_name(r1, 8)), 0xd799726eu);
	CHECK_EQ(name_digest(stage_output_name(r1, 2, 12)), 0xe9f37161u);
	CHECK_EQ(name_digest(partial_sum_name(r1, 300, 41, 12)), 0x7aec21cdu);
	CHECK_EQ(name_digest(sum), 0x5a268e1cu);
	CHECK_EQ(name_digest(slice_name(sum, 15)), 0x5abfbc61u);
	CHECK_EQ(name_digest(weights_name(3, 7)), 0xdf323f14u);
	CHECK_EQ(name_digest(table_rows_name(r1, 0, -1)), 0x359713a1u);
	CHECK_EQ(name_digest(tables_name(19, 70000)), 0x8e6658fcu);
	CHECK_EQ(name_digest(snapshot_name(r1, 300, 12, 3)), 0xcafb67ecu);
	const std::vector<RosterEntry> entries = full_datagram().roster_entries;
	CHECK_EQ(roster_entry_digest(entries.at(0)), 0xff91657724ce9f1full);
	CHECK_EQ(roster_entry_digest(entries.at(1)), 0x37fa3ce909cc4e1eull);
}

// They change with the version of the wire format and with the size of a piece, as they should, and with nothing else.
TEST(datagram_group_ids_are_these_numbers)
{
	CHECK_EQ(pinned_id_of(make_block_layout(2, 1, 5, 2), { 0, 1 }), 0x8b8438c3u);
	CHECK_EQ(pinned_id_of(make_block_layout(3, 4, 29, 2), { 0 }), 0x5833bc49u);
	CHECK_EQ(pinned_id_of(make_block_layout(3, 4, 29, 2), {}), 0x4c022c60u);
}

// Each size that the header gives for a part is what encode() writes for that part.
TEST(datagram_byte_constants_are_the_lengths_written)
{
	const Datagram whole = datagram_with_every_part();
	const auto written = [](const Datagram &datagram) { return encode(datagram, pinned_group_id).size(); };
	// how many bytes fewer the datagram takes after the change
	const auto saved_by = [&](auto &&change) {
		Datagram changed = whole;
		change(changed);
		return written(whole) - written(changed);
	};
	CHECK_EQ(written(Datagram{}), min_header_bytes + lane_record_bytes);
	CHECK_EQ(written(whole), datagram_bytes(whole));
	Datagram with_other_log = whole;
	with_other_log.lane.receiver_stage_log = OtherStageLog{ .stage = 3, .through = 11 };
	CHECK_EQ(written(with_other_log), written(whole) + other_stage_log_bytes);
	CHECK(decode(encode(with_other_log, pinned_group_id), pinned_group_id) == with_other_log);
	CHECK_EQ(saved_by([](Datagram &changed) { changed.asks.pop_back(); }), ask_bytes);
	CHECK_EQ(saved_by([](Datagram &changed) { changed.answers.pop_back(); }), answer_bytes);
	CHECK_EQ(saved_by([](Datagram &changed) { changed.answers.clear(); }), 1 + 4 * answer_bytes);
	CHECK_EQ(saved_by([](Datagram &changed) { changed.kept_ask_refresh.reset(); }), refresh_bytes);
	CHECK_EQ(saved_by([](Datagram &changed) { changed.kept_ask_refresh_answer.reset(); }), refresh_answer_bytes);
	CHECK_EQ(saved_by([](Datagram &changed) { changed.request_reports.pop_back(); }), request_report_bytes);
	CHECK_EQ(saved_by([](Datagram &changed) {
		changed.request_reports.clear();
		changed.lowest_free_request_number = 0;
	}),
		report_header_bytes + 3 * request_report_bytes);
	CHECK_EQ(saved_by([](Datagram &changed) { changed.liveness_ages.clear(); }), age_header_bytes + 3);
	CHECK_EQ(saved_by([&](Datagram &changed) { changed.roster_entries.pop_back(); }),
		roster_entry_bytes(whole.roster_entries.back()));
	const StorageDiff &storage_diff = whole.node_record.storage_diff;
	CHECK_EQ(saved_by([](Datagram &changed) { changed.node_record.storage_diff = {}; }),
		storage_diff_bytes + missing_tables_bytes + storage_diff.extra_weights.size());
	CHECK_EQ(encoded_diff_bytes(storage_diff),
		storage_diff_bytes + missing_tables_bytes + storage_diff.extra_weights.size());
	CHECK_EQ(saved_by([](Datagram &changed) { changed.node_record.storage_diff.missing_tables = 0; }),
		missing_tables_bytes);
}
