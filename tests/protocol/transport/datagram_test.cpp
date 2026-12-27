// Tests of the two kinds of datagram (protocol/transport/datagram.h): what is encoded decodes to the same; bytes that
// are cut short, too long or malformed are rejected; a whole piece fits in the smallest MTU; the pieces of a value; the
// group's identity; what is within the layout. Also the order of requests (protocol/base/names.h).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/pieces.h"
#include "tests/check.h"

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
	datagram.stamp = Stamp{ Incarnation{ 3, 0xdeadbeef }, 123456789012ULL };
	datagram.echo = Stamp{ Incarnation{ 2, 0x01234567 }, 98765432101ULL };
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
		Ask{ weights_name(3, 7), 0, (1u << 28) - 1, false, Priority::extra_copy, true } };
	return datagram;
}

const Layout layout = make_block_layout(20, 16, 640, 5);
const uint32_t group_id = make_group_id(layout, GroupConfig{}, Timing{});

}  // namespace

TEST(datagram_decodes_to_what_was_encoded)
{
	Datagram datagram = full_datagram(), decoded;
	CHECK(decode(encode(datagram, group_id), group_id) == datagram);
	// a storage that lacks the tables of one of its two stages
	Layout two_stages = make_block_layout(2, 1, 5, 2);
	two_stages.table_stages = { 0, 1 };
	Datagram lacking_tables = datagram;
	lacking_tables.node_record.storage_diff = two_stages.make_storage_diff(4, { 0, 1 }, { 0 });
	decoded = decode(encode(lacking_tables, group_id), group_id).value();
	CHECK(decoded == lacking_tables);
	CHECK(two_stages.holds_tables(4, decoded.node_record.storage_diff, 0));
	CHECK(!two_stages.holds_tables(4, decoded.node_record.storage_diff, 1));
	CHECK(datagram_bytes(lacking_tables) == encode(lacking_tables, group_id).size(),
		std::format("{} and {}", datagram_bytes(lacking_tables), encode(lacking_tables, group_id).size()));
	datagram.wants_answer = false;  // its bit is in one byte with that of the roster entries
	CHECK(decode(encode(datagram, group_id), group_id) == datagram);
	// the five answers: not held; held with bytes ahead; held and next to leave; not held but the ask kept; held
	// but being read
	Datagram with_answers = datagram;
	with_answers.answers = { Answer{ partial_sum_name(r1, 300, 41, 12) },
		Answer{ slice_name(sum_name(r1, 18, 7, 12), 15), true, 123456 },
		Answer{ stage_output_name(r1, 2, 12), true, 0 },
		Answer{ partial_sum_name(r1, 300, 41, 13), false, 0, false, true },
		Answer{ stage_output_name(r1, 2, 13), true, 0, true } };
	decoded = decode(encode(with_answers, group_id), group_id).value();
	CHECK(decoded == with_answers);
	CHECK(decoded.answers[1].bytes_ahead == 123456);
	CHECK(!decoded.answers[0].is_held);
	CHECK(decoded.answers[2].is_held);
	CHECK(!decoded.answers[2].is_reading);
	CHECK(decoded.answers[3].is_ask_kept);
	CHECK(decoded.answers[4].is_reading);
	CHECK(datagram_bytes(with_answers) == datagram_bytes(datagram) + 1 + 5 * answer_bytes &&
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
	for (size_t length : { (size_t)0, (size_t)1, bytes.size() / 2, bytes.size() - 1 }) {
		std::vector<char> cut(bytes.begin(), bytes.begin() + (long)length);
		CHECK(!decode(cut, group_id));
	}
	std::vector<char> too_long = bytes;
	too_long.push_back(0);
	CHECK(!decode(too_long, group_id));
	std::vector<char> other_group = bytes;
	other_group[0] = (char)(bytes[0] + 1);  // of another group
	CHECK(!decode(other_group, group_id));
	// an entry with more former shards than allowed
	Datagram with_entry = datagram;
	with_entry.roster_entries = { RosterEntry{ 3, Incarnation{ 1, 5 }, 4, 0, {}, {} } };
	for (int32_t shard = 1; shard <= (int32_t)max_former_shards; shard++)
		with_entry.roster_entries[0].former_shards.push_back(shard);
	CHECK(decode(encode(with_entry, group_id), group_id) == with_entry);
	with_entry.roster_entries[0].former_shards.push_back((int32_t)max_former_shards + 1);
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
	const size_t entry_at = (size_t)(std::search(good.begin(), good.end(), mark, mark + 8) - good.begin()) - 4;
	CHECK(entry_at + 38 <= good.size());
	// node 4 bytes, incarnation 8, version 4, shard 2, flags 1, missing_weights 4, missing_tables 4, extra shards 2
	// + 4, former shards 1 + 4
	const auto is_rejected_with = [&](size_t offset, auto value) {
		std::vector<char> bytes = good;
		std::memcpy(bytes.data() + entry_at + offset, &value, sizeof(value));
		return !decode(bytes, group_id);
	};
	CHECK(is_rejected_with(16, (int16_t)-2) && is_rejected_with(16, (int16_t)max_shards) &&
		!is_rejected_with(16, (int16_t)(max_shards - 1)));
	CHECK(is_rejected_with(18, (uint8_t)7));
	CHECK(is_rejected_with(19, (uint32_t)0) && is_rejected_with(23, (uint32_t)0));
	CHECK(is_rejected_with(29, (uint16_t)30) && is_rejected_with(31, (uint16_t)20) &&
		is_rejected_with(31, (uint16_t)max_shards));
	CHECK(is_rejected_with(34, (uint16_t)9));
	CHECK(is_rejected_with(36, (uint16_t)7));
	CHECK(is_rejected_with(36, (uint16_t)max_shards));
	CHECK(!is_rejected_with(36, (uint16_t)8));
}

// How many pieces a value has and how long each is, for a value of any size
TEST(datagram_piece_count_and_length_of_a_value_of_any_size)
{
	CHECK(count_pieces(0) == 1);
	CHECK(count_pieces(1) == 1);
	CHECK(count_pieces(piece_bytes) == 1);
	CHECK(count_pieces(piece_bytes + 1) == 2);
	CHECK(count_pieces(UINT32_MAX) == (uint32_t)((UINT32_MAX + (uint64_t)piece_bytes - 1) / piece_bytes) &&
		count_pieces(UINT32_MAX) > 4000000);
	CHECK(piece_length(0, 0) == 0);
	CHECK(piece_length(piece_bytes + 1, 0) == piece_bytes);
	CHECK(piece_length(piece_bytes + 1, piece_bytes) == 1);
	CHECK(piece_length(piece_bytes, 2 * piece_bytes) == 0);
}

// Requests are ordered by number, then by requester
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

// The group's identity changes with anything its nodes must agree on, and not with what is a node's own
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
	for (int setting = 0; setting < 7; setting++) {
		GroupConfig other_config = group_config;
		int *counts[] = { &other_config.n_ctx, &other_config.max_requesters };
		if (setting < 2)
			*counts[setting] += 1;
		else if (setting == 2)
			other_config.range_bytes *= 2;
		else if (setting == 3)
			other_config.link.one_way_delay_ns += 1;
		else if (setting == 4)
			other_config.link.up_mbit = 20.5;
		else if (setting == 5)
			other_config.link.jitter_ns += 1;
		else
			other_config.allreduce_slices = false;  // every node must decide it alike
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
	Timing other_timing = timing;
	other_timing.refresh_interval += 1;
	check_differs(layout, group_config, other_timing);
	other_timing = timing;
	other_timing.failure_timeout += 1;
	check_differs(layout, group_config, other_timing);
	// how often a node is ticked is its own
	other_timing = timing;
	other_timing.tick_interval += 1;
	CHECK(make_group_id(layout, group_config, other_timing) == group_id);
}

// A piece datagram: what is encoded decodes to the same, and a whole piece fits in a datagram. Neither kind of datagram
// is read as the other. One of another group, one with its header cut short and one with bytes past the value's end are
// rejected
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
	for (size_t length : { (size_t)0, (size_t)3, piece_header_bytes - 1 }) {
		std::vector<char> cut(bytes.begin(), bytes.begin() + (long)length);
		CHECK(!decode_piece(cut, group_id));
	}
	bytes.push_back(0);  // the value's last piece, and one byte more
	CHECK(!decode_piece(bytes, group_id));
}

// A datagram is within the layout if the values it asks for or answers about exist there, and so do the shards of its
// sender and of each roster entry: the one the node is on, those its storage holds besides, those it left
TEST(datagram_that_names_what_is_outside_the_layout_is_found)
{
	const Layout layout = make_block_layout(2, 2, 8, 1);
	GroupConfig group_config;
	group_config.model = ModelShape(layout.G);
	const Env env(0, layout, group_config, Timing{}, 0);
	const auto is_within = [&](const Datagram &datagram) { return is_within_layout(layout, env.graph, datagram); };
	const ValueName known = stage_output_name(r1, 0, 3), unknown = stage_output_name(r1, layout.G, 3);
	CHECK(env.graph.is_valid_name(known) && !env.graph.is_valid_name(unknown));
	Datagram datagram;
	datagram.node_record.shard = layout.S - 1;
	datagram.node_record.storage_diff = make_diff(0, { layout.S - 1 });
	datagram.asks = { Ask{ known, 0, 0 } };
	datagram.answers = { Answer{ known, true, 0 } };
	datagram.roster_entries = { RosterEntry{
		1, Incarnation{ 1, 5 }, 0, 0, make_diff(0, { 0 }), { 0, layout.S - 1 } } };
	CHECK(is_within(datagram) && is_within(Datagram{}));
	const auto is_within_after = [&](auto &&change) {
		Datagram changed_datagram = datagram;
		change(changed_datagram);
		return is_within(changed_datagram);
	};
	CHECK(!is_within_after([&](Datagram &changed) { changed.asks.push_back(Ask{ unknown, 0, 0 }); }));
	CHECK(!is_within_after([&](Datagram &changed) { changed.answers.push_back(Answer{ unknown, false, 0 }); }));
	CHECK(!is_within_after([&](Datagram &changed) { changed.node_record.shard = layout.S; }) &&
		is_within_after([&](Datagram &changed) { changed.node_record.shard = -1; }));
	CHECK(!is_within_after(
		[&](Datagram &changed) { changed.node_record.storage_diff = make_diff(0, { layout.S }); }));
	CHECK(!is_within_after([&](Datagram &changed) { changed.roster_entries[0].shard = layout.S; }));
	CHECK(!is_within_after(
		[&](Datagram &changed) { changed.roster_entries[0].storage_diff = make_diff(0, { layout.S + 9 }); }));
	CHECK(!is_within_after([&](Datagram &changed) { changed.roster_entries[0].former_shards = { 0, layout.S }; }));
}
