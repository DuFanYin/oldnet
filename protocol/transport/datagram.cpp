#include "protocol/transport/datagram.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>

#include "common/expect.h"
#include "common/hash.h"

namespace protocol {

// ---- the wire format
// Each part of a datagram has a function of Writer that writes it, and below it the one of Reader that reads it.

namespace {

constexpr uint32_t wire_format_version = 36;  // goes up when the format changes; part of the group's identity

// Where a Writer puts what it writes: the bytes themselves, or only how many they are.
struct ByteSink {
	std::vector<char> bytes;
	void put(const void *data, size_t size)
	{
		const size_t end = bytes.size();
		bytes.resize(end + size);
		memcpy(bytes.data() + end, data, size);
	}
};
struct CountSink {
	size_t count = 0;
	void put(const void *, size_t size) { count += size; }
};

template <class Sink> struct Writer {
	Sink sink;

	template <class T> void put(T value) { sink.put(&value, sizeof value); }
	void put_request(const RequestId &request);
	void put_name(const ValueName &name);
	void put_stamp(const Stamp &stamp);
	void put_storage_diff(const StorageDiff &storage_diff);
	void put_node_record(const NodeRecord &node_record);
	void put_lane_record(const NamedLaneRecord &named_record);
	void put_roster_entry(const RosterEntry &entry);
	void put_roster_entries(const std::vector<RosterEntry> &entries);
	void put_request_reports(uint32_t lowest_free_request_number, const std::vector<RequestReport> &reports);
	void put_liveness_ages(uint16_t first_node, const std::vector<uint8_t> &ages);
	void put_asks(const std::vector<Ask> &asks);
	void put_answers(const std::vector<Answer> &answers);
	void put_refresh(const KeptAskRefresh &refresh);
	void put_refresh_answer(const KeptAskRefresh::Answer &answer);
	void put_datagram(const Datagram &datagram, uint32_t group_id);
};

struct RequestReports {
	uint32_t lowest_free_request_number = 0;
	std::vector<RequestReport> reports;
};

struct LivenessAgesPart {
	uint16_t first_node = 0;
	std::vector<uint8_t> ages;
};

// `ok` turns false, and stays so, once the bytes end too soon or a field that is checked is not valid.
struct Reader {
	const std::vector<char> &bytes;
	size_t at = 0;
	bool ok = true;

	template <class T> T get()
	{
		T value{};
		if (at + sizeof value > bytes.size()) {
			ok = false;
			return value;
		}
		memcpy(&value, bytes.data() + at, sizeof value);
		at += sizeof value;
		return value;
	}
	RequestId request();
	ValueName name();
	Stamp stamp();
	NodeRecord node_record();
	NamedLaneRecord lane_record();
	RosterEntry roster_entry();
	std::vector<int32_t> shards(int count);
	std::vector<RosterEntry> roster_entries();
	RequestReports request_reports();
	LivenessAgesPart liveness_ages();
	std::vector<Ask> asks();
	std::vector<Answer> answers();
	KeptAskRefresh refresh();
	KeptAskRefresh::Answer refresh_answer();
};

template <class Sink> void Writer<Sink>::put_request(const RequestId &request)
{
	put(request.requester);
	put(request.number);
}

RequestId Reader::request()
{
	RequestId request;
	request.requester = get<int32_t>();
	request.number = get<uint32_t>();
	return request;
}

template <class Sink> void Writer<Sink>::put_name(const ValueName &name)
{
	put_request(name.request);
	put(std::to_underlying(name.kind));
	put(name.allreduce_number);
	put(name.stage_or_shard);
	put(name.step);
	put(name.slice);
}

ValueName Reader::name()
{
	ValueName name;
	name.request = request();
	const std::optional<ValueKind> kind = value_kind_of(get<uint8_t>());
	name.kind = kind.value_or(name.kind);
	name.allreduce_number = get<uint8_t>();
	name.stage_or_shard = get<int32_t>();
	name.step = get<int32_t>();
	name.slice = get<int16_t>();
	ok = ok && kind.has_value();
	return name;
}

template <class Sink> void Writer<Sink>::put_stamp(const Stamp &stamp)
{
	put(stamp.incarnation.number);
	put(stamp.incarnation.nonce);
	put(stamp.time.ns());
}

Stamp Reader::stamp()
{
	Stamp stamp;
	stamp.incarnation.number = get<uint32_t>();
	stamp.incarnation.nonce = get<uint32_t>();
	stamp.time = Time::from_ns(get<uint64_t>());
	return stamp;
}

// Flags of a NodeRecord. missing_tables_follow_flag is in the byte that counts StorageDiff::extra_weights:
// missing_tables comes before them.
constexpr uint8_t loaded_flag = 1 << 1;
constexpr uint8_t storage_diff_flag = 1 << 3;  // the storage is not as the layout has it: the difference follows
constexpr uint8_t missing_tables_follow_flag = 1 << 7;

template <class Sink> void Writer<Sink>::put_node_record(const NodeRecord &node_record)
{
	const bool is_off_layout = node_record.storage_diff != StorageDiff{};
	put(node_record.shard);
	put(common::narrow<uint8_t>(
		(node_record.is_loaded ? loaded_flag : 0) | (is_off_layout ? storage_diff_flag : 0)));
	if (is_off_layout)
		put_storage_diff(node_record.storage_diff);
}

template <class Sink> void Writer<Sink>::put_storage_diff(const StorageDiff &storage_diff)
{
	put(storage_diff.missing_weights);
	put(common::narrow<uint8_t>(
		storage_diff.extra_weights.size() | (storage_diff.missing_tables ? missing_tables_follow_flag : 0)));
	if (storage_diff.missing_tables)
		put(storage_diff.missing_tables);
	for (uint8_t byte : storage_diff.extra_weights)
		put(byte);
}

NodeRecord Reader::node_record()
{
	NodeRecord node_record;
	node_record.shard = get<int32_t>();
	const uint8_t flags = get<uint8_t>();
	node_record.is_loaded = flags & loaded_flag;
	if (!(flags & storage_diff_flag))
		return node_record;
	node_record.storage_diff.missing_weights = get<uint32_t>();
	const uint8_t count_and_flag = get<uint8_t>();
	if (count_and_flag & missing_tables_follow_flag)
		node_record.storage_diff.missing_tables = get<uint32_t>();
	for (int remaining = count_and_flag & ~missing_tables_follow_flag; remaining > 0 && ok; remaining--)
		node_record.storage_diff.extra_weights.push_back(get<uint8_t>());
	return node_record;
}

// In the byte that says whether the sender has the request itself.
constexpr uint8_t has_request_flag = 1, stage_log_follows_flag = 2;

template <class Sink> void Writer<Sink>::put_lane_record(const NamedLaneRecord &named_record)
{
	const LaneRecord &lane_record = named_record.record;
	put_request(named_record.request);
	const std::optional<OtherStageLog> &log = named_record.receiver_stage_log;
	put(static_cast<uint8_t>(
		(lane_record.has_request ? has_request_flag : 0) | (log ? stage_log_follows_flag : 0)));
	put(lane_record.kv_cache_step);
	put(lane_record.computing_step);
	put(lane_record.first_missing_token_step);
	put(lane_record.log_progress.shared_through);
	put(lane_record.log_progress.partial_sums_through);
	if (log) {
		put(common::narrow<uint16_t>(log->stage));
		put(log->through);
	}
}

NamedLaneRecord Reader::lane_record()
{
	NamedLaneRecord named_record;
	LaneRecord &lane_record = named_record.record;
	named_record.request = request();
	const uint8_t flags = get<uint8_t>();
	lane_record.has_request = flags & has_request_flag;
	lane_record.kv_cache_step = get<int32_t>();
	lane_record.computing_step = get<int32_t>();
	lane_record.first_missing_token_step = get<int32_t>();
	lane_record.log_progress.shared_through = get<int32_t>();
	lane_record.log_progress.partial_sums_through = get<int32_t>();
	if (flags & stage_log_follows_flag) {
		const int32_t stage = get<uint16_t>();
		named_record.receiver_stage_log = OtherStageLog{ .stage = stage, .through = get<int32_t>() };
	}
	return named_record;
}

// Flags of a roster entry: missing_weights and missing_tables are written only if nonzero.
constexpr uint8_t missing_weights_flag = 1 << 0;
constexpr uint8_t missing_tables_flag = 1 << 1;

// The extra shards are written as numbers and not as bits as in a node record: an entry goes into a datagram only if it
// fits, so its size needs no bound.
template <class Sink> void Writer<Sink>::put_roster_entry(const RosterEntry &entry)
{
	const StorageDiff &storage_diff = entry.storage_diff;
	put(entry.node);
	put(entry.incarnation.number);
	put(entry.incarnation.nonce);
	put(entry.version);
	put(common::narrow<int16_t>(entry.shard));
	put(common::narrow<uint8_t>((storage_diff.missing_weights ? missing_weights_flag : 0) |
		(storage_diff.missing_tables ? missing_tables_flag : 0)));
	if (storage_diff.missing_weights)
		put(storage_diff.missing_weights);
	if (storage_diff.missing_tables)
		put(storage_diff.missing_tables);
	const std::vector<int32_t> extra_shards = storage_diff.extra_shards();
	put(common::narrow<uint16_t>(extra_shards.size()));
	for (int32_t shard : extra_shards)
		put(common::narrow<uint16_t>(shard));
	put(common::narrow<uint8_t>(entry.former_shards.size()));
	for (int32_t shard : entry.former_shards)
		put(common::narrow<uint16_t>(shard));
}

// Accepts only what put_roster_entry can write: shard lists strictly ascending and below max_shards, at most
// max_former_shards former shards, and flags that match nonzero fields.
RosterEntry Reader::roster_entry()
{
	RosterEntry entry;
	StorageDiff &storage_diff = entry.storage_diff;
	entry.node = get<int32_t>();
	entry.incarnation.number = get<uint32_t>();
	entry.incarnation.nonce = get<uint32_t>();
	entry.version = get<uint32_t>();
	entry.shard = get<int16_t>();
	if (entry.shard < no_shard || entry.shard >= max_shards)
		ok = false;
	const uint8_t flags = get<uint8_t>();
	if (flags & ~(missing_weights_flag | missing_tables_flag))
		ok = false;
	if (flags & missing_weights_flag) {
		storage_diff.missing_weights = get<uint32_t>();
		ok = ok && storage_diff.missing_weights != 0;
	}
	if (flags & missing_tables_flag) {
		storage_diff.missing_tables = get<uint32_t>();
		ok = ok && storage_diff.missing_tables != 0;
	}
	for (int32_t shard : shards(get<uint16_t>()))
		storage_diff.add_extra(shard);
	const int former_shard_count = get<uint8_t>();
	if (former_shard_count > static_cast<int>(max_former_shards))
		ok = false;
	entry.former_shards = shards(former_shard_count);
	return entry;
}

// Reads `count` shards, which must be strictly ascending and below max_shards.
std::vector<int32_t> Reader::shards(int count)
{
	std::vector<int32_t> shards;
	int32_t previous = -1;
	for (int remaining = count; remaining > 0 && ok; remaining--) {
		const int32_t shard = get<uint16_t>();
		if (shard <= previous || shard >= max_shards)
			ok = false;
		if (ok)
			shards.push_back(shard);
		previous = shard;
	}
	return shards;
}

template <class Sink> void Writer<Sink>::put_roster_entries(const std::vector<RosterEntry> &entries)
{
	put(common::narrow<uint8_t>(entries.size()));
	for (const RosterEntry &entry : entries)
		put_roster_entry(entry);
}

std::vector<RosterEntry> Reader::roster_entries()
{
	std::vector<RosterEntry> entries;
	for (int remaining = get<uint8_t>(); remaining > 0 && ok; remaining--)
		entries.push_back(roster_entry());
	return entries;
}

template <class Sink>
void Writer<Sink>::put_request_reports(uint32_t lowest_free_request_number, const std::vector<RequestReport> &reports)
{
	put(common::narrow<uint8_t>(reports.size()));
	put(lowest_free_request_number);
	for (const RequestReport &report : reports) {
		put_request(report.request);
		put(report.held_token_count);
	}
}

RequestReports Reader::request_reports()
{
	RequestReports received;
	const int count = get<uint8_t>();
	received.lowest_free_request_number = get<uint32_t>();
	if ((count == 0 && !received.lowest_free_request_number) || count > static_cast<int>(max_request_reports))
		ok = false;
	for (int remaining = count; remaining > 0 && ok; remaining--) {
		RequestReport report;
		report.request = request();
		report.held_token_count = get<int32_t>();
		received.reports.push_back(report);
	}
	return received;
}

template <class Sink> void Writer<Sink>::put_liveness_ages(uint16_t first_node, const std::vector<uint8_t> &ages)
{
	put(first_node);
	put(common::narrow<uint16_t>(ages.size()));
	for (uint8_t age : ages)
		put(age);
}

LivenessAgesPart Reader::liveness_ages()
{
	LivenessAgesPart received;
	received.first_node = get<uint16_t>();
	const size_t count = get<uint16_t>();
	if (count == 0 || count > max_age_nodes)
		ok = false;
	for (size_t remaining = count; remaining > 0 && ok; remaining--)
		received.ages.push_back(get<uint8_t>());
	return received;
}

// The top bits of an ask's length carry its other fields.
constexpr int ask_lost_bit = 28, ask_priority_bit = 29, ask_only_if_held_bit = 31;

template <class Sink> void Writer<Sink>::put_asks(const std::vector<Ask> &asks)
{
	put(common::narrow<uint8_t>(asks.size()));
	for (const Ask &ask : asks) {
		common::expect(ask.length < 1u << ask_lost_bit);
		put_name(ask.name);
		put(ask.offset);
		put(ask.length | static_cast<uint32_t>(ask.is_for_lost_bytes) << ask_lost_bit |
			static_cast<uint32_t>(ask.priority) << ask_priority_bit |
			static_cast<uint32_t>(ask.only_if_held) << ask_only_if_held_bit);
	}
}

std::vector<Ask> Reader::asks()
{
	std::vector<Ask> asks;
	for (int remaining = get<uint8_t>(); remaining > 0 && ok; remaining--) {
		Ask ask;
		ask.name = name();
		ask.offset = get<uint32_t>();
		const uint32_t length = get<uint32_t>();
		ask.length = length & ((1u << ask_lost_bit) - 1);
		ask.is_for_lost_bytes = length >> ask_lost_bit & 1;
		const std::optional<Priority> priority = priority_of(length >> ask_priority_bit & 3);
		ask.priority = priority.value_or(ask.priority);
		ask.only_if_held = length >> ask_only_if_held_bit;
		ok = ok && priority.has_value();
		asks.push_back(ask);
	}
	return asks;
}

// Codes in an answer's bytes_ahead for the cases that have no number: not held; not held, but the ask is kept; held,
// but still being read or produced.
constexpr uint32_t not_held = UINT32_MAX, not_held_kept = UINT32_MAX - 1, held_preparing = UINT32_MAX - 2,
		   held_no_place = UINT32_MAX - 3;
static_assert(held_no_place == max_bytes_ahead + 1);

uint32_t encode_answer_state(const Answer &answer)
{
	switch (answer.kind) {
	case Answer::Kind::not_held:
		return not_held;
	case Answer::Kind::ask_kept:
		return not_held_kept;
	case Answer::Kind::no_place:
		return held_no_place;
	case Answer::Kind::preparing:
		return held_preparing;
	case Answer::Kind::sending:
		break;
	}
	return answer.bytes_ahead;
}

template <class Sink> void Writer<Sink>::put_answers(const std::vector<Answer> &answers)
{
	put(common::narrow<uint8_t>(answers.size()));
	for (const Answer &answer : answers) {
		put_name(answer.name);
		put(encode_answer_state(answer));
	}
}

std::vector<Answer> Reader::answers()
{
	std::vector<Answer> answers;
	for (int remaining = get<uint8_t>(); remaining > 0 && ok; remaining--) {
		Answer answer;
		answer.name = name();
		const uint32_t state = get<uint32_t>();
		answer.kind = state == not_held   ? Answer::Kind::not_held
			: state == not_held_kept  ? Answer::Kind::ask_kept
			: state == held_no_place  ? Answer::Kind::no_place
			: state == held_preparing ? Answer::Kind::preparing
						  : Answer::Kind::sending;
		answer.bytes_ahead = state <= max_bytes_ahead ? state : 0;
		answers.push_back(answer);
	}
	return answers;
}

template <class Sink> void Writer<Sink>::put_refresh(const KeptAskRefresh &refresh)
{
	put(refresh.count);
	put(refresh.digest);
}

KeptAskRefresh Reader::refresh()
{
	KeptAskRefresh refresh;
	refresh.count = get<uint16_t>();
	refresh.digest = get<uint32_t>();
	return refresh;
}

template <class Sink> void Writer<Sink>::put_refresh_answer(const KeptAskRefresh::Answer &answer)
{
	put(static_cast<uint8_t>(answer.matches));
	put(answer.refresh_digest);
}

KeptAskRefresh::Answer Reader::refresh_answer()
{
	KeptAskRefresh::Answer answer;
	const uint8_t matches = get<uint8_t>();
	if (matches > 1)
		ok = false;
	answer.matches = matches == 1;
	answer.refresh_digest = get<uint32_t>();
	return answer;
}

// Which optional parts a datagram carries, a bit each. wants_answer and starts_gossip have no bytes besides their bit.
namespace part {
constexpr uint8_t wants_answer = 1 << 0;
constexpr uint8_t roster_entries = 1 << 1;
constexpr uint8_t answers = 1 << 2;
constexpr uint8_t starts_gossip = 1 << 3;
constexpr uint8_t liveness_ages = 1 << 4;
constexpr uint8_t request_reports = 1 << 5;
constexpr uint8_t refresh = 1 << 6;
constexpr uint8_t refresh_answer = 1 << 7;
}  // namespace part

uint8_t present_parts(const Datagram &datagram)
{
	int parts = 0;
	parts |= datagram.wants_answer ? part::wants_answer : 0;
	parts |= !datagram.roster_entries.empty() ? part::roster_entries : 0;
	parts |= !datagram.answers.empty() ? part::answers : 0;
	parts |= datagram.starts_gossip ? part::starts_gossip : 0;
	parts |= !datagram.liveness_ages.empty() ? part::liveness_ages : 0;
	parts |= datagram.lowest_free_request_number || !datagram.request_reports.empty() ? part::request_reports : 0;
	parts |= datagram.kept_ask_refresh ? part::refresh : 0;
	parts |= datagram.kept_ask_refresh_answer ? part::refresh_answer : 0;
	return common::narrow<uint8_t>(parts);
}

template <class Sink> void Writer<Sink>::put_datagram(const Datagram &datagram, uint32_t group_id)
{
	const uint8_t parts = present_parts(datagram);
	put(group_id);
	put(datagram.sender);
	put_stamp(datagram.stamp);
	put_stamp(datagram.echo);
	put(datagram.read_past_echo_ms);
	put_node_record(datagram.node_record);
	put_lane_record(datagram.lane);
	put(datagram.roster_digest);
	put(parts);
	if (parts & part::roster_entries)
		put_roster_entries(datagram.roster_entries);
	if (parts & part::request_reports)
		put_request_reports(datagram.lowest_free_request_number, datagram.request_reports);
	if (parts & part::liveness_ages)
		put_liveness_ages(datagram.first_age_node, datagram.liveness_ages);
	put_asks(datagram.asks);
	if (parts & part::answers)
		put_answers(datagram.answers);
	if (parts & part::refresh)
		put_refresh(*datagram.kept_ask_refresh);
	if (parts & part::refresh_answer)
		put_refresh_answer(*datagram.kept_ask_refresh_answer);
}

// What a piece datagram begins with, where a general one has the group's identity. The constant is arbitrary.
uint32_t piece_group_id(uint32_t group_id) { return group_id ^ 0x6b6c7562; }

}  // namespace

std::vector<char> encode(const Datagram &datagram, uint32_t group_id)
{
	Writer<ByteSink> out;
	out.put_datagram(datagram, group_id);
	return std::move(out.sink.bytes);
}

std::optional<Datagram> decode(const std::vector<char> &bytes, uint32_t group_id)
{
	Reader in{ .bytes = bytes };
	if (in.get<uint32_t>() != group_id)
		return std::nullopt;
	Datagram datagram;
	datagram.sender = in.get<int32_t>();
	datagram.stamp = in.stamp();
	datagram.echo = in.stamp();
	datagram.read_past_echo_ms = in.get<uint16_t>();
	datagram.node_record = in.node_record();
	datagram.lane = in.lane_record();
	datagram.roster_digest = in.get<uint64_t>();
	const uint8_t parts = in.get<uint8_t>();
	datagram.wants_answer = parts & part::wants_answer;
	datagram.starts_gossip = parts & part::starts_gossip;
	if (parts & part::roster_entries)
		datagram.roster_entries = in.roster_entries();
	if (parts & part::request_reports) {
		RequestReports received = in.request_reports();
		datagram.lowest_free_request_number = received.lowest_free_request_number;
		datagram.request_reports = std::move(received.reports);
	}
	if (parts & part::liveness_ages) {
		LivenessAgesPart received = in.liveness_ages();
		datagram.first_age_node = received.first_node;
		datagram.liveness_ages = std::move(received.ages);
	}
	datagram.asks = in.asks();
	if (parts & part::answers)
		datagram.answers = in.answers();
	if (parts & part::refresh)
		datagram.kept_ask_refresh = in.refresh();
	if (parts & part::refresh_answer)
		datagram.kept_ask_refresh_answer = in.refresh_answer();
	if (!in.ok || in.at != bytes.size())
		return std::nullopt;
	return datagram;
}

std::vector<char> encode_piece(const Piece &piece, int32_t sender, uint32_t group_id)
{
	Writer<ByteSink> out;
	out.sink.bytes.reserve(piece_header_bytes + piece.bytes.size());
	out.put(piece_group_id(group_id));
	out.put(sender);
	out.put_name(piece.name);
	out.put(piece.offset);
	out.put(piece.total_bytes);
	out.put(piece.parity_count);
	out.sink.bytes.insert(out.sink.bytes.end(), piece.bytes.begin(), piece.bytes.end());
	return std::move(out.sink.bytes);
}

std::optional<ReceivedPiece> decode_piece(const std::vector<char> &bytes, uint32_t group_id)
{
	Reader in{ .bytes = bytes };
	if (in.get<uint32_t>() != piece_group_id(group_id))
		return std::nullopt;
	ReceivedPiece received;
	received.sender = in.get<int32_t>();
	Piece &piece = received.piece;
	piece.name = in.name();
	piece.offset = in.get<uint32_t>();
	piece.total_bytes = in.get<uint32_t>();
	piece.parity_count = in.get<uint8_t>();
	if (!in.ok || static_cast<uint64_t>(piece.offset) + (bytes.size() - in.at) > piece.total_bytes)
		return std::nullopt;
	piece.bytes.assign(bytes.begin() + static_cast<ptrdiff_t>(in.at), bytes.end());
	return received;
}

std::optional<ValueKind> find_piece_kind(const std::vector<char> &bytes, uint32_t group_id)
{
	Reader in{ .bytes = bytes };
	if (in.get<uint32_t>() != piece_group_id(group_id))
		return std::nullopt;
	in.get<int32_t>();  // the sender
	const ValueName name = in.name();
	return in.ok ? std::optional(name.kind) : std::nullopt;
}

// ---- sizes on the wire

// Each is what the Writer would write, counted.

size_t roster_entry_bytes(const RosterEntry &entry)
{
	Writer<CountSink> out;
	out.put_roster_entry(entry);
	return out.sink.count;
}

size_t encoded_diff_bytes(const StorageDiff &storage_diff)
{
	if (storage_diff == StorageDiff{})
		return 0;
	Writer<CountSink> out;
	out.put_storage_diff(storage_diff);
	return out.sink.count;
}

size_t datagram_bytes(const Datagram &datagram)
{
	Writer<CountSink> out;
	out.put_datagram(datagram, 0);
	return out.sink.count;
}

size_t answers_bytes(size_t answer_count) { return answer_count == 0 ? 0 : 1 + answer_bytes * answer_count; }

void add_answers(
	Datagram &datagram, std::vector<Answer> &&answers, const std::optional<KeptAskRefresh::Answer> &refresh_answer)
{
	datagram.kept_ask_refresh_answer = refresh_answer;
	const size_t bytes_before = datagram_bytes(datagram);  // the answer to the refresh included
	const auto bytes_added = [&] { return answers_bytes(answers.size()); };
	while (!answers.empty() && bytes_before + bytes_added() > max_datagram_bytes)
		answers.pop_back();
	datagram.answers = std::move(answers);
}

// ---- digests

using common::Fnv1a;

uint32_t name_digest(const ValueName &name)
{
	Writer<ByteSink> out;
	out.put_name(name);
	Fnv1a digest;
	digest.add_bytes(out.sink.bytes);
	return static_cast<uint32_t>(digest.value ^ digest.value >> 32);
}

uint64_t roster_entry_digest(const RosterEntry &entry)
{
	Writer<ByteSink> out;
	out.put_roster_entry(entry);
	Fnv1a digest;
	digest.add_bytes(out.sink.bytes);
	// A roster's digest is the xor of these digests, so each must be well mixed.
	return common::mix_bits(digest.value);
}

uint32_t make_group_id(const Layout &layout, const GroupConfig &group_config, const Timing &timing)
{
	Fnv1a digest;
	digest.add_number(wire_format_version);
	digest.add_number(piece_bytes);

	for (int count : { layout.G, layout.P, layout.S, layout.N, layout.assigned_shards_by_node.size(),
		     common::narrow<int>(layout.table_stages.size()) })
		digest.add_number(count);
	for (const std::set<int32_t> &stored : layout.assigned_shards_by_node) {
		digest.add_number(stored.size());
		for (int32_t shard : stored)
			digest.add_number(shard);
	}
	for (int32_t stage : layout.table_stages)
		digest.add_number(stage);

	digest.add_number(group_config.n_ctx);
	digest.add_number(group_config.range_bytes);
	digest.add_number(group_config.max_requesters);
	digest.add_number(group_config.link.one_way_delay.ns());
	digest.add_number(group_config.link.max_jitter.ns());
	digest.add_number(std::bit_cast<uint64_t>(group_config.link.up_mbit));
	digest.add_number(std::bit_cast<uint64_t>(group_config.link.down_mbit));
	digest.add_number(group_config.allreduce_slices);
	digest.add_number(group_config.compute_threads);
	digest.add_number(timing.refresh_interval.ns());
	digest.add_number(timing.failure_timeout.ns());
	digest.add_number(timing.gossip_interval.ns());

	digest.add_number(group_config.model.stages.size());
	for (const ModelShape::StageShape &stage_shape : group_config.model.stages) {
		digest.add_number(stage_shape.allreduces.size());
		for (const AllreduceBytes &allreduce : stage_shape.allreduces) {
			digest.add_number(allreduce.own);
			digest.add_number(allreduce.added);
		}
		digest.add_number(stage_shape.handoff.own);
		digest.add_number(stage_shape.handoff.added);
		digest.add_number(stage_shape.output_bytes_per_token);
		digest.add_number(stage_shape.row_history_tokens);
		digest.add_number(stage_shape.weights_bytes);
		digest.add_number(stage_shape.tables_bytes);
	}
	// What only a group that takes snapshots goes by.
	if (group_config.snapshot_every > 0) {
		digest.add_number(group_config.snapshot_every);
		for (const ModelShape::StageShape &stage_shape : group_config.model.stages) {
			digest.add_number(stage_shape.snapshot_bytes);
			digest.add_number(stage_shape.snapshot_position_bytes);
		}
	}
	return static_cast<uint32_t>(digest.value ^ digest.value >> 32);
}

// ---- whether what a datagram says is within the layout

// Whether the shards said of a node are within the layout: the one it is on, those its storage holds besides (a bitmap,
// with no byte past the last shard's), and those it left (ascending).
static bool are_shards_of_layout(
	const Layout &layout, int32_t shard, const StorageDiff &storage_diff, const std::vector<int32_t> &former_shards)
{
	const std::vector<uint8_t> &extra_weights = storage_diff.extra_weights;
	// one past the last shard in the bitmap (0: none)
	const size_t end_shard = extra_weights.empty()
		? 0
		: 8 * (extra_weights.size() - 1) + static_cast<size_t>(std::bit_width(extra_weights.back()));
	if (extra_weights.size() > (static_cast<size_t>(layout.S) + 7) / 8 || end_shard > static_cast<size_t>(layout.S))
		return false;
	return shard < layout.S && (former_shards.empty() || former_shards.back() < layout.S);
}

bool has_valid_names_and_shards(const Layout &layout, const Graph &graph, const Datagram &datagram)
{
	for (const Ask &ask : datagram.asks)
		if (!graph.is_valid_name(ask.name))
			return false;
	for (const Answer &answer : datagram.answers)
		if (!graph.is_valid_name(answer.name))
			return false;
	for (const RosterEntry &entry : datagram.roster_entries)
		if (!are_shards_of_layout(layout, entry.shard, entry.storage_diff, entry.former_shards))
			return false;
	if (const auto &log = datagram.lane.receiver_stage_log; log && !layout.is_stage(log->stage))
		return false;
	return are_shards_of_layout(layout, datagram.node_record.shard, datagram.node_record.storage_diff, {});
}

}  // namespace protocol
