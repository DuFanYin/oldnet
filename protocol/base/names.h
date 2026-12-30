// The protocol's value types: request ids, the names of a request's values, and the records a node sends about itself
// and about its lane.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <compare>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/enum_array.h"
#include "common/expect.h"
#include "common/numbers.h"
#include "common/time.h"
#include "protocol/base/layout.h"

namespace protocol {

using common::Duration;
using common::no_time;
using common::Time;

constexpr int32_t no_step = -2;            // no KV cache; or no step
constexpr int32_t before_first_step = -1;  // the empty KV cache: the state before step 0
constexpr int32_t no_node = -1;            // neither a node nor a requester
constexpr int32_t no_shard = -1;
constexpr int32_t no_stage = -1;
constexpr int32_t no_token = -1;
constexpr int16_t no_slice = -1;
// The number of the handoff, the all-reduce that a stage before the last ends each step with: this stage produces the
// partial sums, the next stage sums them. A stage's own all-reduces are numbered from 0.
constexpr uint8_t handoff_allreduce = 254;
constexpr uint8_t head_allreduce = 255;   // the head's: an argmax over every shard's rows of the head
constexpr int32_t fetch_ahead_steps = 2;  // a node asks for the inputs of this many steps past its KV cache

// The requester takes a `number` above the highest it has heard of and above every one it has used. So its ids are
// unique, and the later of its requests has the higher number.
struct RequestId {
	int32_t requester = no_node;  // its endpoint (no_node: no request)
	uint32_t number = 0;
	auto operator<=>(const RequestId &) const = default;
	explicit operator bool() const { return requester >= 0; }
	std::string str() const;
};
// The order in which every node computes requests: the lower number first, so that a request queues behind those its
// requester had heard of. Two requesters may take one number; then the lower requester goes first.
struct RequestOrder {
	bool operator()(const RequestId &a, const RequestId &b) const
	{
		if (a.number != b.number)
			return a.number < b.number;
		return a.requester < b.requester;
	}
};

// The kinds of values, with their notation: `g` is a stage, `q` a shard, `j` an all-reduce, `i` a step. A partial sum
// and a sum may be exchanged in slices, A(q, j, i)/r and S(g, j, i)/r. Graph::cut_slice says which bytes slice r has.
enum class ValueKind : uint8_t {
	request = 1,   // the request: its prompt and parameters
	token,         // Y(i): the token that step i yields
	stage_output,  // H(g, i): stage g's output of step i (the last stage's is the head's input)
	partial_sum,   // A(q, j, i): shard q's partial sum of all-reduce j of step i
	sum,           // S(g, j, i): the sum of all-reduce j of step i at stage g (stage g + 1 produces the handoff's)
	weights,       // W(q, r): range r of shard q's weights; belongs to no request
	table_rows,    // R(g, i): the rows of stage g's tables that step i reads
	tables,        // T(g, r): range r of stage g's tables; belongs to no request
	snapshot,      // K(q, i, r): range r of the snapshot of shard q's KV cache as it is after step i
};

constexpr std::optional<ValueKind> value_kind_of(uint8_t number)
{
	const bool is_kind =
		number >= std::to_underlying(ValueKind::request) && number <= std::to_underlying(ValueKind::snapshot);
	return is_kind ? std::optional(ValueKind{ number }) : std::nullopt;
}

// A value's name. It determines every bit of the value, whichever node computes or sends it. So a node may store a
// value from anyone, whenever it arrives.
//
// Names are ordered by stage or shard, then by slice, before anything else; KeptAskTable finds the slices of a value by
// that. The order has no other meaning: names are compared as words and not field by field, because maps hold thousands
// of them.
struct ValueName {
	ValueKind kind = ValueKind::request;
	uint8_t allreduce_number = 0;  // partial_sum, sum: which all-reduce; snapshot: the range
	int16_t slice = no_slice;      // partial_sum, sum: the slice's rank (no_slice: the whole value)
	int32_t stage_or_shard = 0;    // partial_sum, weights, snapshot: the shard; other kinds: the stage
	int32_t step = 0;              // weights, tables: the range; other kinds: the step
	RequestId request;             // weights, tables: none

	bool is_slice() const { return slice >= 0; }

	// Each of these requires one of the kinds named. Code that treats every kind alike (the wire format, a
	// storage's files, the check of a name) reads the fields themselves.
	int32_t stage() const  // stage_output, sum, table_rows, tables
	{
		common::expect(kind == ValueKind::stage_output || kind == ValueKind::sum ||
			kind == ValueKind::table_rows || kind == ValueKind::tables);
		return stage_or_shard;
	}
	int32_t shard() const  // partial_sum, weights, snapshot
	{
		common::expect(
			kind == ValueKind::partial_sum || kind == ValueKind::weights || kind == ValueKind::snapshot);
		return stage_or_shard;
	}
	int32_t range() const  // weights, tables, snapshot
	{
		common::expect(kind == ValueKind::weights || kind == ValueKind::tables || kind == ValueKind::snapshot);
		return kind == ValueKind::snapshot ? allreduce_number : step;
	}

	std::strong_ordering operator<=>(const ValueName &other) const
	{
		if (word(0) != other.word(0))
			return word(0) <=> other.word(0);
		if (step != other.step)
			return static_cast<uint32_t>(step) <=> static_cast<uint32_t>(other.step);
		return word(12) <=> other.word(12);
	}
	bool operator==(const ValueName &other) const
	{
		return word(0) == other.word(0) && step == other.step && word(12) == other.word(12);
	}
	std::string str() const;  // without the request

private:
	uint64_t word(size_t offset) const  // at 0: kind, all-reduce, slice, stage or shard; at 12: the request
	{
		uint64_t bytes;
		memcpy(&bytes, reinterpret_cast<const char *>(this) + offset, 8);
		return bytes;
	}
};
// word() reads the fields where they lie, so there may be no padding. The wire format and the values' formats are
// little-endian.
static_assert(sizeof(ValueName) == 20 && sizeof(RequestId) == 8 && std::endian::native == std::endian::little);

inline ValueName make_name(
	const RequestId &request, ValueKind kind, uint8_t allreduce, int32_t stage_or_shard, int32_t step)
{
	return ValueName{ .kind = kind,
		.allreduce_number = allreduce,
		.stage_or_shard = stage_or_shard,
		.step = step,
		.request = request };
}
inline ValueName request_name(const RequestId &request) { return make_name(request, ValueKind::request, 0, 0, 0); }
inline ValueName token_name(const RequestId &request, int32_t step)
{
	return make_name(request, ValueKind::token, 0, 0, step);
}
inline ValueName stage_output_name(const RequestId &request, int32_t stage, int32_t step)
{
	return make_name(request, ValueKind::stage_output, 0, stage, step);
}
inline ValueName partial_sum_name(const RequestId &request, int32_t shard, uint8_t allreduce, int32_t step)
{
	return make_name(request, ValueKind::partial_sum, allreduce, shard, step);
}
inline ValueName sum_name(const RequestId &request, int32_t stage, uint8_t allreduce, int32_t step)
{
	return make_name(request, ValueKind::sum, allreduce, stage, step);
}
inline ValueName slice_name(ValueName name, int rank)
{
	name.slice = common::narrow<int16_t>(rank);
	return name;
}
// The whole value that a slice belongs to. A name that is not a slice is returned unchanged.
inline ValueName whole_name(ValueName name)
{
	name.slice = no_slice;
	return name;
}
inline ValueName weights_name(int32_t shard, int32_t range)
{
	return make_name(RequestId{}, ValueKind::weights, 0, shard, range);
}
inline ValueName table_rows_name(const RequestId &request, int32_t stage, int32_t step)
{
	return make_name(request, ValueKind::table_rows, 0, stage, step);
}
inline ValueName tables_name(int32_t stage, int32_t range)
{
	return make_name(RequestId{}, ValueKind::tables, 0, stage, range);
}
// A snapshot is a shard's KV cache between two steps of a request. Its range is one byte of the name, so it has at most
// max_snapshot_ranges ranges: a group whose largest would have more is refused (Graph).
constexpr int max_snapshot_ranges = 256;
inline ValueName snapshot_name(const RequestId &request, int32_t shard, int32_t step, int32_t range)
{
	return make_name(request, ValueKind::snapshot, common::narrow<uint8_t>(range), shard, step);
}
inline bool is_snapshot(const ValueName &name) { return name.kind == ValueKind::snapshot; }
// A range of an object that a storage holds whole or not at all (StoredObjects): weights and tables, which belong to no
// request, and snapshots.
inline bool is_range(ValueKind kind)
{
	return kind == ValueKind::weights || kind == ValueKind::tables || kind == ValueKind::snapshot;
}
inline bool is_range(const ValueName &name) { return is_range(name.kind); }
inline ValueName range_name(ValueName name, int32_t range)  // another range of the same object
{
	if (is_snapshot(name))
		name.allreduce_number = common::narrow<uint8_t>(range);
	else
		name.step = range;
	return name;
}
// The object that a range belongs to, named by its range 0.
inline ValueName stored_object_name(const ValueName &range) { return range_name(range, 0); }
// The request itself and its tokens, which the request's headers hold (RequestHeaders).
inline bool is_request_or_token(const ValueName &name)
{
	return name.kind == ValueKind::request || name.kind == ValueKind::token;
}
// A whole partial sum or sum: its slices are cut from it.
inline bool can_be_sliced(const ValueName &name)
{
	return !name.is_slice() && (name.kind == ValueKind::partial_sum || name.kind == ValueKind::sum);
}
// What an ask is for. It orders the work at everything that the value passes: the uplink, the storage
// (protocol/io/storage.h), the room for what is read. An uplink sends a lower class only when nothing of a higher one
// is queued. The class goes with the ask and not with the name, because one node's step may wait for a sum that another
// node only backfills into its log.
// - step: a step waits for the value, and the node asked is the one to give it to the asker (Holders::pairing). It is
//   an input of the current step or of the next ones, an input of a value produced for another node, or what the
//   headers lack: requests and tokens. So is all that a node lacks to compute where no other node of its shard is as
//   far: its weights, a snapshot and its log. Every step of the request waits for that shard.
// - unpaired_step: a step waits for it too, but the node asked only holds it: another node is to give it, or the asker
//   adds it up itself. A whole stage may wait for what a node gives at step, so nothing of this class stands before it.
// - background: no step waits for it yet: what the log of a node lacks that is behind another of its shard.
// - extra_copy: any other copy of weights and snapshots, and tables.
enum class Priority : uint8_t { step, unpaired_step, background, extra_copy };
constexpr std::array all_priorities{ Priority::step, Priority::unpaired_step, Priority::background,
	Priority::extra_copy };
template <class T> using ByPriority = common::EnumArray<Priority, T, all_priorities.size()>;
constexpr bool is_for_step(Priority priority)
{
	return priority == Priority::step || priority == Priority::unpaired_step;
}
// What a number that came over the wire is (nullopt: nothing).
constexpr std::optional<Priority> priority_of(uint32_t number)
{
	return number < all_priorities.size() ? std::optional(all_priorities[number]) : std::nullopt;
}

struct Request {
	RequestId id;
	int32_t n_gen = 0, chunk_len = 8;
	std::vector<int32_t> prompt;
	bool operator==(const Request &) const = default;
};

// RequestReport::held_token_count of a sender that does not hold the request itself.
constexpr int32_t request_not_held = -1;
// What a datagram says about one requester: its highest request number that the sender knows, and how many of that
// request's tokens the sender holds, consecutive from the first (a node counts those written in its storage). The
// requester's earlier requests have ended. A requester that has every token reports the next number, which names no
// request yet.
struct RequestReport {
	RequestId request;
	int32_t held_token_count = request_not_held;
	bool operator==(const RequestReport &) const = default;
};

// What a node says about itself in every datagram but a piece.
struct NodeRecord {
	int32_t shard = no_shard;  // no_shard: it is on none
	bool is_loaded = false;    // the shard's weights are loaded: the node can compute
	StorageDiff storage_diff;
	bool operator==(const NodeRecord &) const = default;
};

// How far a node's log of a request is complete, at the stage of the shard it is on. Each number is the last step up to
// which every step from 0 is logged (before_first_step: none is). `shared_through` counts the values that every node of
// the stage logs alike. `partial_sums_through` counts the shard's own partial sums of the handoff, and stays
// before_first_step at a stage without a handoff. Backfilling moves only the first: a node has these partial sums from
// computing the steps or from pulling them with a snapshot of the shard.
struct LogProgress {
	int32_t shared_through = before_first_step, partial_sums_through = before_first_step;
	bool operator==(const LogProgress &) const = default;
};

// What a node says about its lane: its progress on the request named with it (NamedLaneRecord). A lane is where a node
// computes requests, one at a time. A node has one.
struct LaneRecord {
	int32_t kv_cache_step = no_step;  // the last step in its KV cache (no_step: it has no KV cache)
	// The step it is computing (no_step: none). How far it is within the step is not said.
	int32_t computing_step = no_step;
	int32_t first_missing_token_step = 0;  // it holds the token of every step before this one
	bool has_request = false;              // it holds the request itself
	// the log at the stage of the shard the node is on
	LogProgress log_progress = {};
	bool operator==(const LaneRecord &) const = default;
};
inline const LaneRecord not_started_record;  // of a node whose lane is not on the request

// How far a node has a request's log of a stage that it is not on: the last step up to which it has every value that
// the stage's nodes log alike.
struct OtherStageLog {
	int32_t stage = no_stage, through = before_first_step;
	bool operator==(const OtherStageLog &) const = default;
};

// Names a request's log at one stage in a node's storage. The shard and the lane are not part of the name: a node that
// left the stage, or whose lane went to another request and came back, finds the log again.
struct LogId {
	RequestId request;
	int32_t stage = no_stage;
	auto operator<=>(const LogId &) const = default;
};

}  // namespace protocol
