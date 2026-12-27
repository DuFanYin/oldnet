// The protocol's value types: request ids, the names of a request's values, and the records a node sends about itself
// and about its lane.
#pragma once
#include <algorithm>
#include <bit>
#include <compare>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/layout.h"

namespace protocol {

constexpr int32_t no_step = -2;            // no KV cache; or no step
constexpr int32_t before_first_step = -1;  // the empty KV cache: the state before step 0
constexpr int32_t no_node = -1;            // neither a node nor a requester
constexpr int32_t no_shard = -1;
constexpr int no_stage = -1;
constexpr int32_t no_token = -1;
// The handoff's all-reduce number. A stage before the last ends each step with it: this stage makes the partial sums,
// the next stage sums them.
constexpr uint8_t handoff_allreduce = 254;
constexpr uint8_t head_allreduce = 255;   // the head's: an argmax over every shard's rows of the head
constexpr int32_t fetch_ahead_steps = 2;  // a node asks for the inputs of this many steps past its KV cache

// A request's id. The requester picks `number` above the highest number it has heard of and above every number it has
// used. So ids are unique, and the later of a requester's requests has the higher number.
struct RequestId {
	int32_t requester = no_node;  // its endpoint (no_node: no request)
	uint32_t number = 0;
	auto operator<=>(const RequestId &) const = default;
	explicit operator bool() const { return requester >= 0; }
	std::string str() const;
};
// The order in which every node computes requests: the lower number first, so a new request queues behind those already
// known. Two requesters may pick the same number at the same time; then the lower requester goes first.
struct RequestOrder {
	bool operator()(const RequestId &a, const RequestId &b) const
	{
		if (a.number != b.number)
			return a.number < b.number;
		return a.requester < b.requester;
	}
};

// The kinds of values, with their notation: `g` is a stage, `q` a shard, `j` an all-reduce, `i` a step.
//
// An all-reduce may be exchanged in slices. A(q, j, i)/r is slice r of the added bytes of q's partial sum, preceded by
// q's own bytes if q has rank r. S(g, j, i)/r is the same slice of the sum; the shard of rank r of the stage that sums
// makes it (protocol/base/reduce.h).
enum class ValueKind : uint8_t {
	request = 1,   // the request: its prompt and parameters
	token,         // Y(i): the token that step i yields
	stage_output,  // H(g, i): stage g's output of step i (the last stage's is the head's input)
	partial_sum,   // A(q, j, i): shard q's partial sum of all-reduce j of step i
	sum,           // S(g, j, i): the sum of all-reduce j of step i at stage g (stage g + 1 makes the handoff's)
	weights,       // W(q, r): range r of shard q's weights; belongs to no request
	table_rows,    // R(g, i): the rows of stage g's tables that step i reads
	tables,        // T(g, r): range r of stage g's tables; belongs to no request
};

// A value's name. The name determines every bit of the value, whichever node computes it or sends it. So a node stores
// a value wherever it lacks it, no matter who sent it or when.
//
// Names are compared as 8-byte words and not field by field, because maps hold thousands of them. The request is
// compared last: the names in one map mostly share it.
struct ValueName {
	ValueKind kind = ValueKind::request;
	uint8_t allreduce_number = 0;  // partial_sum, sum: which all-reduce
	int16_t slice = -1;            // partial_sum, sum: the slice's rank (-1: the whole value)
	int32_t stage_or_shard = 0;    // partial_sum, weights: the shard; other kinds: the stage
	int32_t step = 0;              // weights, tables: the range; other kinds: the step
	RequestId request;             // weights, tables: none

	// Each of these is valid only for the kinds named.
	int stage() const { return stage_or_shard; }      // stage_output, sum, table_rows, tables
	int32_t shard() const { return stage_or_shard; }  // partial_sum, weights
	int32_t range() const { return step; }            // weights, tables

	std::strong_ordering operator<=>(const ValueName &other) const
	{
		if (word(0) != other.word(0))
			return word(0) <=> other.word(0);
		if (step != other.step)
			return (uint32_t)step <=> (uint32_t)other.step;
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
		memcpy(&bytes, (const char *)this + offset, 8);
		return bytes;
	}
};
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
	name.slice = (int16_t)rank;
	return name;
}
// The whole value that a slice belongs to. A name that is not a slice is returned unchanged.
inline ValueName whole_name(ValueName name)
{
	name.slice = -1;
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
// Weights and tables. Storages hold them from the start. They belong to no request, and no step waits for them. A node
// whose storage lacks them fetches them range by range. stored_object_name names the whole object that a range belongs
// to, by its range 0.
inline bool is_stored_object(const ValueName &name)
{
	return name.kind == ValueKind::weights || name.kind == ValueKind::tables;
}
inline ValueName stored_object_name(ValueName range)
{
	range.step = 0;
	return range;
}
// The request itself and its tokens. The request's headers hold them (RequestHeaders), not a step's memory or log.
inline bool is_request_or_token(const ValueName &name)
{
	return name.kind == ValueKind::request || name.kind == ValueKind::token;
}
// A whole partial sum or sum. Its slices are cut from it.
inline bool can_be_sliced(const ValueName &name)
{
	return name.slice < 0 && (name.kind == ValueKind::partial_sum || name.kind == ValueKind::sum);
}
// What an ask is for. An uplink sends a lower class only when nothing of a higher one is queued. The class depends on
// who wants the value, not on its name: a step may wait for a sum that another node only backfills into its log. So
// every ask carries its class (Ask::priority).
// - step: a step waits for the value. It is an input of the current step or of the next ones, an input of a value made
//   for another node, or the request being computed.
// - background: no step waits for the value yet: the weights of the shard the node is on, what its logs and headers
//   lack.
// - extra_copy: the value is only one more copy: the weights of a shard the node is not on, a stage's tables.
enum class Priority : uint8_t { step, background, extra_copy };
constexpr size_t priority_count = 3;

struct Request {
	RequestId id;
	int32_t n_gen = 0, chunk_len = 8;
	std::vector<int32_t> prompt;
	bool operator==(const Request &) const = default;
};

// RequestReport::held_token_count of a sender that does not hold the request itself.
constexpr int32_t request_not_held = -1;
// What a datagram says about one requester: its highest known request number, and how many of that request's tokens the
// sender holds, consecutive from the first. The requester's earlier requests have ended. A requester that has every
// token reports number + 1, which names no request.
struct RequestReport {
	RequestId request;
	int32_t held_token_count = request_not_held;
	bool operator==(const RequestReport &) const = default;
};

// What a node says about itself in every datagram.
struct NodeRecord {
	int32_t shard = no_shard;  // no_shard: it is on none
	bool is_loaded = false;    // the shard's weights are loaded: the node can compute
	StorageDiff storage_diff;
	bool operator==(const NodeRecord &) const = default;
};

// How far a node's log of a request is complete, at the stage of the shard it is on. Each number is the last step up to
// which every step from 0 is logged (before_first_step: none is). `shared_through` counts the values that every node of
// the stage logs alike. `partial_sums_through` counts the shard's own partial sums of the handoff, and stays
// before_first_step at a stage without a handoff. Backfilling moves only the first: the partial sums come from
// computing the steps.
struct LogProgress {
	int32_t shared_through = before_first_step, partial_sums_through = before_first_step;
	bool operator==(const LogProgress &) const = default;
};

// What a node says about its lane: its progress on the request named in the same datagram (NamedLaneRecord). A lane is
// where a node computes requests, one at a time. A node has one.
struct LaneRecord {
	int32_t kv_cache_step = no_step;  // the last step in its KV cache (no_step: it has no KV cache)
	// The step it is computing (no_step: none). Progress within the step is not reported. Until its log has the
	// step, the node counts as the producer of the step's values, not as their holder.
	int32_t computing_step = no_step;
	int32_t first_missing_token_step = 0;  // a step: it holds the tokens of all steps before this one
	bool has_request = false;              // it holds the request itself
	// The log at the stage of the shard the node is on. It may be ahead of the KV cache or behind it.
	LogProgress log_progress = {};
	bool operator==(const LaneRecord &) const = default;
};
inline const LaneRecord not_started_record;  // of a node that has not begun the request

// Names a request's log at one stage in a node's storage. The shard and the lane are not part of the name: a node that
// left the stage, or whose lane went to another request and came back, finds the log again.
struct LogId {
	RequestId request;
	int32_t stage = no_stage;
	auto operator<=>(const LogId &) const = default;
};

}  // namespace protocol
