// The protocol's value types: a request's id, the names of its values, and what a node reports of a request, of itself
// and of its lane (spec: 2-decisions).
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

constexpr int32_t NONE = -2;		// no KV cache; no step
constexpr int32_t EMPTY = -1;		// the empty KV cache: the state before step 0
constexpr int32_t no_token = -1;
// all-reduce number of the handoff: a stage before the last ends its step with partial sums, which the next stage sums
constexpr uint8_t handoff_round = 254;
constexpr uint8_t head_round = 255;	// all-reduce number of the head: an argmax over every shard's rows of the head
constexpr int32_t steps_asked_ahead = 2;	// a node asks for the inputs of this many steps beyond the one it is at

// A request's id: its requester, and a number the requester picked above the highest it had heard for any request and
// above all it used before. So ids are unique, and a requester's later request has the higher number.
struct RequestId {
	int32_t requester = -1;		// its endpoint (-1: no request)
	uint32_t number = 0;
	auto operator<=>(const RequestId &) const = default;
	explicit operator bool() const { return requester >= 0; }
	std::string str() const;
};
// The order in which requests are computed, the same on every node: lower number first, so a new request queues behind
// those the nodes had heard of. Two requesters may pick one number at the same time: the lower requester goes first.
struct ByNumber {
	bool operator()(const RequestId &a, const RequestId &b) const { return a.number != b.number ? a.number < b.number : a.requester < b.requester; }
};

enum class Kind : uint8_t {
	request = 1,	// the request: its prompt and parameters
	token,		// Y(i): the token step i yields, 4 bytes (no_token: a prompt chunk before the last)
	handed,		// H(g, i): stage g's output of step i, tokens first (the last stage's: the head's input)
	part,		// A(q, j, i): shard q's partial sum of all-reduce j of step i, its own bytes first
	sum,		// S(g, j, i): the sum of all-reduce j of step i at stage g (the handoff's: by stage g + 1)
			// Slices, when an all-reduce is exchanged in slices: A(q, j, i)/r is slice r of the added bytes
			// of q's partial sum, after q's own bytes if q has rank r; S(g, j, i)/r is the same slice of
			// the sum, made by the summing stage's shard of rank r (protocol/base/reduce.h).
	weights,	// W(q, r): range r of shard q's weights; identical in every storage that holds q; no request
	rows,		// R(g, i): step i's rows of stage g's tables; identical from every storage that holds them
	tables,		// T(g, r): range r of stage g's tables; identical in every storage that holds them; no request
};

// A value's name. The name determines the bytes: a value is the same on every node that holds it, computed there or
// received, so it is stored wherever it is missing, whoever sent it and whenever it arrives. A request's values carry
// its id, so no request takes another's.
//
// Compared as 8-byte words rather than field by field, because maps hold thousands of names: the word with kind, round,
// slice and at first, the request last (the names in one map mostly share a request).
struct Name {
	Kind kind = Kind::request;
	uint8_t round = 0;	// part, sum: the all-reduce's number
	int16_t slice = -1;	// part, sum: the slice, by rank (-1: the whole value)
	int32_t at = 0;		// handed, sum, rows, tables: the stage; part, weights: the shard
	int32_t step = 0;	// the step (weights, tables: the range)
	RequestId request;	// the request it belongs to (weights, tables: none)
	std::strong_ordering operator<=>(const Name &o) const
	{
		return word(0) != o.word(0) ? word(0) <=> o.word(0) : step != o.step ? (uint32_t)step <=> (uint32_t)o.step : word(12) <=> o.word(12);
	}
	bool operator==(const Name &o) const { return word(0) == o.word(0) && step == o.step && word(12) == o.word(12); }
	std::string str() const;	// without the request

private:
	uint64_t word(size_t at_byte) const	// bytes 0-7: kind, round, slice, at; bytes 12-19: the request
	{
		uint64_t w;
		memcpy(&w, (const char *)this + at_byte, 8);
		return w;
	}
};
static_assert(sizeof(Name) == 20 && sizeof(RequestId) == 8 && std::endian::native == std::endian::little);

inline Name name_of(const RequestId &r, Kind kind, uint8_t round, int32_t at, int32_t step)
{
	Name n;
	n.kind = kind;
	n.round = round;
	n.at = at;
	n.step = step;
	n.request = r;
	return n;
}
inline Name request_name(const RequestId &r) { return name_of(r, Kind::request, 0, 0, 0); }
inline Name token_name(const RequestId &r, int32_t i) { return name_of(r, Kind::token, 0, 0, i); }
inline Name handed_name(const RequestId &r, int32_t g, int32_t i) { return name_of(r, Kind::handed, 0, g, i); }
inline Name part_name(const RequestId &r, int32_t q, uint8_t j, int32_t i) { return name_of(r, Kind::part, j, q, i); }
inline Name sum_name(const RequestId &r, int32_t g, uint8_t j, int32_t i) { return name_of(r, Kind::sum, j, g, i); }
inline Name slice_name(Name n, int rank)
{
	n.slice = (int16_t)rank;
	return n;
}
// The whole value a slice belongs to (a name that is no slice: itself).
inline Name unsliced(Name n)
{
	n.slice = -1;
	return n;
}
inline Name weights_name(int32_t q, int32_t range) { return name_of(RequestId{}, Kind::weights, 0, q, range); }
inline Name rows_name(const RequestId &r, int32_t g, int32_t i) { return name_of(r, Kind::rows, 0, g, i); }
inline Name tables_name(int32_t g, int32_t range) { return name_of(RequestId{}, Kind::tables, 0, g, range); }
// Weights and tables: held by storages from the start, belonging to no request and to no step's recipe (no step waits
// for them); a node whose storage lacks them fetches them range by range. whole_of: the name of the whole object a
// range belongs to, which is its range 0.
inline bool in_storage(const Name &n) { return n.kind == Kind::weights || n.kind == Kind::tables; }
inline Name whole_of(Name range)
{
	range.step = 0;
	return range;
}
// The request itself and its tokens: the request's own, held by its header (Headers) and by no step's memory or log.
inline bool in_header(const Name &n) { return n.kind == Kind::request || n.kind == Kind::token; }
// A part or a sum named whole: its slices are cut from it.
inline bool has_slices(const Name &n) { return n.slice < 0 && (n.kind == Kind::part || n.kind == Kind::sum); }
// The priority class of an ask. It follows from who wants the value, not from its name (the same sum may be awaited by
// a step and backfilled into a log), so every ask carries it (Ask::of), and an uplink sends a lower class only when
// nothing of a higher one is queued.
// step: a step waits for it: an input of the step being computed or of the next ones, an input of a job done for
// another node, the request.
// bulk: large, and holds up no step if it comes a little later: the weights of the shard the node is on, what its log
// lacks.
// spare: only one more copy: the weights of a shard the node is not on, a stage's tables.
enum class Class : uint8_t { step, bulk, spare };
constexpr size_t classes = 3;

struct Request {
	RequestId id;
	int32_t n_gen = 0, chunk_len = 8;
	std::vector<int32_t> prompt;
	bool operator==(const Request &) const = default;
};

// What a datagram reports about one requester: the highest request number known for it (its earlier requests have
// ended), and how many of that request's tokens the sender holds, consecutive from the first (-1: not even the
// request). A requester that has every token reports number + 1, which names no request.
struct RequestSaid {
	RequestId request;
	int32_t tokens = -1;
	bool operator==(const RequestSaid &) const = default;
};

// What a node reports about itself in every datagram, independent of any request.
struct Self {
	int32_t shard = -1;		// the shard it is on (-1: none)
	bool loaded = false;		// the shard's weights are loaded: it can compute
	OffLayout storage;		// how its storage differs from the layout
	bool operator==(const Self &) const = default;
};

// How far a request's log at a stage is complete, as a node on a shard of that stage reports it: the last step through
// which every step from 0 is logged (EMPTY: not even step 0). Counted separately for the values every shard of the
// stage logs alike (shared) and for the shard's own partial sums of the handoff (parts; EMPTY throughout at a stage
// that makes none). Backfilling a log brings the shared values only; the parts come from computing the steps.
struct LogTo {
	int32_t shared = EMPTY, parts = EMPTY;
	bool operator==(const LogTo &) const = default;
};

// What a node reports of its lane's progress on the request named in the same datagram (Section).
struct LaneRecord {
	int32_t cache = NONE;		// the last step its KV cache includes (NONE: no KV cache; EMPTY: the empty one)
	// The step it is computing (NONE: none). Progress within the step is not reported: a node counts as holding a
	// step's value once its log has the step, and until then as the node that will make it, with which an ask can
	// be left and which sends at once what it already has.
	int32_t step = NONE;
	int32_t tokens = 0;		// how many tokens it has, consecutive from the first
	bool prompt = false;		// it has the request
	// How far the request's log is complete at the stage of the shard it is on (the parts are that shard's); it may
	// be ahead of the KV cache's step or behind it.
	LogTo log_to;
	bool operator==(const LaneRecord &) const = default;
};
inline const LaneRecord at_start;	// the record of a node that has not begun the request

// Identifies a request's log at a stage in a node's storage: the values the node's steps at that stage took and made.
// Keyed by request and stage only, not by lane or shard: a node that left the stage, or whose lane went to another
// request and came back, finds the log again.
struct LogId {
	RequestId request;
	int32_t stage = -1;
	auto operator<=>(const LogId &) const = default;
};

}	// namespace protocol
