// What the protocol's state is made of (spec/integrated/; docs/protocol.md, "Values"): the names of a request's values,
// an attempt, the request, what every node is told (Told, a lattice: joined, never overwritten) and what a node tells of
// itself (Record).
//
// A value's name fixes its bits: the same name is the same bytes on every node that has it, made there or taken from
// another, so a value is put where it is missing and nowhere else, whoever sent it and whenever it comes.
#pragma once
#include <algorithm>
#include <compare>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace protocol {

constexpr int32_t NONE = -2;		// no KV cache
constexpr int32_t EMPTY = -1;		// the empty KV cache, the step before the first
constexpr int32_t no_token = -1;
constexpr uint8_t handoff_round = 254;	// the handoff: a stage before the last ends its step with its parts, the next adds them
constexpr uint8_t head_round = 255;	// the head's: every shard's best token of its rows of the head

enum class Kind : uint8_t {
	request = 1,	// the request: its prompt and what it asks for
	token,		// Y(i): the token step i gives (no_token: a prompt's chunk before its last gives none); 4 bytes
	handed,		// H(g, i): what stage g hands on after step i, the step's tokens first; of the last stage, the head's input
	part,		// A(q, j, i): shard q's part of all-reduce j of step i, its own bytes first (Part::own)
	sum,		// S(g, j, i): the sum of all-reduce j of step i of stage g (the handoff's: added by stage g + 1)
			// ... and their slices (an all-reduce in slices, Node::sliced): A(q, j, i)/r, slice r of what q's part adds,
			// q's own bytes first if q is of rank r; S(g, j, i)/r, the same slice of the sum, which the adding stage's
			// shard of rank r makes (protocol/reduce.h)
	snapshot,	// X(q, i, by): shard q's KV cache after step i as node `by` packed it (a node's packing is its own)
	weights,	// W(q, r): range r of shard q's weights, the same bytes in every storage that holds q
	rows,		// R(g, i): step i's rows of the tables stage g reads, the same bytes in every storage that holds them
};

struct Name {
	Kind kind = Kind::request;
	uint8_t round = 0;	// part, sum: the all-reduce
	int32_t at = 0;		// handed, sum, rows: the stage; part, snapshot, weights: the shard
	int32_t step = 0;	// the step (weights: the range)
	int32_t by = -1;	// snapshot: the node that packed it
	int16_t slice = -1;	// part, sum: the slice, by rank (-1: the whole value)
	auto operator<=>(const Name &) const = default;
	std::string str() const;
};

inline Name request_name() { return Name{ Kind::request, 0, 0, 0, -1 }; }
inline Name token_name(int32_t i) { return Name{ Kind::token, 0, 0, i, -1 }; }
inline Name handed_name(int32_t g, int32_t i) { return Name{ Kind::handed, 0, g, i, -1 }; }
inline Name part_name(int32_t q, uint8_t j, int32_t i) { return Name{ Kind::part, j, q, i, -1 }; }
inline Name sum_name(int32_t g, uint8_t j, int32_t i) { return Name{ Kind::sum, j, g, i, -1 }; }
inline Name slice_name(Name n, int r)
{
	n.slice = (int16_t)r;
	return n;
}
inline Name snapshot_name(int32_t q, int32_t i, int32_t by) { return Name{ Kind::snapshot, 0, q, i, by }; }
inline Name weights_name(int32_t q, int32_t r) { return Name{ Kind::weights, 0, q, r, -1 }; }
inline Name rows_name(int32_t g, int32_t i) { return Name{ Kind::rows, 0, g, i, -1 }; }

// The attempts of a request: the coordinator starts each, from its start (EMPTY, or a checkpoint's step). Ordered by
// number, then start: one number has one start.
struct Attempt {
	uint32_t number = 0;
	int32_t start = EMPTY;
	auto operator<=>(const Attempt &) const = default;
};

// The request: its number (greater than any before it: one request at a time), who asks it, its prompt and how many
// tokens it generates
struct Request {
	uint32_t id = 0;
	int32_t requester = -1;
	int32_t n_gen = 0, chunk_len = 8;
	std::vector<int32_t> prompt;
	bool operator==(const Request &) const = default;
};

// What every node is told: one writer a field, every node joins what it hears. The request's number, its requester,
// whether it has every token and how many it has (the requester's); the completed checkpoint, the attempt and its low
// watermark (the coordinator's). A greater request is a new one: it is taken whole.
struct Told {
	uint32_t request = 0;		// 0: none
	int32_t requester = -1;
	bool done = false;
	int32_t collected = 0;
	int32_t completed = EMPTY;
	Attempt attempt;
	int32_t watermark = EMPTY;
	void join(const Told &o)
	{
		if (o.request != request) {
			if (o.request > request)
				*this = o;
			return;
		}
		done = done || o.done;
		collected = std::max(collected, o.collected);
		completed = std::max(completed, o.completed);
		if (o.attempt > attempt) {
			attempt = o.attempt;
			watermark = o.watermark;
		} else if (o.attempt == attempt)
			watermark = std::max(watermark, o.watermark);
	}
	bool operator==(const Told &) const = default;
};

// the nodes in the order of a request, fixed by its name: the first that can holds its coordinator's role (TakeOver)
inline uint32_t order_shift(uint32_t request, int32_t N) { return (request * 2654435761u) % (uint32_t)N; }
inline int32_t order_in(uint32_t request, int32_t x, int32_t N)	// node x's place
{
	return (int32_t)(((uint32_t)x + (uint32_t)N - order_shift(request, N)) % (uint32_t)N);
}
inline int32_t at_order(uint32_t request, int32_t k, int32_t N)	// the node in place k
{
	return (int32_t)(((uint32_t)k + order_shift(request, N)) % (uint32_t)N);
}

// What a node tells of itself in every datagram: of the request it is told of, where it is. The spec's variables of a
// node (shard, cache, attempt, role, storage, requestLocations), and what follows from them: what it holds (graph.h).
struct Record {
	uint32_t request = 0;		// the request it is of
	bool role = false;		// it holds the request's coordinator role
	int32_t coordinator = -1;	// the coordinator it heard (itself, holding the role): the first in the order not absent
	uint64_t coordinator_age = 0;	// ... how long ago it last echoed it (ns)
	int32_t shard = -1;		// the shard it is on
	bool loaded = false;		// ... its weights loaded: it computes on it
	Attempt attempt;		// the attempt it follows
	int32_t cache = NONE;		// its KV cache: after this step
	int32_t since = NONE;		// ... taken after this step: it made the values of the steps after
	// the step it computes (NONE: none), and of it the last all-reduce whose part it made (-1: none yet): it holds those
	// parts, and the sums of the all-reduces before
	int32_t step = NONE;
	int32_t round = -1;
	bool spare = false;		// it can be spared (Node::spare): its shard keeps a node of a lower id, a step behind it at most
	int32_t tokens = 0;		// the tokens it has, from the first, one after another
	bool prompt = false;		// it has the request
	std::vector<std::pair<int32_t, int32_t>> stored;	// the request's checkpoints its storage holds: (shard, step)
	bool operator==(const Record &) const = default;
};

// what a node's record says of a request: one of a request before it (one request at a time, in order) is of a node not
// told of it yet, on its shard and at the request's start
inline Record of_request(const Record &r, uint32_t request)
{
	if (r.request >= request)
		return r;
	Record s;
	s.request = request;
	s.shard = r.shard;
	s.loaded = r.loaded;
	return s;
}

}	// namespace protocol
