// What the protocol's state is made of (spec/2-decisions/): a request's name, the
// names of its values, the request, what every node is told of its lane (Told, a lattice: joined, never
// overwritten) and what a node tells of itself (Self) and of its work in its lane (LaneRecord).
//
// A value's name fixes its bits: the same name is the same bytes on every node that has it, made there or taken from
// another, so a value is put where it is missing and nowhere else, whoever sent it and whenever it comes. A request's
// values carry its name, so no request takes another's.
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

constexpr int32_t NONE = -2;		// no KV cache
constexpr int32_t EMPTY = -1;		// the empty KV cache, the step before the first
constexpr int32_t no_token = -1;
constexpr uint8_t handoff_round = 254;	// the handoff: a stage before the last ends its step with its parts, the next adds them
constexpr uint8_t head_round = 255;	// the head's: every shard's best token of its rows of the head
constexpr int32_t steps_asked_ahead = 2;	// a node asks for the inputs of so many steps past the one it works from

// A request's name: who asks it, and that one's own count of its requests. Its requester names it, so no two requests
// have one name; their order only breaks a tie (Told::key)
struct RequestId {
	int32_t requester = -1;		// its endpoint (-1: no request)
	uint32_t number = 0;
	auto operator<=>(const RequestId &) const = default;
	explicit operator bool() const { return requester >= 0; }
	std::string str() const;
};

enum class Kind : uint8_t {
	request = 1,	// the request: its prompt and what it asks for
	token,		// Y(i): the token step i gives (no_token: a prompt's chunk before its last gives none); 4 bytes
	handed,		// H(g, i): what stage g hands on after step i, the step's tokens first; of the last stage, the head's input
	part,		// A(q, j, i): shard q's part of all-reduce j of step i, its own bytes first (Part::own)
	sum,		// S(g, j, i): the sum of all-reduce j of step i of stage g (the handoff's: added by stage g + 1)
			// ... and their slices (an all-reduce in slices, Node::sliced): A(q, j, i)/r, slice r of what q's part adds,
			// q's own bytes first if q is of rank r; S(g, j, i)/r, the same slice of the sum, which the adding stage's
			// shard of rank r makes (protocol/base/reduce.h)
	weights,	// W(q, r): range r of shard q's weights, the same bytes in every storage that holds q; of no request
	rows,		// R(g, i): step i's rows of the tables stage g reads, the same bytes in every storage that holds them
	tables,		// T(g, r): range r of the tables stage g reads, the same bytes in every storage that holds them; of no request
};

// Compared as words, for the maps that hold thousands: what tells names apart first, whose they are last (a map's are
// of one request, as a rule)
struct Name {
	Kind kind = Kind::request;
	uint8_t round = 0;	// part, sum: the all-reduce
	int16_t slice = -1;	// part, sum: the slice, by rank (-1: the whole value)
	int32_t at = 0;		// handed, sum, rows, tables: the stage; part, weights: the shard
	int32_t step = 0;	// the step (weights, tables: the range)
	RequestId request;	// whose value it is (weights, tables: none)
	std::strong_ordering operator<=>(const Name &o) const
	{
		return word(0) != o.word(0) ? word(0) <=> o.word(0) : step != o.step ? (uint32_t)step <=> (uint32_t)o.step : word(12) <=> o.word(12);
	}
	bool operator==(const Name &o) const { return word(0) == o.word(0) && step == o.step && word(12) == o.word(12); }
	std::string str() const;	// without its request

private:
	uint64_t word(size_t at_byte) const	// (kind, round, slice, at: the first; the request: the last)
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
// the part or the sum a slice is of (a name of no slice: itself)
inline Name unsliced(Name n)
{
	n.slice = -1;
	return n;
}
inline Name weights_name(int32_t q, int32_t range) { return name_of(RequestId{}, Kind::weights, 0, q, range); }
inline Name rows_name(const RequestId &r, int32_t g, int32_t i) { return name_of(r, Kind::rows, 0, g, i); }
inline Name tables_name(int32_t g, int32_t range) { return name_of(RequestId{}, Kind::tables, 0, g, range); }
// What a storage holds from the start and a node pulls into its own when it is not there, range by range: a shard's
// weights, the tables a stage reads. Of no request, and in no step's recipe: no step waits for it, however long it is on
// its way. The whole of the one a range is of: its range 0 names it
inline bool in_storage(const Name &n) { return n.kind == Kind::weights || n.kind == Kind::tables; }
inline Name whole_of(Name range)
{
	range.step = 0;
	return range;
}
// What a value is wanted for, which is by whom it is wanted and not by its name: the sum a step waits for and the one a
// log is filled with are one value. So who asks says it with each ask (Want::of, Ask::of), and a node's link up sends by
// it (Uplink), a lower class's when nothing of a higher waits. A step waits for it (step): what the step a node
// computes takes and what its next ones do, what it makes for who asked it is made of, the request. Much at once, that
// holds up no step though it come a little later (bulk): the weights of the shard it is on, what its log lacks. Only one
// more copy (spare): the weights of a shard it is not on, a stage's tables
enum class Class : uint8_t { step, bulk, spare };
constexpr size_t classes = 3;

// The request: its name, its prompt and how many tokens it generates
struct Request {
	RequestId id;
	int32_t n_gen = 0, chunk_len = 8;
	std::vector<int32_t> prompt;
	bool operator==(const Request &) const = default;
};

// An admission: the epoch the coordinator put a request into a lane under, and the request. Of a lane's two the greater
// is the later; two coordinators may use one epoch at once, and the requests' names say which stays
struct Admission {
	uint32_t epoch = 0;		// 0: none yet
	RequestId request;
	auto operator<=>(const Admission &) const = default;
};

// What every node is told of its lane, in which it computes one request at a time: one writer a
// field, every node joins what it hears. The admission (the coordinator's); whether the requester has every token and how
// many it has (the requester's). A later admission is taken whole, and what was told of the one before goes: a request
// done stays done here until the lane's next, and none is told of again.
struct Told {
	Admission admission;
	bool done = false;
	int32_t collected = 0;
	const RequestId &request() const { return admission.request; }
	bool live() const { return admission.epoch != 0 && !done; }	// a request in it, not done
	void join(const Told &o)
	{
		if (o.admission != admission) {
			if (o.admission > admission)
				*this = o;
			return;
		}
		done = done || o.done;
		collected = std::max(collected, o.collected);
	}
	bool operator==(const Told &) const = default;
};

// What a node says of a requester: its latest request the node has a row of, and how many of its tokens, one after
// another from the first, the node holds; or, ended, that its requests through this one ended
struct RequestSaid {
	RequestId request;
	uint32_t epoch = 0;
	bool ended = false;
	int32_t tokens = 0;
	bool operator==(const RequestSaid &) const = default;
};

// the nodes in the order of the coordinator's role, the greatest id first: the first that can holds it (TakeOver). Of a
// shard's nodes the one of the lowest id is never spared, so the first is the likeliest of its shard to be
inline int32_t order_of(int32_t x, int32_t N) { return N - 1 - x; }	// node x's place
inline int32_t at_order(int32_t k, int32_t N) { return N - 1 - k; }	// the node in place k

// What a node tells of itself in every datagram, whatever the requests: where it is, what its storage holds, and whom
// it follows
struct Self {
	int32_t shard = -1;		// the shard it is on
	bool loaded = false;		// ... its weights loaded: it computes on it
	bool role = false;		// it holds the coordinator's role
	bool spare = false;		// it can be spared (Node::spare): a node of its shard with a lower id answered that it is on it
	int32_t coordinator = -1;	// the coordinator it heard (itself, holding the role): the first in the order not absent
	uint64_t coordinator_age = 0;	// ... how long ago it last echoed it (ns)
	OffLayout storage;		// what its storage holds of the shards' weights and of the tables, where not as the layout
	bool operator==(const Self &) const = default;
};

// How far a request's log at a stage is put, as a node on a shard of it says: the last step from the first on through
// which every step's values are put to it, those the stage's nodes log alike and the shard's own parts of the handoff
// each counted for itself (EMPTY: not the first's; no parts where the stage's shards make none). A node that filled its
// log of its stage's has the former and none of the latter, which come as it computes the steps; and a node at a step
// has both through it
struct LogTo {
	int32_t shared = EMPTY, parts = EMPTY;
	bool operator==(const LogTo &) const = default;
};

// ... and of its work in its lane, of the request the Told beside it names: how far it is, and what follows of that, what it
// holds (graph.h)
struct LaneRecord {
	int32_t cache = NONE;		// its KV cache: after this step
	// The step it computes (NONE: none), and of it the last all-reduce whose part it made (-1: none yet; at the last stage
	// the head's, head_round, once its part of it is made). How far in the step it is, and no more: a node is taken to
	// hold a step's value once its log has the step (Graph::holds), and until then to be one that makes it
	// (Graph::makes), with which an ask is left and which gives at once what it has of it
	int32_t step = NONE;
	int32_t round = -1;
	bool handed = false;		// ... and what its stage hands on of that step is made (at the last stage: the head's input)
	int32_t tokens = 0;		// the tokens it has, from the first, one after another
	bool prompt = false;		// it has the request
	// the log of the request at the stage of the shard it is on (logged), its parts the shard's: how far it is put, past
	// the KV cache's step or not. Of the stage it is on alone
	LogTo log_to;
	bool operator==(const LaneRecord &) const = default;
};
inline const LaneRecord at_start;	// of a node not told of the lane's admission yet: at the request's start

// A request's log at a stage, in a node's storage: the values the node's steps of that stage took and made. Of the
// request and the stage alone, not of a lane, an admission or a shard: a node that left the stage, or whose request
// was admitted again, finds it all the same
struct LogId {
	RequestId request;
	int32_t stage = -1;
	auto operator<=>(const LogId &) const = default;
};

}	// namespace protocol
