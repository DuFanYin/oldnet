// What the protocol's state is made of (spec/2-decisions/): a request's name, the
// names of its values, an attempt, the request, what every node is told of a lane (Told, a lattice: joined, never
// overwritten) and what a node tells of itself (Self) and of its work in a lane (LaneRecord).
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
	snapshot,	// X(q, i): shard q's KV cache after step i, packed: the same bytes whichever node of the shard packed them
			// (the steps up to i are the same computation on each), whether one packed them for its storage, at a
			// checkpoint's step, or for a node of its shard that asked, and wherever they are held since
	weights,	// W(q, r): range r of shard q's weights, the same bytes in every storage that holds q; of no request
	rows,		// R(g, i): step i's rows of the tables stage g reads, the same bytes in every storage that holds them
	tables,		// T(g, r): range r of the tables stage g reads, the same bytes in every storage that holds them; of no request
};

// Compared as words, for the maps that hold thousands: what tells names apart first, whose they are last (a map's are
// of one request, as a rule). So a shard's snapshots lie one after another, by step
struct Name {
	Kind kind = Kind::request;
	uint8_t round = 0;	// part, sum: the all-reduce
	int16_t slice = -1;	// part, sum: the slice, by rank (-1: the whole value)
	int32_t at = 0;		// handed, sum, rows, tables: the stage; part, snapshot, weights: the shard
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
inline Name snapshot_name(const RequestId &r, int32_t q, int32_t i) { return name_of(r, Kind::snapshot, 0, q, i); }
inline Name weights_name(int32_t q, int32_t range) { return name_of(RequestId{}, Kind::weights, 0, q, range); }
inline Name rows_name(const RequestId &r, int32_t g, int32_t i) { return name_of(r, Kind::rows, 0, g, i); }
inline Name tables_name(int32_t g, int32_t range) { return name_of(RequestId{}, Kind::tables, 0, g, range); }
// What a storage holds from the start and a node pulls into its own when it is not there, range by range: a shard's
// weights, the tables a stage reads. Of no request. The whole of the one a range is of: its range 0 names it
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
// holds up no step though it come a little later (bulk): the weights of the shard it is on, what its log lacks, a
// snapshot. Only one more copy (spare): the weights of a shard it is not on, a stage's tables
enum class Class : uint8_t { step, bulk, spare };
constexpr size_t classes = 3;

// The attempts of a request: the coordinator starts each, from its start (EMPTY, or a checkpoint's step). Ordered by
// number, then start: two coordinators at once may each start the attempt of a number, from another start, and every
// node follows the greater of the two.
struct Attempt {
	uint32_t number = 0;
	int32_t start = EMPTY;
	auto operator<=>(const Attempt &) const = default;
};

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

// What every node is told of a lane, which holds one request at a time (Settings::requests_at_once lanes): one writer a
// field, every node joins what it hears. The admission (the coordinator's); whether the requester has every token and how
// many it has (the requester's); the completed checkpoint, the one being completed, the attempt and its low watermark (the
// coordinator's). A later admission is taken whole, and what was told of the one before goes: a request done stays done
// here until the lane's next, and none is told of again.
struct Told {
	Admission admission;
	bool done = false;
	int32_t collected = 0;
	int32_t completed = EMPTY;
	// The checkpoint being completed: the one every shard's storage held when the coordinator chose it, and which the
	// nodes that keep copies off the shards copy (node_copies.cpp); the same until it is completed, so that a copy that
	// takes longer than the steps between two checkpoints is still made. None, or the completed one: none being completed
	int32_t completing = EMPTY;
	Attempt attempt;
	int32_t watermark = EMPTY;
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
		completed = std::max(completed, o.completed);
		completing = std::max(completing, o.completing);
		if (o.attempt > attempt) {
			attempt = o.attempt;
			watermark = o.watermark;
		} else if (o.attempt == attempt)
			watermark = std::max(watermark, o.watermark);
	}
	bool operator==(const Told &) const = default;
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

// The values a node made on a shard and holds still, of a KV cache it has let go of since (it left the shard, took the
// coordinator's role, or took another KV cache): of the steps after `since` up to `upto`
struct Made {
	int32_t shard = -1, since = NONE, upto = NONE;
	bool operator==(const Made &) const = default;
};
// A node holds of a step what one stage makes of it, so of the stretches it made with KV caches it let go of
// (LaneRecord::made, the latest first) no two have a step: one made later takes its steps from those before it
// (made_then). The one that has step i (none: it made the step with no such KV cache, or holds its values no more).
// What a node holds of what it made before is asked here, by the node as it keeps its values and by whoever reads its
// record alike
inline const Made *made_with(const std::vector<Made> &made, int32_t i)
{
	for (const Made &m : made)
		if (i > m.since && i <= m.upto)
			return &m;
	return nullptr;
}
// ... and a stretch made later, put first: what is left of each before it, outside its steps (the steps of one on both
// sides of it: two stretches)
inline void made_then(std::vector<Made> &made, const Made &later)
{
	std::vector<Made> out{ later };
	for (const Made &m : made) {
		if (m.since < std::min(m.upto, later.since))
			out.push_back(Made{ m.shard, m.since, std::min(m.upto, later.since) });
		if (std::max(m.since, later.upto) < m.upto)
			out.push_back(Made{ m.shard, std::max(m.since, later.upto), m.upto });
	}
	made = std::move(out);
}

// How far a request's log at a stage is put, as a node on a shard of it says: the last step from the first on through
// which every step's values are put to it, those the stage's nodes log alike and the shard's own parts of the handoff
// each counted for itself (EMPTY: not the first's; no parts where the stage's shards make none). A node that filled its
// log of its stage's has the former and none of the latter, which come as it computes the steps; and a node at a step
// has both through it
struct LogTo {
	int32_t shared = EMPTY, parts = EMPTY;
	bool operator==(const LogTo &) const = default;
};

// ... and of its work in a lane, of the request the Told beside it names: the spec's variables of a node for one request
// (cache, attempt, storage, requestLocations), and what follows from them: what it holds (graph.h)
struct LaneRecord {
	Attempt attempt;		// the attempt it follows
	int32_t cache = NONE;		// its KV cache: after this step
	int32_t since = NONE;		// ... taken after this step: it made the values of the steps after
	// ... and what it made in the attempt before it let go of a KV cache (ValuesFollowing: the values stay with the
	// node), the latest first (of how many: made_most, datagram.h)
	std::vector<Made> made;
	// the step it computes (NONE: none), and of it the last all-reduce whose part it made (-1: none yet; at the last stage
	// the head's, head_round, once its part of it is made): it holds those parts, and the sums of the all-reduces before
	int32_t step = NONE;
	int32_t round = -1;
	bool handed = false;		// ... and what its stage hands on of that step is made (at the last stage: the head's input):
					// it holds it, and the sum of every all-reduce of its stage
	int32_t tokens = 0;		// the tokens it has, from the first, one after another
	bool prompt = false;		// it has the request
	// the log of the request at the stage of the shard it is on (logged), its parts the shard's: how far it is put, past
	// the KV cache's step or not. Of the stage it is on alone
	LogTo log_to;
	// It is stuck, in the attempt it follows: of what its computation waits for something is gone, by the answers of
	// every node it believes that could give it (each said after it began to ask, in this attempt: it holds it not,
	// and is not to make it). Its own to say: no one works it out of its record
	bool stuck = false;
	// the request's checkpoints its storage holds: (shard, step). A step whole or not at all: who reads it takes a
	// shard it does not name as not stored. A step's are together, its shards ascending (Node::make_record; of how
	// many: stored_most, datagram.h)
	std::vector<std::pair<int32_t, int32_t>> stored;
	// the snapshot of its shard it holds whole in its memory, the latest: after this step (NONE: none). Packed of its
	// own KV cache or taken of another node, it gives it to who asks all the same
	int32_t packed = NONE;
	bool operator==(const LaneRecord &) const = default;
};
inline const LaneRecord at_start;	// of a node not told of a lane's admission yet: at the request's start

// A checkpoint in a node's storage, which outlives its process: of a lane's admission (a process that starts again knows
// by it whether the request is over: Node::retain), of a shard after a step
struct CheckpointId {
	int32_t lane = -1;
	Admission admission;
	int32_t shard = -1, step = -1;
	auto operator<=>(const CheckpointId &) const = default;
};

// A request's log at a stage, in a node's storage: the values the node's steps of that stage took and made. Of the
// request and the stage alone, not of a lane, an admission or a shard: a node that left the stage, or whose request
// was admitted again, finds it all the same
struct LogId {
	RequestId request;
	int32_t stage = -1;
	auto operator<=>(const LogId &) const = default;
};

}	// namespace protocol
