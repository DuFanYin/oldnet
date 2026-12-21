// The messages of the protocol: ten kinds on the 64-byte header of protocol/wire.h. Every message about a
// request carries it (request_id) and the sender's attempt of it (attempt): a node that sees a greater attempt
// than its own takes it.
//
// A value has a name: what it is, where it is made, at which step. The same name is the same
// bits whoever computed it and in whichever attempt, so a value is taken from anyone who has it.
#pragma once
#include <algorithm>
#include <compare>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <utility>
#include <vector>

#include "protocol/reduce.h"
#include "protocol/wire.h"

namespace protocol {

// What a message about a request says of the request, from a node: which request, the sender's attempt of it, and how
// long ago the sender heard of a coordinator of it (seconds, rounded up: the age a node passes on,
// RequestCoordinators::age). Of no request, all 0.
struct RequestTag {
	uint32_t request_id = 0;
	uint64_t attempt = 0;
	uint16_t coordinator_age = 0;
};

enum class MsgKind : uint16_t {		// MsgHeader::type
	request = 100,	// a coordinator (or a node of stage 0, in answer) -> a node of stage 0: the
				// request's prompt, how many tokens to generate, the chunk length, and
				// the tokens the coordinator has (Request: pack_request)
	value,		// a value, pushed or in answer: its name in the header (ValueHeader), its bytes; one
				// larger than a datagram in pieces (part: pieces.h), each with the same header
	pull,			// values wanted, by name, and of each what (PullMsg); aux = 1 + the
				// milliseconds the sender has waited for them (0: not said)
	record,		// a node's record (RecordMsg), or the anti-entropy's (RecordsOfMsg, VersionsMsg,
				// DigestMsg); flags say why it is told (REC_*)
	poll,			// a coordinator -> every node, every poll period (PollMsg)
	assign,		// a coordinator -> a node: load shard `to`; attempt = the version of the node's record
				// the coordinator saw (an assignment is of no request: the field holds the 64-bit
				// version); data: per request, the node that stays on the shard it leaves and how
				// far that node's record said it is (AssignMsg)
	kv_cache_ask,		// a node -> the nodes of its own shard: send me the KV cache; step = the last step
				// of the KV cache it has (no_step: none): only one farther on is of use
	kv_cache,		// the KV cache, v_kv_cache Z(q, i): its name in the header as a value's (BulkHeader), in
				// pieces when larger than a datagram, as MsgKind::checkpoint. Data: a Snapshot (pack_snapshot).
				// With no data: it is in flight, aux = 1 + the milliseconds until it will have left the
				// sender's link up
	relay,		// pass the message inside on to node pos (the header and data of it); aux, aux2: where
				// the coordinator is whose message it carries, the network's (relay.h, relayed_from)
	checkpoint,		// a checkpoint: shard `to`'s KV cache after step `step`, pushed to the nodes that
				// store the shard by the layout and are not on it, or in answer to a pull of
				// v_checkpoint; its name in the header as a value's (BulkHeader), and like a value in
				// pieces when larger than a datagram (part: pieces.h). Data: a Snapshot (pack_snapshot)
	shard,			// a range of a shard's weights, v_shard W(q, r), in answer to a pull of it (of no request):
				// its name in the header as a value's (BulkHeader), in pieces as a checkpoint's. With no
				// data: not given here (NotGiven)
	rows_ask,		// a node -> a node that holds the tables stage g reads (Layout::holds_tables): the rows of
				// step i of request `request_id`, v_rows W(g, i), and the tokens they are of (RowsAsk)
	rows,			// the rows, in answer: their name in the header as a value's (BulkHeader), in pieces as the
				// request itself. With no data: not given here (NotGiven)
};

// a message kind's name, as reports say it ("?": not a kind)
constexpr std::string_view msg_kind_name(uint16_t k)
{
	constexpr std::string_view names[] = { "request", "value", "pull", "record", "poll", "assign", "kv_cache_ask", "kv_cache",
					       "relay", "checkpoint", "shard", "rows_ask", "rows" };
	const unsigned i = (unsigned)k - std::to_underlying(MsgKind::request);
	return i < std::size(names) ? names[i] : "?";
}

enum ValueKind : uint8_t {
	v_token = 1,	// Y(i): the token step i gives (no data: the step gives none, a prompt's chunk
			// before its last); at = 0. aux2 in the header: 1 when the sender knows the last
			// stage to have done the step in the message's attempt
	v_hidden,	// H(g, i): what stage g hands on after step i; at = g. Data: int32 the prompt's
			// steps, int32 the last step, int32 x T the step's tokens, then the bytes;
			// final_flag and again_flag in flags. With several shards a stage, the hidden state's
			// parts besides the last layer's experts (their sum the next stage adds: handoff_allreduce),
			// made before them. Of the last stage (g = G - 1), the head's input of a step whose
			// head runs (its last position, mixed and normed), made before the head's all-reduce:
			// every other stage's nodes take it from their stage's partner, for their rows of the head
	v_partial,		// A(q, j, i): shard q's partial sum at all-reduce j of step i; at = q. Its own bytes
			// first, which the sum takes as they are, in rank order, then what is added (Node::partial_out).
			// At the head's all-reduce (head_allreduce): the best token of q's rows of the head and its
			// logit (8 bytes), to q's stage's partner (Layout::head_from), which puts its own first.
			// In slices (AllreduceForms): A(q, j, i, s), slice s of it, to the nodes of the stage's
			// shard of rank s, which give the stage that slice of the sum (v_sum). At the handoff
			// (handoff_allreduce) the next stage's shards add them, in place of q's stage's
	v_request,		// the request itself (pulled by a node that lacks it: any node may become its coordinator)
	v_sum,		// S(g, j, i): the sum of stage g's partial sums at all-reduce j of step i: their own bytes in
			// rank order, then the rest added in rank order; at = g (the handoff's: made and taken by
			// stage g + 1, ValueRoles::adding_stage). It stands for each of the
			// partial sums: a node that has the sum gives it when a partial sum is pulled. Of partial
			// sums in slices, S(g, j, i, s): slice s of the sum, which the nodes of the stage's shard
			// of rank s make and the whole stage takes (the sum is the P slices' own bytes one after
			// another, then the rest of each); it stands for slice s of each partial sum
	v_checkpoint,		// X(q, i): shard q's checkpoint after step i; at = q. It comes as a MsgKind::checkpoint,
			// pushed or pulled, its pieces of one node's copy (Snapshot: how a KV cache is packed is the
			// compute side's, and may differ from node to node)
	v_kv_cache,	// Z(q, i): a node of shard q's KV cache after step i, given to a node of q that asked for
			// one (KV cache transfer); at = q. It comes as a MsgKind::kv_cache, its pieces of one node's copy, as a
			// checkpoint's; what is missing of them is pulled by name
	v_shard,	// W(q, r): range r of shard q's weights (Link::shard_range_bytes), as the storages that hold the
			// shard hold it, the same bytes on every one; at = q, step = r. Of no request: it comes as a
			// MsgKind::shard
	v_rows,		// W(g, i): a request's step i's rows of the tables stage g reads (model/tables.h), as stored, each
			// table's in the order of the step's tokens; at = g, step = i. Read of the storage of a node that
			// holds the tables for one that does not (MsgKind::rows_ask, MsgKind::rows)
};

// The head's all-reduce: every shard holds rows of the head (model/model.h: head_rows of the S shards). The last
// stage's shard of rank k is the partner of the stages g with g mod P = k: it gives them the head's input, and each
// of their shards gives it its best; it puts them after its own, and the last stage sums its shards' (the best
// taken: the highest logit, of equals the lowest token). A stage's own all-reduces are numbered from 0 in the step's
// order, below both reserved numbers (model/step/stage_plan.h: Subgraph::ar_number)
constexpr uint8_t head_allreduce = 255;
// The handoff: with several shards a stage, a stage before the last ends its step at its last layer's experts, whose
// partial sums the next stage adds (in rank order, as any all-reduce's), as the first all-reduce of its step of the same
// number; the stage hands on the rest of the hidden state besides (v_hidden), and the next stage puts the two together
// (model/step/stage_plan.h: StagePlan::handoff)
constexpr uint8_t handoff_allreduce = 254;

// slice: of a partial sum or a sum in slices, 1 + the slice's number (0: the whole value; every other kind)
struct ValueName {
	uint8_t kind = 0, allreduce = 0;
	int32_t at = 0, step = 0;
	uint8_t slice = 0;
	auto operator<=>(const ValueName &) const = default;
};

// a number for a name: where the one order of nodes to ask for it starts (protocol/order.h's order_start)
inline uint64_t name_key(const ValueName &n)
{
	return ((((uint64_t)n.kind * 257 + n.allreduce) * 257 + n.slice) << 40) ^ ((uint64_t)(uint32_t)n.at << 20) ^ (uint64_t)(uint32_t)n.step;
}

// header fields of a value: flags = kind (0xf) | all-reduce << 4 (0xff0) | again_flag | final_flag | in_turn_flag; to = at, the
// name's slice in its top byte (at < 2^24, the slice under 128: P is far less); step. final_flag: the step's head runs (StepJob::final); again_flag: the request's
// next step is of as many tokens (StepJob::again). Stage 0 knows both from the request, the other stages from their
// input. in_turn_flag: the first piece of a value sent to several nodes in turn (Pushing::send_in_turn); aux =
// 1 + the milliseconds until all of it to this node (the rest, and its parity) will have left the sender's link
// up. 0x4000 is heard_flag in every message sent to one endpoint (below), a value too.
constexpr uint16_t final_flag = 0x8000;
constexpr uint16_t again_flag = 0x2000;
constexpr uint16_t in_turn_flag = 0x1000;

// Any message's flags, besides its own: the sender heard the receiver directly within the last two poll
// periods (relay.h). Set where a message leaves for one endpoint (Transport::to, Coordinator::send) and taken
// off where it arrives, before anything else looks at flags; a value's pieces sent to one node have it too
// (Transport::send_run).
constexpr uint16_t heard_flag = 0x4000;
static_assert(((final_flag | again_flag | in_turn_flag | heard_flag) & 0xfff) == 0 && (final_flag & again_flag) == 0 && ((final_flag | again_flag) & in_turn_flag) == 0 &&
		      ((final_flag | again_flag | in_turn_flag) & heard_flag) == 0,
	      "a value's flags and HEARD: one bit each");
inline void set_heard(MsgHeader &h, bool heard)
{
	h.flags = (uint16_t)((h.flags & ~heard_flag) | (heard ? heard_flag : 0));
}
// whether the sender said it heard the receiver, taken off the flags (where a message arrives)
inline bool take_heard(MsgHeader &h)
{
	const bool heard = (h.flags & heard_flag) != 0;
	h.flags &= (uint16_t)~heard_flag;
	return heard;
}

// A value's header besides its name: of the step that makes it, the position of the step's first token (pos), its
// tokens (T), final_flag and again_flag (above). What a step makes has them (Value: a stage's input, a partial sum, a sum); a
// token, the request, a checkpoint and a KV cache none (0, false).
struct ValueStep {
	int32_t pos = 0, T = 0;
	bool final = false, again = false;
	bool operator==(const ValueStep &) const = default;
};

// In a "no" (rec_no), a name's kind with this bit: the node that answers makes such values and its
// KV cache is beyond the point where it made this one. It says so itself: by the step alone the
// node that pulls cannot tell (within a step a node is beyond the all-reduces that have their sum).
constexpr uint8_t name_beyond = 0x80;
// ... it has the value, asked about (PullMode::ask) and too large to go in answer to a question: the node that
// asked pulls its pieces from one node that has it (PullMode::all, PullMode::these)
constexpr uint8_t name_have = 0x40;
// ... it has the value and it is in flight to the node that pulled it: it has not left this node's link yet
constexpr uint8_t name_in_flight = 0x20;
static_assert(((name_beyond | name_have | name_in_flight) & 0x1f) == 0, "a name's kind and an answer's bits apart");

// A value pulled (MsgKind::pull), and what of it. A question (PullMode::ask): the node that pulls has none of it; a value of
// one datagram is given, a larger one said to be here (name_have) or in flight (name_in_flight), the record
// otherwise. Its pieces (PullMode::all, PullMode::these: those whose bits are set in `pieces`, one bit a piece from the
// lowest bit of the first byte), given by the node pulled from unless in flight from it (name_in_flight). Asked only
// to say (PullMode::say): never the value, the record with the name's bits (name_have when it has it, whatever its size):
// a value is asked for from one node at a time, the others asked only whether they have it.
enum class PullMode : uint16_t {
	ask = 0,
	all,
	these,
	say,
};

// why a record is told (MsgKind::record's flags)
constexpr uint16_t rec_told = 0;	// told: to the neighbours on news of it (OwnRecord::news), to a node that asked
					// (rec_ask) or became ready
constexpr uint16_t poll_done = 1;	// in a poll: the coordinator has every token of its request (docs/protocol.md)
constexpr uint16_t poll_forward = 2;	// ... pass it on to the nodes of your shard (to its representative: Coordinator::poll)
constexpr uint16_t poll_forwarded = 4;	// ... passed on by a node of the shard (Node::forward_poll): not answered
constexpr uint16_t rec_poll = 1;	// a coordinator's poll answered: step = the poll's number
constexpr uint16_t rec_no = 2;		// values pulled that it does not give now (RecordMsg)
constexpr uint16_t rec_refuse = 3;	// an assignment not taken: to = the shard it named
constexpr uint16_t rec_of = 4;		// not a record: other nodes' records passed on (RecordsOfMsg)
constexpr uint16_t rec_versions = 5;	// not a record: the versions of the records the sender has (VersionsMsg)
constexpr uint16_t rec_versions2 = 6;	// the same, in answer to rec_versions: not answered again
constexpr uint16_t rec_digest = 7;	// not a record: a digest of the versions the sender has, uint64 by group of
					// digest_group nodes
constexpr uint16_t rec_ready = 8;	// told when the node became ready on its shard: each node told answers
					// with its record (rec_told), and the records it has of the nodes on the
					// sender's neighbouring shards (rec_of)
constexpr uint16_t rec_ask = 9;		// not a record: the receiver's record asked for (no data), answered with it
					// (rec_told) the way it came
constexpr int digest_group = 32;
// which of MsgKind::record's messages it is (its why: RecordMsg, RecordsOfMsg, VersionsMsg, DigestMsg), as a message's kind
// tells the rest
inline uint16_t why_of(const MsgHeader &h)
{
	return (uint16_t)(h.flags & ~heard_flag);
}

// The anti-entropy's data (directory.h). A rec_of's: other nodes' records as the sender has them, int32 how many, then
// 20 bytes each: int32 the node, int32 its shard, uint32 ready, uint64 the version. Read as far as the data goes.
struct RecordOf {
	int32_t node = -1, shard = -1;
	bool ready = false;
	uint64_t version = 0;
	bool operator==(const RecordOf &) const = default;
};
inline size_t records_of_room(int datagram_max)	// how many go in a datagram
{
	return datagram_max < 4 ? 0 : (size_t)(datagram_max - 4) / 20;
}
// A rec_versions's (rec_versions2's): int32 how many groups, then each: int32 the group, then uint64 a version by node of
// it, of the N nodes. False: a group that is none, or fewer versions than said.
struct GroupVersions {
	int32_t group = 0;
	std::vector<uint64_t> versions;
	bool operator==(const GroupVersions &) const = default;
};

constexpr int32_t no_step = INT32_MIN;

// Where the coordinator is whose message a MsgKind::relay carries, as the network of the node that passes it on learnt it (relay.h,
// relayed_from): the network's, which the protocol leaves alone. A runtime's: a port (aux; 0: none) and an IPv4
// address (aux2); the simulation's: port 1 when the network knows the coordinator's place, 0 not.
struct NetworkAddress {
	int32_t port = 0;
	uint32_t ipv4 = 0;
	bool operator==(const NetworkAddress &) const = default;
};

// A request's attempt: how many times it was started (from 1), and the step it starts from this
// time (its start: -1 is the empty KV cache; a checkpoint's step otherwise). Attempts are ordered as
// numbers: by the count, then by the start, so two coordinators that recompute at the same time from
// different steps agree on the greater.
inline uint64_t make_attempt(uint64_t count, int32_t start) { return count << 32 | (uint32_t)(start + 1); }
inline uint64_t attempt_count(uint64_t r) { return r >> 32; }
inline int32_t attempt_start(uint64_t r) { return (int32_t)(uint32_t)r - 1; }	// a request's last step done, of a node without its KV cache
constexpr int32_t no_token = -1;

// A token's data (v_token): the token, int32; none when the step gives none (no_token)
inline std::vector<char> pack_token(int32_t tok)
{
	std::vector<char> d;
	if (tok != no_token) {
		d.resize(4);
		memcpy(d.data(), &tok, 4);
	}
	return d;
}
inline int32_t token_in(const std::vector<char> &d)
{
	int32_t tok = no_token;
	if (d.size() >= 4)
		memcpy(&tok, d.data(), 4);
	return tok;
}
// A stage's input's data (v_hidden): int32 the prompt's steps (M), int32 the last step, int32 x T the step's tokens (T:
// the header's, value_header), then the bytes; what comes before the bytes, of T tokens (hidden_header_bytes)
inline size_t hidden_header_bytes(int32_t T)
{
	return 8 + (size_t)(T > 0 ? T : 0) * 4;
}
std::vector<char> pack_hidden(int32_t M, int32_t last, const std::vector<int32_t> &tokens, const std::vector<char> &bytes);
bool hidden_shape(const std::vector<char> &d, int32_t &M, int32_t &last);	// false: too short
// its T tokens and, unless bytes is null, its bytes; false, nothing set: too short
bool hidden_of(const std::vector<char> &d, int32_t T, std::vector<int32_t> &tokens, std::vector<char> *bytes);

// a request's part of a record
struct RequestStatus {
	uint32_t request_id = 0;
	uint64_t attempt = 0;
	int32_t done = no_step;	// the last step done (-1: the empty KV cache)
	bool can_progress = false;		// it can progress: its KV cache's next step is not at a lost value, or with no KV cache it
					// can have the attempt's start (Recompute: none of its shard's nodes can)
	bool has_input = false;		// it holds the input of its next step, done + 1 (Recompute: ShardSummary::must_make)
	int32_t tokens = 0;		// the generated tokens it holds, in order from the first: its coordinator's polls carry
					// it those after (PollData::tokens)
	bool over = false;		// the request is over at the node (its coordinator had every token: Drop), nothing else
					// said: told on, so that the nodes its coordinator did not reach learn it too
	std::vector<int32_t> retained_stages = {};	// the stages it made values of the request on that it keeps (but the
					// head's), in order: of a shard it left too, until retention lets them go
					// (Retain). A node waiting for a value asks those that keep its stage's
					// (locations, request/locations.h)
	bool catching = false;		// it is catching up and has not caught up (CatchingUp, request_delivery.h): the
					// tensor-parallel groups put another node of its shard in its place
	bool operator==(const RequestStatus &) const = default;
};

// a checkpoint a node holds (Locations)
struct CheckpointEntry {
	uint32_t request_id = 0;
	int32_t shard = -1, step = -1;
	bool written = true;	// its storage has written it: it outlives the process, and counts for the completed checkpoint
	bool operator==(const CheckpointEntry &) const = default;
};

// What a node has of another node, told to a coordinator whose poll asked of it (Settings::ask_neighbours): when it
// last heard from it, directly or through others, and the other's record as far as its directory has it, with
// its part of the polled request as last told
struct NeighbourReport {
	int32_t node = -1;
	int32_t ago_ms = -1;		// how long ago it last heard from it (-1: never)
	int32_t shard = -1;
	bool ready = false;
	uint64_t version = 0;
	uint32_t counter = 0;
	bool has_said = false;		// it was told the polled request's part of the record
	RequestStatus said;
	bool operator==(const NeighbourReport &) const = default;
};

struct NodeRecord {
	int32_t shard = -1;
	bool ready = false;
	uint64_t version = 0;		// incarnation << 32 | changes of shard or readiness
	uint32_t counter = 0;		// of the records this node told: an older one is not taken
	std::vector<int32_t> stores;	// told to coordinators only
	std::vector<CheckpointEntry> checkpoints;	// told to coordinators only
	std::vector<RequestStatus> requests;
	std::vector<NeighbourReport> heard;	// told to coordinators only: of the nodes its poll asked of
	bool operator==(const NodeRecord &) const = default;
};

// A request: what its requester asks, which it sends every node, and the tokens generated so far that the sender has
struct Request {
	uint64_t key = 0;		// when the requester began the request, by its clock; with the
					// request's number, the order every node takes requests in (prompt_admission.cpp)
	int32_t requester = -1;		// its endpoint (Layout::is_requester): the coordinator hands it the tokens
	int32_t n_gen = 0, chunk_len = 64;
	std::vector<int32_t> prompt, tokens;
	bool operator==(const Request &) const = default;
};

// a value a pull wants (PullMsg), and what of it (PullMode; question: a name alone, PullMode::ask)
struct PullItem {
	ValueName name;
	PullMode how = PullMode::ask;
	uint16_t count = 0;		// PullMode::these: the value's pieces
	uint16_t first = 0;		// ... the first piece its bitmap is of (a window of a large one: a few bytes)
	std::vector<uint8_t> pieces;	// ... the bitmap of those wanted, from `first` on
	bool wants(int i) const
	{
		if (how != PullMode::these)
			return true;
		const int k = i - first;
		return k >= 0 && i < count && k / 8 < (int)pieces.size() && (pieces[k / 8] >> (k % 8) & 1);
	}
	bool operator==(const PullItem &) const = default;
};
// A poll's data (PollMsg)
// A poll carries at most this many tokens (512 bytes): a node that lacks more has the rest in the polls after
constexpr size_t poll_tokens_most = 128;
// A poll asks of at most this many nodes (PollData::about), and the record that answers it tells of as many
// (NodeRecord::heard)
constexpr size_t about_most = 64;
// A poll tells at most this many locations (PollData::locations): the node pulls from one at a time
constexpr size_t locations_most = 8;
struct PollData {
	int32_t place = -1;
	int32_t tokens_from = 0;
	std::vector<int32_t> tokens;
	std::vector<int> about;
	std::vector<int> locations;	// of the checkpoint of the node's shard the attempt starts from
	bool operator==(const PollData &) const = default;
};
inline PullItem question(const ValueName &n)
{
	PullItem w;
	w.name = n;
	return w;
}
std::vector<char> pack_request(const Request &r);
bool unpack_request(const std::vector<char> &d, Request &r);
// In an assignment, by request: the node that stays on the shard the assigned node leaves, and
// how far that node's KV cache is as its record said (its attempt, the last step it has done).
struct NodeProgress {
	uint32_t request_id = 0;
	int32_t node = -1;
	uint64_t attempt = 0;
	int32_t done = no_step;
	bool operator==(const NodeProgress &) const = default;
};
// A KV cache (a checkpoint, a snapshot): what a request's KV cache after a step is made of, the KV cache alone: int32 the
// prompt's steps, int32 the last step, int32 the position after the step; then the compute side's blob.
struct Snapshot {
	int32_t M = -1, last = -1, n_past = 0;
	std::vector<char> blob;		// the compute side's
	bool operator==(const Snapshot &) const = default;
};
std::vector<char> pack_snapshot(const Snapshot &s);
bool unpack_snapshot(const std::vector<char> &d, Snapshot &s);
bool snapshot_whole(const std::vector<char> &d);	// its header is there (not the KV cache's bytes)
std::vector<char> pack_inner(const Msg &m);	// MsgKind::relay's data: the header (bytes set) and the data
bool unpack_inner(const std::vector<char> &d, Msg &m);

// ---- One type a kind of message: what a message of its kind says beyond the header's own fields (wire.h). encode
// writes it into a message and decode reads it out, both by the one list of its fields (msg.cpp: wire), which also
// gives the least bytes each thing takes, so that a count in the data is checked before anything is made of it; a
// message read back is equal (==) to the one written. They alone read or write the header's fields whose
// meaning depends on the kind (aux, aux2, pos, to, step, flags, T). What a message does not say is the header's as
// made (make_msg); heard_flag is left as it is. A duration is whole milliseconds, -1 when not said; on the wire 1 + it, at
// most INT32_MAX, 0 when not said. Of the kinds whose data passes untouched the type is of the header alone.

// MsgKind::value's header: the value's name; of what a step makes (a stage's input, a partial sum, a sum), the step's
// position, tokens, final_flag and again_flag (ValueStep). aux: of a partial sum or a sum of the step the sender is computing,
// how many of that step's all-reduces have their sum at the sender, in the order it passes them (ValueRoles::
// allreduce_position: the handoff it takes first; 0 otherwise); of the first piece of a value sent to
// several nodes in turn (in_turn_flag: Pushing::send_in_turn), the milliseconds until all of it to this node (the rest,
// and its parity) will have left the sender's link up. aux2: of a token, whether the last stage is known to have done
// its step in the message's attempt; of any other value, the last stage's step in this attempt as the sender knows it.
struct ValueHeader {
	ValueName name;
	ValueStep step;
	int allreduces_done = 0;
	int64_t in_turn_ms = -1;	// -1: not sent in turn
	bool made_in_attempt = false;	// a token's
	int32_t last_stage_step = -1;	// any other value's (-1: not said)
	bool operator==(const ValueHeader &) const = default;
};
void encode(MsgHeader &h, const ValueHeader &v);
ValueHeader value_header(const MsgHeader &h);
// a token's header, of step `step`, the last stage not said to have done it in the message's attempt
inline ValueHeader token_header(int32_t step)
{
	ValueHeader v;
	v.name = ValueName{ v_token, 0, 0, step };
	return v;
}
// MsgKind::checkpoint's and MsgKind::kv_cache's header: the checkpoint's or the KV cache's name (v_checkpoint X(q, i), v_kv_cache
// Z(q, i)); of a MsgKind::kv_cache without data, the milliseconds until the KV cache said to be in flight will have left the
// sender's link up (aux)
struct BulkHeader {
	ValueName name;
	int64_t in_flight_ms = -1;	// -1: not said
	bool operator==(const BulkHeader &) const = default;
};
void encode(MsgHeader &h, const BulkHeader &b);
BulkHeader bulk_header(const MsgHeader &h);
// the name a message of a value, a checkpoint or a KV cache carries (value_header's, bulk_header's), for what
// takes all three alike (a value coming in pieces, the link up)
ValueName name_of(const MsgHeader &h);

// MsgKind::pull: the values wanted, by name, and of each what (PullItem); how long the sender has waited for them (aux).
// Data: int32 how many, then each: uint8 the kind, uint8 the all-reduce, uint8 how (PullMode), uint8 the slice, int32
// at, int32 step, and for PullMode::these uint16 the value's pieces, uint16 the first its bitmap is of, uint16 the bitmap's
// bytes and the bitmap, a bit a piece from that one on.
struct PullMsg {
	int64_t waited_ms = -1;	// -1: not said
	std::vector<PullItem> items;
	bool operator==(const PullMsg &) const = default;
};
void encode(Msg &m, const PullMsg &p);
bool decode(const Msg &m, PullMsg &p);
// the questions (PullMode::ask, PullMode::say: 12 bytes each) a pull of one datagram holds, of max bytes of data
constexpr size_t pull_questions_most(size_t max)
{
	return (max - sizeof(int32_t)) / 12;
}
// the pieces a PullMode::these item may want from its first, at most: its bitmap, eight a byte, in a pull of max bytes
// of data alone (IncomingValue::want, ask). The rest are wanted at a later pull
constexpr size_t these_span_most(size_t max)
{
	return (max - sizeof(int32_t) - 12 - 6) * 8;
}
// p's items in as many pulls as their data needs, in order, each of max bytes of data at most and with p's waited_ms;
// an item is never cut (one alone fits: these_span_most). Their header head's
std::vector<Msg> pull_msgs(const Msg &head, const PullMsg &p, size_t max);

// MsgKind::record with a node's record: why it is told (rec_told, rec_poll, rec_no, rec_refuse, rec_ready: flags); the
// number of the poll it answers (rec_poll: step); the shard the assignment not taken named (rec_refuse: to); of a "no"
// (rec_no), the names it does not give now (those it has with name_have or name_in_flight) and how long until what it
// sent, and the checkpoints said name_in_flight, will have left its link up, as it reckons (aux). Data: the record, then
// the names.
struct RecordMsg {
	uint16_t why = rec_told;
	uint32_t echo = 0;
	int32_t refused = -1;
	int64_t in_flight_ms = -1;	// -1: not said
	NodeRecord record;
	std::vector<ValueName> names;
	bool operator==(const RecordMsg &) const = default;
};
void encode(Msg &m, const RecordMsg &r);
bool decode(const Msg &m, RecordMsg &r);
// r in as many messages as its data needs, each of max bytes of data at most and a whole record: its names split among
// them; of the reports of the nodes a poll asked of (NodeRecord::heard), those that fit, in order (the coordinator asks
// of the rest at its next polls). Their header head's
std::vector<Msg> record_msgs(const Msg &head, RecordMsg r, size_t max);
// MsgKind::record rec_of: other nodes' records, as far as the sender's directory has them (data: int32 how many, then 20 bytes
// each: int32 the node, int32 its shard, uint32 ready, uint64 the version; read as far as the data goes); in answer to
// a record of the receiver told older than the one the sender has (RecordExchange::older_record), the counter of that
// one (attempt = 1 + it: a rec_of is of no request); in answer to a rec_ready (RecordExchange::ready_answer: step 1)
struct RecordsOfMsg {
	int64_t counter_here = -1;	// -1: not such an answer
	bool answers_ready = false;
	std::vector<RecordOf> records;
	bool operator==(const RecordsOfMsg &) const = default;
};
void encode(Msg &m, const RecordsOfMsg &r);
bool decode(const Msg &m, RecordsOfMsg &r);
// MsgKind::record rec_versions, and rec_versions2 in answer to one (not answered again): the versions of the records the
// sender has of some groups of digest_group nodes (anti-entropy; an answer to a digest). Data: int32 how many groups,
// then each: int32 the group, then uint64 a version by node of it, of the N nodes. Not decoded: a group that is none,
// or fewer versions than said.
struct VersionsMsg {
	bool answer = false;	// rec_versions2
	std::vector<GroupVersions> groups;
	bool operator==(const VersionsMsg &) const = default;
};
void encode(Msg &m, const VersionsMsg &v);
bool decode(const Msg &m, int N, VersionsMsg &v);
// MsgKind::record rec_digest: a digest of the versions the sender has, uint64 by group of digest_group nodes. Not decoded:
// fewer than `groups`.
struct DigestMsg {
	std::vector<uint64_t> digests;
	bool operator==(const DigestMsg &) const = default;
};
void encode(Msg &m, const DigestMsg &d);
bool decode(const Msg &m, int groups, DigestMsg &d);

// MsgKind::record rec_ask: the receiver's record asked for; no data
struct RecordAskMsg {};
void encode(Msg &m, const RecordAskMsg &);

// MsgKind::poll: the poll's number, carried back by the answer (a record, rec_poll: step); the coordinator's completed checkpoint
// (pos); the lowest progress in the poll's attempt, by its view (retention: a value is kept until it is
// retention_steps before that: aux); the last stage's step in the poll's attempt the coordinator knows (aux2 = 1 + it); whether
// the coordinator has every token (flags = poll_done); whether the node passes it on to its shard (poll_forward), or it was
// passed on (poll_forwarded). Data (PollData): the node's place in the request's order of
// succession (int32, -1: not told: protocol/succession.h); the tokens the coordinator has from the first the node's record
// says it lacks (int32 its number, int32 how many, then int32 each); the nodes it asks of (int32 how many, then int32
// each); the locations it tells of its shard's checkpoint of the attempt's start (int32 how many, then int32 each). False
// from decode: the data is not whole (what the header says is read all the same).
struct PollMsg {
	uint32_t number = 0;
	int32_t completed_checkpoint = -1;
	int32_t lowest_progress = -1;
	int32_t last_stage_progress = -1;	// -1: not said
	bool done = false;
	bool forward = false;		// flags = poll_forward: the node passes it on to its shard
	bool forwarded = false;		// flags = poll_forwarded: passed on by a node, not answered
	PollData data;
	bool operator==(const PollMsg &) const = default;
};
void encode(Msg &m, const PollMsg &p);
bool decode(const Msg &m, PollMsg &p);

// MsgKind::assign: the shard to load (to); the version of the node's record the coordinator saw (an assignment is of no request:
// attempt holds the 64-bit version). Data: by request, the node that stays on the shard it leaves and how far that node's
// record said it is. Where the shard's weights come from is the node's (its storage, or the nodes that hold it).
struct AssignMsg {
	int32_t shard = -1;
	uint64_t version = 0;
	std::vector<NodeProgress> farthest;
	bool operator==(const AssignMsg &) const = default;
};
// MsgKind::shard or MsgKind::rows without data: `name`, asked of the node's storage, is not given now, and why (aux): the
// storage holds none of it (not_stored: ask another node), or the node gives as many as it may at once and this one waits
// its turn (queued: it comes in about wait_ms, aux2; GiveQueue)
constexpr int32_t not_stored = 0, queued = 1;
struct NotGiven {
	ValueName name;
	int32_t why = not_stored;
	uint32_t wait_ms = 0;
	bool operator==(const NotGiven &) const = default;
};
void encode(Msg &m, const NotGiven &s);
bool decode(const Msg &m, NotGiven &s);	// false: a piece, not this
// MsgKind::rows_ask: the rows asked (what.name: v_rows W(g, i); PullMode::all, or the pieces wanted) and the tokens they
// are of: the step's T, after those before them its rows need (ComputeSide::rows_history). Data: int32 T, int32 how many
// tokens, the tokens, then `what` as a pull's item (PullMsg)
struct RowsAsk {
	PullItem what;
	int32_t T = 0;
	std::vector<int32_t> tokens;
	bool operator==(const RowsAsk &) const = default;
};
void encode(Msg &m, const RowsAsk &a);
bool decode(const Msg &m, RowsAsk &a);	// false: not of v_rows, or not whole
void encode(Msg &m, const AssignMsg &a);
bool decode(const Msg &m, AssignMsg &a);

// MsgKind::kv_cache_ask: send me the KV cache; the last step of the KV cache the asker has (no_step: none; step): only one
// farther on is of use
struct KvCacheAskMsg {
	int32_t done = no_step;
	bool operator==(const KvCacheAskMsg &) const = default;
};
void encode(Msg &m, const KvCacheAskMsg &r);
KvCacheAskMsg kv_cache_ask(const Msg &m);

// MsgKind::relay's header: the endpoint to pass the message inside on to (pos), and where the coordinator is whose message it
// carries (aux, aux2: NetworkAddress). Data: the message inside (pack_inner).
struct RelayHeader {
	int32_t to = -1;
	NetworkAddress carried;
	bool operator==(const RelayHeader &) const = default;
};
void encode(MsgHeader &h, const RelayHeader &r);
RelayHeader relay_header(const MsgHeader &h);

}	// namespace protocol
