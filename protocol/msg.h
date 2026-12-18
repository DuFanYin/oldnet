// The messages of the protocol: ten kinds on the 64-byte header of protocol/wire.h. Every message about a
// request carries it (req_id) and the sender's attempt of it (attempt): a node that sees a greater attempt
// than its own takes it.
//
// A value has a name: what it is, where it is made, at which step. The same name is the same
// bits whoever computed it and in whichever attempt, so a value is taken from anyone who has it.
#pragma once
#include <algorithm>
#include <compare>
#include <cstdint>
#include <cstring>
#include <vector>

#include "protocol/reduce.h"
#include "protocol/wire.h"

namespace protocol {

enum MsgKind : uint16_t {		// MsgHeader::type
	K_REQUEST = 100,	// a client (or a node of stage 0, in answer) -> a node of stage 0: the
				// request's prompt, how many tokens to generate, the chunk length, and
				// the tokens the client has (Request: pack_request)
	K_VALUE,		// a value, pushed or in answer: its name in the header (ValueHeader), its bytes; one
				// larger than a datagram in pieces (part: pieces.h), each with the same header.
				// A token's: aux2 = 1 when the last stage is known to have done the step in the
				// message's attempt. A partial sum's or a sum's of the step the sender is computing: aux =
				// that step's all-reduces that have their sum at the sender (0 otherwise)
	K_PULL,			// values wanted, by name, and of each what (PullMsg); aux = 1 + the
				// milliseconds the sender has waited for them (0: not said)
	K_RECORD,		// a node's record (RecordMsg), or the anti-entropy's (RecordsOfMsg, VersionsMsg,
				// DigestMsg); flags say why it is told (REC_*)
	K_POLL,			// a client -> every node, every poll period: step = the poll's number, carried
				// back by the answer (a record, REC_POLL); pos = its common checkpoint, aux = the
				// least of the shards' fronts in the poll's attempt (the window); aux2 = 1 + the last stage's
				// step in the poll's attempt it knows (0: not said); flags: POLL_DONE once it has every token;
				// data (PollMsg): the node's place, the tokens it lacks, the nodes it asks of, told in the
				// answer's NeighbourReport, and to a node without a state of the request the holders of its
				// shard's checkpoint the attempt starts from (Tell the holders)
	K_ASSIGN,		// a client -> a node: load shard `to`; attempt = the version of the node's record
				// the client saw (an assignment is of no request: the field holds the 64-bit
				// version); pos = a node to fetch the shard from (-1: the node stores it);
				// data: per request, the node that stays on the shard it leaves and how
				// far that node's record said it is (AssignMsg)
	K_STATE_REQ,		// a node -> the nodes of its own shard: send me the whole state; step = the last step
				// of the state it has (NO_STATE: none): only one farther on is of use
	K_STATE,		// the whole state, V_STATE Z(q, i): its name in the header as a value's (BulkHeader), in
				// pieces when larger than a datagram, as K_CHECKPOINT. Data: a Snapshot (pack_snapshot).
				// With no data: it is on its way, aux = 1 + the milliseconds until it will have left the
				// sender's link up
	K_RELAY,		// pass the message inside on to node pos (the header and data of it); aux, aux2: where
				// the client is whose message it carries, the network's (relay.h, relayed_from)
	K_CHECKPOINT,		// a checkpoint: shard `to`'s state after step `step`, pushed to the nodes that
				// store the shard by the layout and are not on it, or in answer to a pull of
				// V_CHECKPOINT; its name in the header as a value's (BulkHeader), and like a value in
				// pieces when larger than a datagram (part: pieces.h). Data: a Snapshot (pack_snapshot)
};

enum ValueKind : uint8_t {
	V_TOKEN = 1,	// Y(i): the token step i gives (no data: the step gives none, a prompt's chunk
			// before its last); at = 0. aux2 in the header: 1 when the sender knows the last
			// stage to have done the step in the message's attempt
	V_HIDDEN,	// H(g, i): what stage g hands on after step i; at = g. Data: int32 the prompt's
			// steps, int32 the last step, int32 x T the step's tokens, then the bytes;
			// FINAL and AGAIN in flags. Of the last stage (g = G - 1), the head's input of a step whose
			// head runs (its last position, mixed and normed), made before the head's all-reduce:
			// every other stage's nodes take it from their stage's partner, for their rows of the head
	V_PARTIAL,		// A(q, j, i): shard q's partial sum at all-reduce j of step i; at = q. A partial sum: its
			// own bytes first, which the sum takes as they are, in rank order (the shard's share of
			// a value put together), then what is added (Node::partial_out). At the head's
			// all-reduce (j = HEAD_ALLREDUCE), of a step whose head runs: of a shard q of a stage
			// before the last, the best token of q's rows of the head and its logit (8 bytes), to
			// q's stage's partner (Layout::head_from); of a shard of the last stage, the best of its
			// rows, then those of the shards whose partner it is, in shard order, all its own (the
			// sum, the last stage's, is the best of them all: the step's token). A partial sum in
			// slices (allreduce_in_slices) goes in P (slice_of, of what is added): A(q, j, i, s), slice s
			// of it (shard q's own bytes before it when s is q's rank), goes to the nodes of the
			// stage's shard of rank s, which add slice s of every shard's partial sum and give the
			// stage that slice of the sum, their own bytes before it (V_SUM)
	V_REQ,		// the request itself (pulled by a node that lacks it: any node may become its client)
	V_SUM,		// S(g, j, i): the sum of stage g's partial sums at all-reduce j of step i: their own bytes in
			// rank order, then the rest added in rank order; at = g. It stands for each of the
			// partial sums: a node that has the sum gives it when a partial sum is pulled. Of partial
			// sums in slices, S(g, j, i, s): slice s of the sum, which the nodes of the stage's shard
			// of rank s make and the whole stage takes (the sum is the P slices' own bytes one after
			// another, then the rest of each); it stands for slice s of each partial sum
	V_CHECKPOINT,		// X(q, i): shard q's checkpoint after step i; at = q. It comes as a K_CHECKPOINT,
			// pushed or pulled, its pieces of one node's copy (Snapshot: how a state is packed is the
			// compute side's, and may differ from node to node)
	V_STATE,	// Z(q, i): a node of shard q's whole state after step i, given to a node of q that asked for
			// one (state transfer); at = q. It comes as a K_STATE, its pieces of one node's copy, as a
			// checkpoint's; what is lost of them is pulled by name
};

// The head's all-reduce: every shard holds rows of the head (model/model.h: head_rows of the S shards). The last
// stage's shard of rank k is the partner of the stages g with g mod P = k: it gives them the head's input, and each
// of their shards gives it its best; it puts them after its own, and the last stage sums its shards' (the best
// taken: the highest logit, of equals the lowest token). A stage's own all-reduces are numbered from 0 in the step's
// order, below it (model/step/stage_plan.h: Subgraph::ar_number)
constexpr uint8_t HEAD_ALLREDUCE = 255;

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

// header fields of a value: flags = kind (0xf) | all-reduce << 4 (0xff0) | AGAIN | FINAL | IN_TURN; to = at, the
// name's slice in its top byte (at < 2^24); step. FINAL: the step's head runs (StepJob::final); AGAIN: the request's
// next step is of as many tokens (StepJob::again). Stage 0 knows both from the request, the other stages from their
// input. IN_TURN: the first piece of a value sent to several nodes in turn (Transport::send_in_turn); aux =
// 1 + the milliseconds until all of it to this node (the rest, and its parity) will have left the sender's link
// up. 0x4000 is HEARD in every message sent to one endpoint (below), a value too.
constexpr uint16_t FINAL = 0x8000;
constexpr uint16_t AGAIN = 0x2000;
constexpr uint16_t IN_TURN = 0x1000;

// Any message's flags, besides its own: the sender heard the receiver directly within the last two poll
// periods (relay.h). Set where a message leaves for one endpoint (Transport::to, Client::send) and taken
// off where it arrives, before anything else looks at flags; a value's pieces sent to one node have it too
// (Transport::send_pieces). A multicast does not.
constexpr uint16_t HEARD = 0x4000;
static_assert(((FINAL | AGAIN | IN_TURN | HEARD) & 0xfff) == 0 && (FINAL & AGAIN) == 0 && ((FINAL | AGAIN) & IN_TURN) == 0 &&
		      ((FINAL | AGAIN | IN_TURN) & HEARD) == 0,
	      "a value's flags and HEARD: one bit each");
inline void set_heard(MsgHeader &h, bool heard)
{
	h.flags = (uint16_t)((h.flags & ~HEARD) | (heard ? HEARD : 0));
}
// whether the sender said it heard the receiver, taken off the flags (where a message arrives)
inline bool take_heard(MsgHeader &h)
{
	const bool heard = (h.flags & HEARD) != 0;
	h.flags &= (uint16_t)~HEARD;
	return heard;
}

// A value's header besides its name: of the step that makes it, the position of the step's first token (pos), its
// tokens (T), FINAL and AGAIN (above). What a step makes has them (Value: a stage's input, a partial sum, a sum); a
// token, the request, a checkpoint and a whole state none (0, false).
struct ValueStep {
	int32_t pos = 0, T = 0;
	bool final = false, again = false;
};

// In a "no" (REC_NO), a name's kind with this bit: the node that answers makes such values and its
// state is beyond the point where it made this one. It says so itself: by the step alone the
// node that pulls cannot tell (within a step a node is beyond the all-reduces that have their sum).
constexpr uint8_t NAME_BEYOND = 0x80;
// ... it has the value, asked about (WANT_ASK) and too large to go in answer to a question: the node that
// asked pulls its pieces from one node that has it (WANT_ALL, WANT_THESE)
constexpr uint8_t NAME_HAVE = 0x40;
// ... it has the value and it is on its way to the node that pulled it: it has not left this node's link yet
constexpr uint8_t NAME_COMING = 0x20;
static_assert(((NAME_BEYOND | NAME_HAVE | NAME_COMING) & 0x1f) == 0, "a name's kind and an answer's bits apart");

// A value pulled (K_PULL), and what of it. A question (WANT_ASK): the node that pulls has none of it; a value of
// one datagram is given, a larger one said to be here (NAME_HAVE) or on its way (NAME_COMING), the record
// otherwise. Its pieces (WANT_ALL, WANT_THESE: those whose bits are set in `pieces`, one bit a piece from the
// lowest bit of the first byte), given by the node pulled from unless on their way from it (NAME_COMING). Asked only
// to say (WANT_SAY): never the value, the record with the name's bits (NAME_HAVE when it has it, whatever its size):
// a value is asked for from one node at a time, the others asked only whether they have it.
enum PullMode : uint16_t {
	WANT_ASK = 0,
	WANT_ALL,
	WANT_THESE,
	WANT_SAY,
};

// why a record is told (K_RECORD's flags)
constexpr uint16_t REC_PERIODIC = 0;	// every poll period, to the neighbours
constexpr uint16_t POLL_DONE = 1;	// in a poll: the client has every token of its request (docs/protocol.md)
constexpr uint16_t REC_POLL = 1;	// a client's poll answered: step = the poll's number
constexpr uint16_t REC_NO = 2;		// values pulled that it does not give now: the names follow the record,
					// those it has with NAME_HAVE or NAME_COMING (a checkpoint pulled that it has
					// goes later: On its way); aux = 1 + the milliseconds until what it sent, and the checkpoints said
					// NAME_COMING, have left its link up (as it reckons): how long the values NAME_COMING are on their
					// way
constexpr uint16_t REC_REFUSE = 3;	// an assignment not taken: to = the shard it named
constexpr uint16_t REC_OF = 4;		// not a record: other nodes' records passed on, as far as the directory
					// has them: int32 how many, then each: int32 the node, int32 its shard,
					// uint32 ready, uint64 the version. In answer to a record of the node
					// told older than the one here (node_records.cpp): that one alone, attempt = its
					// counter + 1
constexpr uint16_t REC_VERSIONS = 5;	// not a record: the versions of the records the sender has, of some groups of
					// DIGEST_GROUP nodes: int32 how many groups, then each: int32 the group, then
					// uint64 a version by node of it (anti-entropy; an answer to a digest)
constexpr uint16_t REC_VERSIONS2 = 6;	// the same, in answer to REC_VERSIONS: not answered again
constexpr uint16_t REC_DIGEST = 7;	// not a record: a digest of the versions the sender has, uint64 by group of
					// DIGEST_GROUP nodes
constexpr uint16_t REC_READY = 8;	// told when the node became ready on its shard: each node told answers
					// with its record (REC_PERIODIC), and the records it has of the nodes on the
					// sender's neighbouring shards (REC_OF)
constexpr int DIGEST_GROUP = 32;
// which of K_RECORD's messages it is (its why: RecordMsg, RecordsOfMsg, VersionsMsg, DigestMsg), as a message's kind
// tells the rest
inline uint16_t why_of(const MsgHeader &h)
{
	return (uint16_t)(h.flags & ~HEARD);
}

// The anti-entropy's data (directory.h). A REC_OF's: other nodes' records as the sender has them, int32 how many, then
// 20 bytes each: int32 the node, int32 its shard, uint32 ready, uint64 the version. Read as far as the data goes.
struct RecordOf {
	int32_t node = -1, shard = -1;
	bool ready = false;
	uint64_t version = 0;
};
inline size_t records_of_room(int datagram_max)	// how many go in a datagram
{
	return datagram_max < 4 ? 0 : (size_t)(datagram_max - 4) / 20;
}
// A REC_VERSIONS's (REC_VERSIONS2's): int32 how many groups, then each: int32 the group, then uint64 a version by node of
// it, of the N nodes. False: a group that is none, or fewer versions than said.
struct GroupVersions {
	int32_t group = 0;
	std::vector<uint64_t> versions;
};

constexpr int32_t NO_STATE = INT32_MIN;

// Where the client is whose message a K_RELAY carries, as the network of the node that passes it on learnt it (relay.h,
// relayed_from): the network's, which the protocol leaves alone. A runtime's: a port (aux; 0: none) and an IPv4
// address (aux2); the simulation's: port 1 when the network knows the client's place, 0 not.
struct Carried {
	int32_t port = 0;
	uint32_t ipv4 = 0;
};

// A request's attempt: how many times it was started (from 1), and the step it starts from this
// time (its start: -1 is the empty state; a checkpoint's step otherwise). Attempts are ordered as
// numbers: by the count, then by the start, so two clients that recompute at the same time from
// different steps agree on the greater.
inline uint64_t make_attempt(uint64_t count, int32_t start) { return count << 32 | (uint32_t)(start + 1); }
inline uint64_t attempt_count(uint64_t r) { return r >> 32; }
inline int32_t attempt_start(uint64_t r) { return (int32_t)(uint32_t)r - 1; }	// a request's last step done, of a node without its state
constexpr int32_t NO_TOKEN = -1;

// A token's data (V_TOKEN): the token, int32; none when the step gives none (NO_TOKEN)
inline std::vector<char> pack_token(int32_t tok)
{
	std::vector<char> d;
	if (tok != NO_TOKEN) {
		d.resize(4);
		memcpy(d.data(), &tok, 4);
	}
	return d;
}
inline int32_t token_in(const std::vector<char> &d)
{
	int32_t tok = NO_TOKEN;
	if (d.size() >= 4)
		memcpy(&tok, d.data(), 4);
	return tok;
}
// A stage's input's data (V_HIDDEN): int32 the prompt's steps (M), int32 the last step, int32 x T the step's tokens (T:
// the header's, value_step), then the bytes
std::vector<char> pack_hidden(int32_t M, int32_t last, const std::vector<int32_t> &tokens, const std::vector<char> &bytes);
bool hidden_shape(const std::vector<char> &d, int32_t &M, int32_t &last);	// false: too short
// its T tokens and, unless bytes is null, its bytes; false, nothing set: too short
bool hidden_of(const std::vector<char> &d, int32_t T, std::vector<int32_t> &tokens, std::vector<char> *bytes);

// a request's part of a record
struct RequestStatus {
	uint32_t req_id = 0;
	uint64_t attempt = 0;
	int32_t done = NO_STATE;	// the last step done (-1: the empty state)
	bool usable = false;		// it can go on: its state's next step is not at a dead end, or with no state it
					// can have the attempt's start (Recompute: none of its shard's nodes can)
	bool has_input = false;		// it holds the input of its next step, done + 1 (Recompute: ShardSummary::needed)
	bool catching = false;		// it is catching up: not the one of its shard to push (catching_up, pushers.h)
	int32_t tokens = 0;		// the generated tokens it holds, in order from the first: its client's polls carry
					// it those after (PollData::tokens)
	bool over = false;		// the request is over at the node (its client had every token: Drop), nothing else
					// said: told on, so that the nodes its client did not reach learn it too
	std::vector<int32_t> kept_stages = {};	// the stages it made values of the request on that it keeps (but the
					// head's), in order: of a shard it left too, until the window lets them go
					// (Keep). A node waiting for a value asks those that keep its stage's
					// (Pulling::targets)
};

// a checkpoint a node holds (Tell the holders)
struct CheckpointEntry {
	uint32_t req_id = 0;
	int32_t shard = -1, step = -1;
	bool written = true;	// its storage has written it: it outlives the process, and counts for the common checkpoint
	bool operator==(const CheckpointEntry &) const = default;
};

// What a node has of another node, told to a client whose poll asked of it (Settings::ask_neighbours): when it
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
};

struct NodeRecord {
	int32_t shard = -1;
	bool ready = false;
	uint64_t version = 0;		// incarnation << 32 | changes of shard or readiness
	uint32_t counter = 0;		// of the records this node told: an older one is not taken
	std::vector<int32_t> stores;	// told to clients only
	std::vector<CheckpointEntry> checkpoints;	// told to clients only
	std::vector<RequestStatus> requests;
	std::vector<NeighbourReport> heard;	// told to clients only: of the nodes its poll asked of
};

// A request: what its requester asks, which it sends every node, and the tokens generated so far that the sender has
struct Request {
	uint64_t key = 0;		// when the requester began the request, by its clock; with the
					// request's number, the order every node takes requests in (prompt_admission.cpp)
	int32_t requester = -1;		// its endpoint (Layout::is_requester): the client hands it the tokens
	int32_t n_gen = 0, chunk_len = 64;
	std::vector<int32_t> prompt, tokens;
};

// ---- packing (plain little-endian structs, as the rest of the wire)
struct WireWriter {
	std::vector<char> d;
	template <class T> void put(const T &x)
	{
		const size_t at = d.size();
		d.resize(at + sizeof(T));
		memcpy(d.data() + at, &x, sizeof(T));
	}
};
struct WireReader {
	const char *p;
	size_t left;
	bool ok = true;
	WireReader(const std::vector<char> &d, size_t from = 0) : p(d.data() + from), left(d.size() - from) {}
	template <class T> T get()
	{
		T x{};
		if (left < sizeof(T)) {
			ok = false;
			left = 0;
			return x;
		}
		memcpy(&x, p, sizeof(T));
		p += sizeof(T);
		left -= sizeof(T);
		return x;
	}
};

// a value a pull wants (PullMsg), and what of it (PullMode; question: a name alone, WANT_ASK)
struct PullItem {
	ValueName name;
	uint16_t how = WANT_ASK;
	uint16_t count = 0;		// WANT_THESE: the value's pieces
	uint16_t first = 0;		// ... the first piece its bitmap is of (a window of a large one: a few bytes)
	std::vector<uint8_t> pieces;	// ... the bitmap of those wanted, from `first` on
	bool wants(int i) const
	{
		if (how != WANT_THESE)
			return true;
		const int k = i - first;
		return k >= 0 && i < count && k / 8 < (int)pieces.size() && (pieces[k / 8] >> (k % 8) & 1);
	}
};
// A poll's data: the node's place in the request's order of succession (int32, -1: not told: protocol/succession.h);
// the tokens the client has from the first the node's record says it lacks (int32 its number, int32 how many, then
// int32 each); the nodes it asks of (int32 how many, then int32 each); the holders it tells of its shard's checkpoint of
// the attempt's start (int32 how many, then int32 each)
// A poll carries at most this many tokens (512 bytes): a node that lacks more has the rest in the polls after
constexpr size_t POLL_TOKENS_MOST = 128;
// A poll asks of at most this many nodes (PollData::about), and the record that answers it tells of as many
// (NodeRecord::heard)
constexpr size_t ABOUT_MOST = 64;
// A poll tells at most this many holders (PollData::holders): the node pulls from one at a time
constexpr size_t HOLDERS_MOST = 8;
struct PollData {
	int32_t place = -1;
	int32_t tokens_from = 0;
	std::vector<int32_t> tokens;
	std::vector<int> about;
	std::vector<int> holders;	// of the checkpoint of the node's shard the attempt starts from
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
// how far that node's state is as its record said (its attempt, the last step it has done).
struct StayingNode {
	uint32_t req_id = 0;
	int32_t node = -1;
	uint64_t attempt = 0;
	int32_t done = NO_STATE;
	bool operator==(const StayingNode &) const = default;
};
// Assign's one order of how far nodes' states of a request are: a is farther on than b: a later attempt; in the same
// attempt more steps done; as many and a lower node number. The client keeps on a shard the farthest of its good
// nodes (Assignments::movable), and a node leaves its shard only for one farther on than itself
// (Membership::refuses): both by this one order, so the farthest node of a shard never leaves.
inline bool farther(const StayingNode &a, const StayingNode &b)
{
	if (a.attempt != b.attempt)
		return a.attempt > b.attempt;
	if (a.done != b.done)
		return a.done > b.done;
	return a.node < b.node;
}
// Assign's guard, who stays on a shard, one rule for the client that assigns (Assignments::possible_moves) and for a
// node that would take a client's role over (Membership::spare): for each request some of the shard's nodes hold a usable
// state of (goods: one for each such node and request), the farthest of those (farther), which is what an assignment
// tells the leaving node it leaves its state to (keep); with none, the lowest-numbered of the shard's ready nodes, or
// of its loading ones when none is ready (lowest). Every other node of the shard can leave it.
struct ShardStayers {
	std::vector<StayingNode> keep;
	int lowest = -1;
	bool stays(int n) const;
};
ShardStayers stayers_of(const std::vector<StayingNode> &goods, const std::vector<int> &ready, const std::vector<int> &loading);
// A whole state (a checkpoint, a snapshot): what a request's state after a step is made of, the state alone: int32 the
// prompt's steps, int32 the last step, int32 the position after the step; then the compute side's blob.
struct Snapshot {
	int32_t M = -1, last = -1, n_past = 0;
	std::vector<char> blob;		// the compute side's
};
std::vector<char> pack_snapshot(const Snapshot &s);
bool unpack_snapshot(const std::vector<char> &d, Snapshot &s);
bool snapshot_whole(const std::vector<char> &d);	// its header is there (not the state's bytes)
std::vector<char> pack_inner(const Msg &m);	// K_RELAY's data: the header (bytes set) and the data
bool unpack_inner(const std::vector<char> &d, Msg &m);

// ---- One type a kind of message. Each holds what a message of its kind says beyond what every message says (its
// kind, request, attempt, sender, the age of its client's word, its piece: the header's own fields, wire.h); encode
// writes it into a message and decode reads it out (msg.cpp), and they alone read or write the header's fields that
// mean one thing in one kind and another in another (aux, aux2, pos, to, step, flags, T). What a message does not
// say is the header's as made (make_msg: 0, `to` -1); HEARD is left as it is. A duration is whole milliseconds, -1 when
// not said; on the wire 1 + it, at most INT32_MAX, 0 when not said. Of the kinds whose data passes untouched
// (a value's bytes, a checkpoint's or a whole state's, the message a relay carries: in pieces, read in place), the
// type is of the header alone, and the data is the message's.

// K_VALUE's header: the value's name; of what a step makes (a stage's input, a partial sum, a sum), the step's
// position, tokens, FINAL and AGAIN (ValueStep). aux: of a partial sum or a sum of the step the sender is computing,
// that step's all-reduces that have their sum at the sender (0 otherwise); of the first piece of a value sent to
// several nodes in turn (IN_TURN: Transport::send_in_turn), the milliseconds until all of it to this node (the rest,
// and its parity) will have left the sender's link up. aux2: of a token, whether the last stage is known to have done
// its step in the message's attempt; of any other value, the last stage's step in this attempt as the sender knows it.
struct ValueHeader {
	ValueName name;
	ValueStep step;
	int allreduces_done = 0;
	int64_t in_turn_ms = -1;	// -1: not sent in turn
	bool made_in_attempt = false;	// a token's
	int32_t last_stage_step = -1;	// any other value's (-1: not said)
};
void encode(MsgHeader &h, const ValueHeader &v);
ValueHeader value_header(const MsgHeader &h);
// a token's header, of step `step`, the last stage not said to have done it in the message's attempt
inline ValueHeader token_header(int32_t step)
{
	ValueHeader v;
	v.name = ValueName{ V_TOKEN, 0, 0, step };
	return v;
}
// K_CHECKPOINT's and K_STATE's header: the checkpoint's or the whole state's name (V_CHECKPOINT X(q, i), V_STATE
// Z(q, i)); of a K_STATE without data, the milliseconds until the whole state said to be on its way will have left the
// sender's link up (aux)
struct BulkHeader {
	ValueName name;
	int64_t coming_ms = -1;	// -1: not said
};
void encode(MsgHeader &h, const BulkHeader &b);
BulkHeader bulk_header(const MsgHeader &h);
// the name a message of a value, a checkpoint or a whole state carries (value_header's, bulk_header's), for what
// takes all three alike (a value coming in pieces, the link up)
ValueName name_of(const MsgHeader &h);

// K_PULL: the values wanted, by name, and of each what (PullItem); how long the sender has waited for them (aux).
// Data: int32 how many, then each: uint8 the kind, uint8 the all-reduce, uint8 how (PullMode), uint8 the slice, int32
// at, int32 step, and for WANT_THESE uint16 the value's pieces, uint16 the first its bitmap is of, uint16 the bitmap's
// bytes and the bitmap, a bit a piece from that one on.
struct PullMsg {
	int64_t waited_ms = -1;	// -1: not said
	std::vector<PullItem> items;
};
void encode(Msg &m, const PullMsg &p);
bool decode(const Msg &m, PullMsg &p);

// K_RECORD with a node's record: why it is told (REC_PERIODIC, REC_POLL, REC_NO, REC_REFUSE, REC_READY: flags); the
// number of the poll it answers (REC_POLL: step); the shard the assignment not taken named (REC_REFUSE: to); of a "no"
// (REC_NO), the names it does not give now (those it has with NAME_HAVE or NAME_COMING) and how long until what it
// sent, and the checkpoints said NAME_COMING, will have left its link up, as it reckons (aux). Data: the record, then
// the names.
struct RecordMsg {
	uint16_t why = REC_PERIODIC;
	uint32_t echo = 0;
	int32_t refused = -1;
	int64_t coming_ms = -1;	// -1: not said
	NodeRecord record;
	std::vector<ValueName> names;
};
void encode(Msg &m, const RecordMsg &r);
bool decode(const Msg &m, RecordMsg &r);
// K_RECORD REC_OF: other nodes' records, as far as the sender's directory has them (data: int32 how many, then 20 bytes
// each: int32 the node, int32 its shard, uint32 ready, uint64 the version; read as far as the data goes); in answer to
// a record of the receiver told older than the one the sender has (RecordExchange::older_record), the counter of that
// one (attempt = 1 + it: a REC_OF is of no request); in answer to a REC_READY (RecordExchange::ready_answer: step 1)
struct RecordsOfMsg {
	int64_t counter_here = -1;	// -1: not such an answer
	bool answers_ready = false;
	std::vector<RecordOf> records;
};
void encode(Msg &m, const RecordsOfMsg &r);
bool decode(const Msg &m, RecordsOfMsg &r);
// K_RECORD REC_VERSIONS, and REC_VERSIONS2 in answer to one (not answered again): the versions of the records the
// sender has of some groups of DIGEST_GROUP nodes (anti-entropy; an answer to a digest). Data: int32 how many groups,
// then each: int32 the group, then uint64 a version by node of it, of the N nodes. Not decoded: a group that is none,
// or fewer versions than said.
struct VersionsMsg {
	bool answer = false;	// REC_VERSIONS2
	std::vector<GroupVersions> groups;
};
void encode(Msg &m, const VersionsMsg &v);
bool decode(const Msg &m, int N, VersionsMsg &v);
// K_RECORD REC_DIGEST: a digest of the versions the sender has, uint64 by group of DIGEST_GROUP nodes. Not decoded:
// fewer than `groups`.
struct DigestMsg {
	std::vector<uint64_t> digests;
};
void encode(Msg &m, const DigestMsg &d);
bool decode(const Msg &m, int groups, DigestMsg &d);

// K_POLL: the poll's number, carried back by the answer (a record, REC_POLL: step); the client's common checkpoint
// (pos); the least of the shards' fronts in the poll's attempt, by its view (the window: a value is kept until it is
// steps_kept before that: aux); the last stage's step in the poll's attempt the client knows (aux2 = 1 + it); whether
// the client has every token (flags = POLL_DONE). Data (PollData): the node's place in the request's order of
// succession (int32, -1: not told: protocol/succession.h); the tokens the client has from the first the node's record
// says it lacks (int32 its number, int32 how many, then int32 each); the nodes it asks of (int32 how many, then int32
// each); the holders it tells of its shard's checkpoint of the attempt's start (int32 how many, then int32 each). False
// from decode: the data is not whole (what the header says is read all the same).
struct PollMsg {
	uint32_t number = 0;
	int32_t common = -1;
	int32_t least_front = -1;
	int32_t last = -1;	// -1: not said
	bool done = false;
	PollData data;
};
void encode(Msg &m, const PollMsg &p);
bool decode(const Msg &m, PollMsg &p);

// K_ASSIGN: the shard to load (to); the version of the node's record the client saw (an assignment is of no request:
// attempt holds the 64-bit version); a node to fetch the shard from (pos; -1: the node stores it). Data: by request,
// the node that stays on the shard it leaves and how far that node's record said it is.
struct AssignMsg {
	int32_t shard = -1;
	uint64_t version = 0;
	int32_t fetch_from = -1;
	std::vector<StayingNode> keep;
};
void encode(Msg &m, const AssignMsg &a);
bool decode(const Msg &m, AssignMsg &a);

// K_STATE_REQ: send me the whole state; the last step of the state the asker has (NO_STATE: none; step): only one
// farther on is of use
struct StateRequestMsg {
	int32_t done = NO_STATE;
};
void encode(Msg &m, const StateRequestMsg &r);
StateRequestMsg state_request(const Msg &m);

// K_RELAY's header: the endpoint to pass the message inside on to (pos), and where the client is whose message it
// carries (aux, aux2: Carried). Data: the message inside (pack_inner).
struct RelayHeader {
	int32_t to = -1;
	Carried carried;
};
void encode(MsgHeader &h, const RelayHeader &r);
RelayHeader relay_header(const MsgHeader &h);

}	// namespace protocol
