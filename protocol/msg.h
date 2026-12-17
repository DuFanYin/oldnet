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

#include "base/reduce.h"
#include "protocol/wire.h"

namespace protocol {

enum MsgKind : uint16_t {		// MsgHeader::type
	K_REQUEST = 100,	// a client (or a node of stage 0, in answer) -> a node of stage 0: the
				// request's prompt, how many tokens to generate, the chunk length, and
				// the tokens the client has (pack_request)
	K_VALUE,		// a value, pushed or in answer: its name in the header (value_name), its bytes; one
				// larger than a datagram in pieces (part: pieces.h), each with the same header.
				// A token's: aux2 = 1 when the last stage is known to have done the step in the
				// message's attempt. A partial sum's or a sum's of the step the sender is computing: aux =
				// that step's all-reduces that have their sum at the sender (0 otherwise)
	K_PULL,			// values wanted, by name, and of each what (pack_wants); aux = 1 + the
				// milliseconds the sender has waited for them (0: not said)
	K_RECORD,		// a node's record (pack_record); flags say why it is told (REC_*)
	K_POLL,			// a client -> every node, every poll period: step = the poll's number, carried
				// back by the answer (a record, REC_POLL); pos = its common checkpoint, aux = the steps
				// whose tokens it has collected are those before it (Poll); flags: POLL_DONE once it has
				// every token; data (pack_poll): the nodes it asks of, told in the answer's NeighbourReport,
				// the holders of the node's shard's checkpoints the client counts (Tell the holders), and
				// what it tells on of the records (StageFronts, the shards that must start over)
	K_ASSIGN,		// a client -> a node: load shard `to`; attempt = the version of the node's record
				// the client saw (an assignment is of no request: the field holds the 64-bit
				// version); pos = a node to fetch the shard from (-1: the node stores it);
				// data: per request, the node that stays on the shard it leaves and how
				// far that node's record said it is (pack_keep)
	K_STATE_REQ,		// a node -> the nodes of its own shard: send me the whole state; step = the last step
				// of the state it has (NO_STATE: none): only one farther on is of use
	K_STATE,		// the whole state, V_STATE Z(q, i): its name in the header as a value's (set_name), in
				// pieces when larger than a datagram, as K_CHECKPOINT. Data: a Snapshot
				// (pack_snapshot) with every token the sender has and, with Settings::transfer_values,
				// the values it keeps that it made. With no data: it is on its way, aux = 1 + the milliseconds until it
				// will have left the sender's link up
	K_RELAY,		// pass the message inside on to node pos (the header and data of it); aux, aux2: where
				// the client is whose message it carries, the network's (relay.h, relayed_from)
	K_CHECKPOINT,		// a checkpoint: shard `to`'s state after step `step`, pushed to the nodes that
				// store the shard by the layout and are not on it, or in answer to a pull of
				// V_CHECKPOINT; its name in the header as a value's (set_name), and like a value in
				// pieces when larger than a datagram (part: pieces.h). Data: a Snapshot
				// (pack_snapshot) with the tokens the node that took it has of the steps up to it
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
			// pushed or pulled, its pieces of one node's copy (the tokens it carries are that node's)
	V_STATE,	// Z(q, i): a node of shard q's whole state after step i, given to a node of q that asked for
			// one (state transfer); at = q, copy = which of the giver's copies (ValueName). It comes as a
			// K_STATE, its pieces of that copy (the tokens and values it carries are that node's then);
			// what is lost of them is pulled by name
};

// The head's all-reduce: every shard holds rows of the head (model/model.h: head_rows of the S shards). The last
// stage's shard of rank k is the partner of the stages g with g mod P = k: it gives them the head's input, and each
// of their shards gives it its best; it puts them after its own, and the last stage sums its shards' (the best
// taken: the highest logit, of equals the lowest token). A stage's own all-reduces are numbered from 0 in the step's
// order, below it (model/stage_plan.h: Subgraph::ar_number)
constexpr uint8_t HEAD_ALLREDUCE = 255;

// slice: of a partial sum or a sum in slices, 1 + the slice's number (0: the whole value; every other kind). copy: of a
// whole state (V_STATE), which of its giver's copies of it: a node packs its state anew for each ask it serves, with
// the tokens and values it has by then (Snapshot), so that two copies of one step may differ; each is a value of its
// own, whose pieces never make one with another's (0: every other kind)
struct ValueName {
	uint8_t kind = 0, allreduce = 0;
	int32_t at = 0, step = 0;
	uint8_t slice = 0, copy = 0;
	auto operator<=>(const ValueName &) const = default;
};

// On the wire a name's all-reduce and copy share a byte: a whole state has no all-reduce, a value of any other kind no
// copy (its kind without an answer's bits: NAME_BEYOND and the others below)
inline uint8_t allreduce_or_copy(const ValueName &n)
{
	return (n.kind & 0x1f) == V_STATE ? n.copy : n.allreduce;
}
inline void set_allreduce_or_copy(ValueName &n, uint8_t b)
{
	((n.kind & 0x1f) == V_STATE ? n.copy : n.allreduce) = b;
}

// a number for a name: where the one order of nodes to ask for it starts (protocol/order.h's order_start)
inline uint64_t name_key(const ValueName &n)
{
	return ((((uint64_t)n.kind * 257 + allreduce_or_copy(n)) * 257 + n.slice) << 40) ^ ((uint64_t)(uint32_t)n.at << 20) ^ (uint64_t)(uint32_t)n.step;
}

// header fields of a value: flags = kind (0xf) | all-reduce or copy << 4 (0xff0) | AGAIN | FINAL | IN_TURN; to = at, the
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

// a value's name alone (a token, the request, a checkpoint, a whole state: no step's position, FINAL nor AGAIN)
inline void set_name(MsgHeader &h, const ValueName &n)
{
	h.flags = (uint16_t)(n.kind | allreduce_or_copy(n) << 4);
	h.to = n.at < 0 ? n.at : (int32_t)((uint32_t)(n.at & 0xffffff) | (uint32_t)n.slice << 24);
	h.step = (uint32_t)n.step;
}
inline ValueName value_name(const MsgHeader &h)
{
	ValueName n{ (uint8_t)(h.flags & 0xf), 0, h.to < 0 ? h.to : h.to & 0xffffff, (int32_t)h.step, (uint8_t)(h.to < 0 ? 0 : (uint32_t)h.to >> 24) };
	set_allreduce_or_copy(n, (uint8_t)((h.flags >> 4) & 0xff));
	return n;
}

// A value's header besides its name: of the step that makes it, the position of the step's first token (pos), its
// tokens (T), FINAL and AGAIN (above). What a step makes has them (Value: a stage's input, a partial sum, a sum); a
// token, the request, a checkpoint and a whole state none (0, false).
struct ValueStep {
	int32_t pos = 0, T = 0;
	bool final = false, again = false;
};
inline void set_value(MsgHeader &h, const ValueName &n, const ValueStep &s)
{
	set_name(h, n);
	h.flags |= (uint16_t)((s.final ? FINAL : 0) | (s.again ? AGAIN : 0));
	h.pos = s.pos;
	h.T = s.T;
}
inline ValueStep value_step(const MsgHeader &h)
{
	return ValueStep{ h.pos, h.T, (h.flags & FINAL) != 0, (h.flags & AGAIN) != 0 };
}

// A duration in a header field (aux: how long a pull waited, how long what a "no" says NAME_COMING or a whole state is
// on its way, when a value sent in turn will have left): 1 + whole milliseconds, 0 when not said. How the
// milliseconds are rounded is the sender's.
inline int32_t ms_field(uint64_t ms)
{
	return (int32_t)std::min<uint64_t>(ms, INT32_MAX - 1) + 1;
}
inline int32_t ms_said(int32_t field)	// -1: not said
{
	return field > 0 ? field - 1 : -1;
}
// A pull's (K_PULL): how long the sender has waited for what it pulls
inline void set_waited(MsgHeader &h, uint64_t ms)
{
	h.aux = ms_field(ms);
}
inline int32_t waited_ms(const MsgHeader &h)	// -1: not said
{
	return ms_said(h.aux);
}
// A "no"'s (REC_NO) and a whole state's said to be on its way (K_STATE without data): how long until what the sender
// said is on its way (NAME_COMING; the whole state) will have left its link up
inline void set_coming(MsgHeader &h, uint64_t ms)
{
	h.aux = ms_field(ms);
}
inline int32_t coming_ms(const MsgHeader &h)	// -1: not said
{
	return ms_said(h.aux);
}

// A value's aux: of the first piece of a value sent in turn (IN_TURN), 1 + the milliseconds until all of it will have
// left the sender's link up; of a partial sum or a sum of the step the sender is computing, that step's all-reduces
// that have their sum at the sender (0 otherwise)
inline void set_allreduces_done(MsgHeader &h, int n)
{
	h.aux = n;
}
inline int allreduces_done(const MsgHeader &h)
{
	return h.flags & IN_TURN ? 0 : h.aux;
}
inline void set_in_turn(MsgHeader &h, uint64_t ms)
{
	h.flags |= IN_TURN;
	h.aux = ms_field(ms);
}
inline int32_t in_turn_ms(const MsgHeader &h)	// -1: not sent in turn
{
	return h.flags & IN_TURN ? ms_said(h.aux) : -1;
}
// A value's aux2: of a token, whether the last stage is known to have done its step in the message's attempt; of any
// other value, 1 + the step the last stage has done in this attempt as the sender knows (0: not said)
inline void set_made_in_attempt(MsgHeader &h, bool made)
{
	h.aux2 = made;
}
inline bool made_in_attempt(const MsgHeader &h)
{
	return h.aux2 != 0;
}
inline void set_top(MsgHeader &h, int32_t top)
{
	h.aux2 = (uint32_t)(top + 1);
}
inline int32_t top_of(const MsgHeader &h)	// -1: not said
{
	return (int32_t)h.aux2 - 1;
}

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

// A record's header, by why it is told: the why (flags, without HEARD)
inline void set_why(MsgHeader &h, uint16_t why)
{
	h.flags = why;
}
inline uint16_t why_of(const MsgHeader &h)
{
	return (uint16_t)(h.flags & ~HEARD);
}
// REC_POLL: the number of the poll it answers (step)
inline void set_echo(MsgHeader &h, uint32_t poll)
{
	h.step = poll;
}
inline uint32_t echo_of(const MsgHeader &h)
{
	return h.step;
}
// REC_REFUSE: the shard the assignment not taken named (to)
inline void set_refused(MsgHeader &h, int32_t shard)
{
	h.to = shard;
}
inline int32_t refused_of(const MsgHeader &h)
{
	return h.to;
}
// REC_OF in answer to a record older than the one the sender has (Node::older_record): the counter of the one it has, in
// attempt as 1 + it (a REC_OF is of no request)
inline void set_counter_here(MsgHeader &h, uint32_t counter)
{
	h.attempt = (uint64_t)counter + 1;
}
inline int64_t counter_here(const MsgHeader &h)	// -1: not such an answer
{
	return h.attempt ? (int64_t)std::min<uint64_t>(h.attempt - 1, INT64_MAX) : -1;
}
// REC_OF in answer to a REC_READY (Node::ready_answer): step = 1
inline void set_answers_ready(MsgHeader &h)
{
	h.step = 1;
}
inline bool answers_ready(const MsgHeader &h)
{
	return h.step == 1;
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
std::vector<char> pack_records_of(const std::vector<RecordOf> &rs);
std::vector<RecordOf> unpack_records_of(const std::vector<char> &d);
// A REC_DIGEST's: uint64 a digest by group of DIGEST_GROUP nodes. False: fewer than `groups`.
std::vector<char> pack_digest(const std::vector<uint64_t> &digests);
bool unpack_digest(const std::vector<char> &d, int groups, std::vector<uint64_t> &digests);
// A REC_VERSIONS's (REC_VERSIONS2's): int32 how many groups, then each: int32 the group, then uint64 a version by node of
// it, of the N nodes. False: a group that is none, or fewer versions than said.
struct GroupVersions {
	int32_t group = 0;
	std::vector<uint64_t> versions;
};
std::vector<char> pack_versions(const std::vector<GroupVersions> &gs);
bool unpack_versions(const std::vector<char> &d, int N, std::vector<GroupVersions> &gs);

// A poll's header (K_POLL; its data: PollData): the poll's number, carried back by the answer (a record, REC_POLL:
// step); the client's common checkpoint; the steps whose tokens the client has collected are those before `collected`
// (the prompt's steps before its last give none: from M - 1 on, one a step); whether the client has every token
struct Poll {
	uint32_t number = 0;	// step
	int32_t common = -1;	// pos
	int32_t collected = 0;	// aux
	bool done = false;	// flags = POLL_DONE
};
inline void set_poll(MsgHeader &h, const Poll &p)
{
	h.step = p.number;
	h.pos = p.common;
	h.aux = p.collected;
	if (p.done)
		h.flags = POLL_DONE;
}
inline Poll poll_of(const MsgHeader &h)
{
	return Poll{ h.step, h.pos, h.aux, (h.flags & POLL_DONE) != 0 };
}

// An assignment's header (K_ASSIGN; its data: pack_keep): the shard to load; the version of the node's record the client
// saw (an assignment is of no request: attempt holds the 64-bit version); a node to fetch the shard from (-1: the node
// stores it)
struct Assignment {
	int32_t shard = -1;	// to
	uint64_t version = 0;	// attempt
	int32_t fetch_from = -1;	// pos
};
inline void set_assign(MsgHeader &h, const Assignment &a)
{
	h.to = a.shard;
	h.attempt = a.version;
	h.pos = a.fetch_from;
}
inline Assignment assign_of(const MsgHeader &h)
{
	return Assignment{ h.to, h.attempt, h.pos };
}

constexpr int32_t NO_STATE = INT32_MIN;

// An ask for the whole state's (K_STATE_REQ): the last step of the state the asker has (NO_STATE: none), in step
inline void set_asker_done(MsgHeader &h, int32_t done)
{
	h.step = (uint32_t)done;
}
inline int32_t asker_done(const MsgHeader &h)
{
	return (int32_t)h.step;
}

// A K_RELAY's: the endpoint to pass the message inside on to (pos)
inline void set_relay_to(MsgHeader &h, int32_t n)
{
	h.pos = n;
}
inline int32_t relay_to(const MsgHeader &h)
{
	return h.pos;
}
// ... and where the client is whose message it carries, as the network of the node that passes it on learnt it (relay.h,
// relayed_from): the network's, which the protocol leaves alone. A runtime's: a port (aux; 0: none) and an IPv4
// address (aux2); the simulation's: port 1 when the network knows the client's place, 0 not.
struct Carried {
	int32_t port = 0;
	uint32_t ipv4 = 0;
};
inline void set_carried(MsgHeader &h, const Carried &c)
{
	h.aux = c.port;
	h.aux2 = c.ipv4;
}
inline Carried carried_of(const MsgHeader &h)
{
	return Carried{ h.aux, h.aux2 };
}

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
	int32_t done = NO_STATE;	// the step of the state it holds (-1: the empty state; NO_STATE: none)
	// the start state of the earliest step its shard must make, as it works it out (NO_STATE: none), and whether its
	// shard must start over (hold_rule.h: must_start_over)
	int32_t start_state = NO_STATE;
	bool must_start_over = false;
	bool catching = false;		// it is catching up: not the one of its shard to push (catching_up, pushers.h)
	int32_t tokens = 0;		// the generated tokens it holds, in order from the first: its client's polls carry
					// it those after (PollData::tokens)
	bool over = false;		// the request is over at the node (its client had every token: Drop), nothing else
					// said: told on, so that the nodes its client did not reach learn it too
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

std::vector<char> pack_record(const NodeRecord &r, const std::vector<ValueName> &names = {});
bool unpack_record(const std::vector<char> &d, NodeRecord &r, std::vector<ValueName> &names);
std::vector<char> pack_names(const std::vector<ValueName> &names);
bool unpack_names(const std::vector<char> &d, std::vector<ValueName> &names);
// K_PULL's data: int32 how many, then each: uint8 the kind, uint8 the all-reduce, uint8 how (PullMode), uint8 the
// slice, int32 at, int32 step, and for WANT_THESE uint16 the value's pieces, uint16 the first its bitmap is of,
// uint16 the bitmap's bytes and the bitmap, a bit a piece from that one on. Names alone (pack_names) are
// questions.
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
std::vector<char> pack_wants(const std::vector<PullItem> &wants);
bool unpack_wants(const std::vector<char> &d, std::vector<PullItem> &wants);
// A poll's data: the node's place in the request's order of succession (int32, -1: not told: protocol/succession.h);
// the tokens the client has from the first the node's record says it lacks (int32 its number, int32 how many, then
// int32 each); the nodes it asks of (int32 how many, then int32 each); the holders it tells of its shard's checkpoints
// (int32 how many, then int32 step and int32 node each)
// A poll carries at most this many tokens (512 bytes): a node that lacks more has the rest in the polls after
constexpr size_t POLL_TOKENS_MOST = 128;
// A poll asks of at most this many nodes (PollData::about), and the record that answers it tells of as many
// (NodeRecord::heard)
constexpr size_t ABOUT_MOST = 64;
// What the client tells on of the nodes' records, which the neighbours do not hear (docs/protocol.md): of each stage,
// the least step its shards use the values after (used_after: the lower of a shard's front and its start state) and
// its farthest front; the shards that must start over (int32 how many stages, then int32 each two; int32 how many
// shards, then int32 each)
struct StageFronts {
	int32_t used_after = -1;
	int32_t farthest_front = -1;
	bool operator==(const StageFronts &) const = default;
};
struct PollData {
	int32_t place = -1;
	int32_t tokens_from = 0;
	std::vector<int32_t> tokens;
	std::vector<int> about;
	std::vector<std::pair<int32_t, int>> holders;	// (step, node), the farthest step first
	std::vector<StageFronts> stages;	// by stage (none: not told)
	std::vector<int32_t> shards_must_start_over;
};
std::vector<char> pack_poll(const PollData &p);
bool unpack_poll(const std::vector<char> &d, PollData &p);
std::vector<char> pack_request(const Request &r);
bool unpack_request(const std::vector<char> &d, Request &r);
// In an assignment, by request: the node that stays on the shard the assigned node leaves, and
// how far that node's state is as its record said (the step of the state it holds).
struct StayingNode {
	uint32_t req_id = 0;
	int32_t node = -1;
	int32_t done = NO_STATE;
	bool operator==(const StayingNode &) const = default;
};
// Assign's one order of how far nodes' states of a request are (the model's Rank): a is farther on than b: a later
// state; as far and a lower node number. The client keeps on a shard the farthest of the nodes that hold a state
// (Assignments::movable), and a node leaves its shard only for one farther on than itself (Membership::refuses): both by
// this one order, so the farthest node of a shard never leaves.
inline bool farther(const StayingNode &a, const StayingNode &b)
{
	if (a.done != b.done)
		return a.done > b.done;
	return a.node < b.node;
}
// Assign's guard, who stays on a shard, one rule for the client that assigns (Assignments::possible_moves) and for a
// node that would take a client's role over (Membership::spare): for each request some of the shard's nodes hold a
// state of (goods: one for each such node and request), the farthest of those (farther), which is what an assignment
// tells the leaving node it leaves its state to (keep); with none, the lowest-numbered of the shard's ready nodes, or
// of its loading ones when none is ready (lowest). Every other node of the shard can leave it.
struct ShardStayers {
	std::vector<StayingNode> keep;
	int lowest = -1;
	bool stays(int n) const;
};
ShardStayers stayers_of(const std::vector<StayingNode> &goods, const std::vector<int> &ready, const std::vector<int> &loading);
std::vector<char> pack_keep(const std::vector<StayingNode> &keep);
bool unpack_keep(const std::vector<char> &d, std::vector<StayingNode> &keep);
// A whole state (a checkpoint, a snapshot): what a request's state after a step is made of, with
// tokens: int32 the prompt's steps, int32 the last step, int32 the position after the step, int32 n,
// n x (int32 step, int32 token); int32 v, v values (a state given: those the giver made and keeps, transfer_values; a
// checkpoint: none), each uint8 kind, allreduce, slice, flags (1 final, 2 again), int32 at, step, pos, T,
// uint32 bytes, its bytes; then the compute side's blob.
struct SnapshotValue {
	ValueName n;
	int32_t pos = 0, T = 0;
	bool final = false, again = false;
	std::vector<char> data;
};
struct Snapshot {
	int32_t M = -1, last = -1, n_past = 0;
	std::vector<std::pair<int32_t, int32_t>> tokens;	// (step, token)
	std::vector<SnapshotValue> vals;
	std::vector<char> blob;					// the compute side's
};
std::vector<char> pack_snapshot(const Snapshot &s);
bool unpack_snapshot(const std::vector<char> &d, Snapshot &s);
bool snapshot_whole(const std::vector<char> &d);	// its header, tokens and values are there (not the state's bytes)
std::vector<char> pack_inner(const Msg &m);	// K_RELAY's data: the header (bytes set) and the data
bool unpack_inner(const std::vector<char> &d, Msg &m);

}	// namespace protocol
