// The messages of the protocol core (the design notes): ten kinds on the 64-byte header of
// swarm/net/wire.h. Every message about a conversation carries it (seq) and the
// sender's round of it (round): a node that sees a greater round than its own takes it.
//
// A value has a name: what it is, where it is made, at which step. The same name is the same
// bits whoever computed it and in whichever round, so a value is taken from anyone who has it.
#pragma once
#include <compare>
#include <cstdint>
#include <cstring>
#include <vector>

#include "swarm/net/wire.h"

enum Kind : uint16_t {		// MsgHeader::type
	K_REQUEST = 100,	// a client (or a node of group 0, in answer) -> a node of group 0: the
				// conversation's prompt, how many tokens to generate, the segment length, and
				// the tokens the client has (pack_request)
	K_VALUE,		// a value, pushed or in answer: its name in the header (value_name), its bytes.
				// A token's: gen = 1 when the last group is known to have done the step in the
				// message's round. A part's or a sum's of the step the sender is computing: aux =
				// that step's syncs that have their sum at the sender (M51; 0 otherwise)
	K_ASK,			// names wanted (pack_names); flags ASK_VIA: answer through the node in `from`
	K_RECORD,		// a node's record (pack_record); flags say why it is told (REC_*)
	K_POLL,			// a client -> every node, every ask period: step = the poll's number, carried
				// back by the answer (a record, REC_POLL)
	K_ASSIGN,		// a client -> a node: read seat `to`; gen = the version of the node's record
				// the client saw; pos = a node to copy the share from (-1: the node stores it);
				// data: per conversation, the node that stays on the seat it leaves and how
				// far that node's record said it is (pack_keep)
	K_SNAPREQ,		// a node -> the nodes of its own seat: send me the whole state
	K_SNAPSHOT,		// the state: to = the seat, step = the last step done; data: a Save
				// (pack_save) with every token the sender has
	K_RELAY,		// pass the message inside on to node pos (the header and data of it)
	K_SAVE,			// a save (M45): seat `to`'s state after step `step`, pushed to the nodes that
				// store the seat's share, or in answer to an asking for V_SAVE; data: a Save
				// (pack_save) with the tokens up to the step
};

enum ValueKind : uint8_t {
	V_TOKEN = 1,	// Y(i): the token step i gives (no data: the step gives none, a prompt's segment
			// before its last); at = 0. gen in the header: 1 when the sender knows the last
			// group to have done the step in the message's round
	V_HIDDEN,	// H(g, i): what group g hands on after step i; at = g. Data: int32 the prompt's
			// steps, int32 the last step, int32 x T the step's tokens, then the bytes;
			// FINAL in flags
	V_PART,		// A(q, j, i): seat q's part at sync j of step i; at = q. A partial sum; at the
			// last group's last sync of a step whose head runs, the best token of the
			// seat's rows and its logit (the "sum" is the best of them)
	V_REQ,		// the request itself (asked for by a node of group 0 that lacks it)
	V_SUM,		// S(g, j, i): the sum of group g's parts at sync j of step i, added in rank order;
			// at = g. It stands for each of the parts: a node asked for a part that has the
			// sum gives the sum
	V_SAVE,		// X(q, i): seat q's save after step i (M45); at = q. Only asked for: the answer
			// is a K_SAVE
};

struct Name {
	uint8_t kind = 0, sync = 0;
	int32_t at = 0, step = 0;
	auto operator<=>(const Name &) const = default;
};

// header fields of a value: flags = kind | sync << 4 | FINAL; to = at; step
constexpr uint16_t FINAL = 0x8000;
inline void set_name(MsgHeader &h, const Name &n, bool final = false)
{
	h.flags = (uint16_t)(n.kind | n.sync << 4 | (final ? FINAL : 0));
	h.to = n.at;
	h.step = (uint32_t)n.step;
}
inline Name value_name(const MsgHeader &h)
{
	return Name{ (uint8_t)(h.flags & 0xf), (uint8_t)((h.flags >> 4) & 0xff), h.to, (int32_t)h.step };
}

// In a "no" (REC_NO), a name's kind with this bit: the node that answers makes such values and its
// state is beyond the point where it made this one. It says so itself: by the step alone the
// asker cannot tell (within a step a node is beyond the syncs that have their sum).
constexpr uint8_t NAME_BEYOND = 0x80;

constexpr uint16_t ASK_VIA = 1;
// why a record is told (K_RECORD's flags)
constexpr uint16_t REC_PERIODIC = 0;	// every ask period, to the neighbours
constexpr uint16_t REC_POLL = 1;	// a client's poll answered: step = the poll's number
constexpr uint16_t REC_NO = 2;		// asked for values it has not: the names follow the record
constexpr uint16_t REC_REFUSE = 3;	// an assignment not taken: to = the seat it named
constexpr uint16_t REC_OF = 4;		// another node's record passed on: pos = the node it is of
constexpr uint16_t REC_VERSIONS = 5;	// not a record: the versions of the records the sender has,
constexpr uint16_t REC_VERSIONS2 = 6;	// by node (anti-entropy; 2: in answer, not answered again)

constexpr int32_t NO_STATE = INT32_MIN;

// A conversation's round: how many times it was started (from 1), and the step it starts from this
// time (its start: -1 is the empty state; a save's step otherwise, M45). Rounds are ordered as
// numbers: by the count, then by the start, so two clients that start over at the same time from
// different steps agree on the greater.
inline uint64_t make_round(uint64_t count, int32_t start) { return count << 32 | (uint32_t)(start + 1); }
inline uint64_t round_count(uint64_t r) { return r >> 32; }
inline int32_t round_start(uint64_t r) { return (int32_t)(uint32_t)r - 1; }	// a conversation's last step done, of a node without its state
constexpr int32_t NO_TOKEN = -1;

// a conversation's part of a record
struct Said {
	uint32_t conv = 0;
	uint64_t round = 0;
	int32_t done = NO_STATE;	// the last step done (-1: the empty state)
	bool usable = false;		// its state can go on (the model's definition)
};

// a save a node holds (M45)
struct SaveSaid {
	uint32_t conv = 0;
	int32_t seat = -1, step = -1;
	bool operator==(const SaveSaid &) const = default;
};

struct Record {
	int32_t seat = -1;
	bool ready = false;
	uint32_t ver = 0;		// incarnation << 20 | changes of seat or readiness
	uint32_t counter = 0;		// of the records this node told: an older one is not taken
	std::vector<int32_t> stores;	// told to clients only
	std::vector<SaveSaid> saves;	// told to clients only
	std::vector<Said> convs;
};

struct Request {
	uint64_t key = 0;		// M46: when the client began the conversation, by its clock; with the
					// conversation's number, the order every node takes conversations in
	int32_t n_gen = 0, seg_len = 64;
	std::vector<int32_t> prompt, have;	// have: the tokens generated so far that the sender has
};

// ---- packing (plain little-endian structs, as the rest of the wire)
struct Writer {
	std::vector<char> d;
	template <class T> void put(const T &x)
	{
		const size_t at = d.size();
		d.resize(at + sizeof(T));
		memcpy(d.data() + at, &x, sizeof(T));
	}
};
struct Reader {
	const char *p;
	size_t left;
	bool ok = true;
	Reader(const std::vector<char> &d, size_t from = 0) : p(d.data() + from), left(d.size() - from) {}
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

std::vector<char> pack_record(const Record &r, const std::vector<Name> &names = {});
bool unpack_record(const std::vector<char> &d, Record &r, std::vector<Name> &names);
std::vector<char> pack_names(const std::vector<Name> &names);
bool unpack_names(const std::vector<char> &d, std::vector<Name> &names);
std::vector<char> pack_request(const Request &r);
bool unpack_request(const std::vector<char> &d, Request &r);
// In an assignment, by conversation: the node that stays on the seat the assigned node leaves, and
// how far that node's state is as its record said (its round, the last step it has done).
struct Keep {
	uint32_t conv = 0;
	int32_t node = -1;
	uint64_t round = 0;
	int32_t done = NO_STATE;
	bool operator==(const Keep &) const = default;
};
std::vector<char> pack_keep(const std::vector<Keep> &keep);
bool unpack_keep(const std::vector<char> &d, std::vector<Keep> &keep);
// A whole state (a save, a snapshot): what a conversation's state after a step is made of, with
// tokens: int32 the prompt's steps, int32 the last step, int32 the position after the step, int32 n,
// n x (int32 step, int32 token), then the compute side's blob.
struct Save {
	int32_t M = -1, last = -1, n_past = 0;
	std::vector<std::pair<int32_t, int32_t>> tokens;	// (step, token)
	std::vector<char> blob;					// the compute side's
};
std::vector<char> pack_save(const Save &s);
bool unpack_save(const std::vector<char> &d, Save &s);
std::vector<char> pack_inner(const Msg &m);	// K_RELAY's data: the header (bytes set) and the data
bool unpack_inner(const std::vector<char> &d, Msg &m);
