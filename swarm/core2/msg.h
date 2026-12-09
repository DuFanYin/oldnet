// The messages of the protocol core (the design notes, section 13.3): nine kinds on the
// 64-byte header of swarm/net/wire.h. Every message about a conversation carries it (seq) and the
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

enum Kind : uint16_t {		// MsgHeader::type (above the old core's, which go when it goes)
	K_REQUEST = 100,	// a client (or a node of group 0, in answer) -> a node of group 0: the
				// conversation's prompt, how many tokens to generate, the segment length, and
				// the tokens the client has (pack_request)
	K_VALUE,		// a value, pushed or in answer: its name in the header (value_name), its bytes
	K_ASK,			// names wanted (pack_names); flags ASK_VIA: answer through the node in `from`
	K_RECORD,		// a node's record (pack_record); flags say why it is told (REC_*)
	K_POLL,			// a client -> every node, every ask period: step = the poll's number, carried
				// back by the answer (a record, REC_POLL)
	K_ASSIGN,		// a client -> a node: read seat `to`; gen = the version of the node's record
				// the client saw; pos = a node to copy the share from (-1: the node stores it);
				// data: per conversation, the node that stays on the seat it leaves (pack_keep)
	K_SNAPREQ,		// a node -> the nodes of its own seat: send me the whole state
	K_SNAPSHOT,		// the state: to = the seat, step = the last step done, pos = its position;
				// data: int32 the prompt's steps, int32 the last step, int32 n, n x (int32
				// step, int32 token): the tokens the sender has; then the compute side's blob
	K_RELAY,		// pass the message inside on to node pos (the header and data of it)
};

enum ValueKind : uint8_t {
	V_TOKEN = 1,	// Y(i): the token step i gives (no data: the step gives none, a prompt's segment
			// before its last); at = 0. gen in the header: the round in which the sender
			// knows the last group to have done the step (0: not known)
	V_HIDDEN,	// H(g, i): what group g hands on after step i; at = g. Data: int32 the prompt's
			// steps, int32 the last step, int32 x T the step's tokens, then the bytes;
			// FINAL in flags
	V_PART,		// A(q, j, i): seat q's part at sync j of step i; at = q. A partial sum; at the
			// last group's last sync of a step whose head runs, the best token of the
			// seat's rows and its logit (the "sum" is the best of them)
	V_REQ,		// the request itself (asked for by a node of group 0 that lacks it)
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

constexpr uint16_t ASK_VIA = 1;
// why a record is told (K_RECORD's flags)
constexpr uint16_t REC_PERIODIC = 0;	// every ask period, to the neighbours
constexpr uint16_t REC_POLL = 1;	// a client's poll answered: step = the poll's number
constexpr uint16_t REC_NO = 2;		// asked for values it has not: the names follow the record
constexpr uint16_t REC_REFUSE = 3;	// an assignment not taken: to = the seat it named
constexpr uint16_t REC_OF = 4;		// another node's record passed on: pos = the node it is of
constexpr uint16_t REC_VERSIONS = 5;	// not a record: the versions of the records the sender has,
constexpr uint16_t REC_VERSIONS2 = 6;	// by node (anti-entropy; 2: in answer, not answered again)

constexpr int32_t NO_STATE = INT32_MIN;	// a conversation's last step done, of a node without its state
constexpr int32_t NO_TOKEN = -1;

// a conversation's part of a record
struct Said {
	uint32_t conv = 0;
	uint64_t round = 0;
	int32_t done = NO_STATE;	// the last step done (-1: the empty state)
	bool usable = false;		// its state can go on (the model's definition)
};

struct Record {
	int32_t seat = -1;
	bool ready = false;
	uint32_t ver = 0;		// incarnation << 20 | changes of seat or readiness
	uint32_t counter = 0;		// of the records this node told: an older one is not taken
	std::vector<int32_t> stores;	// told to clients only
	std::vector<Said> convs;
};

struct Request {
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
std::vector<char> pack_keep(const std::vector<std::pair<uint32_t, int32_t>> &keep);
bool unpack_keep(const std::vector<char> &d, std::vector<std::pair<uint32_t, int32_t>> &keep);
std::vector<char> pack_inner(const Msg &m);
bool unpack_inner(const std::vector<char> &d, Msg &m);
