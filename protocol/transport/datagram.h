// The protocol's two datagrams: the general one, which always carries its sender's evidence and may carry asks and
// answers, and the piece datagram, which carries one piece of a value and nothing else. There are no sessions, sequence
// numbers or acknowledgements: a missing value is asked for again, a value that came twice is stored once.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "device/network.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"

namespace protocol {

// An ask for bytes [off, off + len) of a value (len 0: a window's bytes from off, Timing::window).
// ready: serve it only if the value is held now, in memory or in storage; if it is not, drop the ask: do not keep it,
// do not make the value. So a node can look for a value among the nodes that may hold it while its ask waits at the
// node that will make it.
// of: what the value is wanted for (Class).
// lost: the asker has evidence that these bytes were lost on their way (what was sent after them arrived, and a jitter
// span went by): they are sent again, however recently they left.
struct Ask {
	Name name;
	uint32_t off = 0, len = 0;	// len: below 2^28 (on the wire its top bits carry lost, of and ready)
	bool ready = false;
	Class of = Class::step;
	bool lost = false;
	bool operator==(const Ask &) const = default;
};

// What a node says of a value it was asked for, in the datagram that answers the ask. One of three: it does not hold
// the value; it holds it, in memory or in storage, with `ahead` bytes of the ask's class queued on its uplink before
// it; or it holds it and what leaves next in that class, this value or one before it, is still being read from storage
// (reading). That it is sending the value is said by the pieces, not here.
//
// The asker chooses among holders by it: a node that does not hold the value is not asked again in this round; one
// that, from one answer to the next, neither sent a piece nor reports fewer bytes ahead is asked after the others. A
// read is not compared: it always ends, if only because the storage is wiped.
//
// kept: it does not hold the value and keeps the ask: it will send the value once it has it, without being asked again.
// Having heard the ask does not mean that.
struct Answer {
	Name name;
	bool held = false;
	uint32_t ahead = 0;	// bytes; when held, below 2^32 - 3 (above: the wire's codes for the other cases)
	bool reading = false;
	bool kept = false;
	bool operator==(const Answer &) const = default;
};

// "As before": sent in place of repeating one by one the asks the sender has left with the receiver and the receiver
// confirmed keeping (Answer::kept): their count, and the xor of their names' digests (name_digest). The receiver
// computes both over what it keeps for the sender at that moment. Equal: each of those asks counts as repeated, and the
// answer says `same`. Different: nothing changes, the answer says so, and the sender repeats the asks one by one, each
// answered like any ask. Either answer carries the digest it answers.
struct AsBefore {
	uint16_t count = 0;
	uint32_t digest = 0;
	bool operator==(const AsBefore &) const = default;
	struct Answer {
		bool same = false;
		uint32_t digest = 0;
		bool operator==(const Answer &) const = default;
	};
};
uint32_t name_digest(const Name &n);

// Bytes [off, off + bytes.size()) of a value of `total` bytes. With parity n > 0 it carries instead the parity of the
// value's n pieces from off: their xor, as long as the first of them (the value's last piece may be shorter and counts
// as padded with zeros). Any one of the n pieces is the parity xor the others; the parity of one piece is that piece.
struct Piece {
	Name name;
	uint32_t off = 0, total = 0;
	std::vector<char> bytes;
	uint8_t parity = 0;
	bool operator==(const Piece &) const = default;
};

// Identifies a process: its incarnation (a node's is one more at each start and is kept in its storage; a requester's
// is 0) and a random draw, so that no two processes share a Life even when a wiped storage hands out an incarnation
// again.
struct Life {
	uint32_t incarnation = 0, draw = 0;
	auto operator<=>(const Life &) const = default;
};

// The sender's Life and its clock's reading. A device's clock may go back when it restarts; a node's stamps, ordered by
// incarnation first, never do. An echo is a reading of the receiver's clock only if it carries the receiver's Life.
struct Stamp {
	Life life;
	uint64_t t = 0;		// 0: none
	auto operator<=>(const Stamp &) const = default;
};

// A node's entry in the roster: where it is and what it holds, as the node itself said, versioned by (life, seq): of
// two entries for a node the later one stands. About its storage it says everything, each shard's weights and each
// stage's tables (OffLayout); about the values it holds from shards it left it may say less.
struct Listing {
	int32_t node = -1;
	Life life;
	uint32_t seq = 0;		// version within that life: one more each time the fields below change
	int32_t shard = -1;		// the shard it is on (-1: none)
	OffLayout storage;		// how its storage differs from the layout
	// The shards it has left and still holds a request's values from, ascending: values it made there with a KV
	// cache it has since dropped. Only the last left_most it left: of earlier ones it says nothing, so values it
	// alone holds from them are made again, which costs time and nothing else.
	std::vector<int32_t> left;
	bool later_than(const Listing &o) const { return life != o.life ? life > o.life : seq > o.seq; }
	bool operator==(const Listing &) const = default;
};
// listing_bytes: an entry's size in a datagram. listings_most: a datagram counts its entries in one byte. left_most:
// the most shards an entry lists as left.
size_t listing_bytes(const Listing &e);
constexpr size_t listings_most = 255;
constexpr size_t left_most = 12;
// An entry's digest, over its bytes as a datagram carries them. A roster's digest is the xor of its entries'.
uint64_t listing_digest(const Listing &e);

// What the sender says of its lane: the request it computes (none: it computes none) and how far it is. A requester's
// section is about its own request: that it has it, and how many tokens it has.
struct Section {
	RequestId request;
	LaneRecord rec;
	bool operator==(const Section &) const = default;
};

constexpr size_t requests_most = 3;	// the most requests one datagram reports on

struct Datagram {
	int32_t from = -1;
	Stamp stamp;			// the sender's
	Stamp echo;			// the receiver's stamp the sender last heard (t 0: none)
	Self self;			// a node's
	Section section;
	// The requests reported on, each once. From a node: one in rotation, then the one it computes and the one the
	// receiver computes; to a requester, that requester's. From a requester: its own.
	std::vector<RequestSaid> requests;
	// One past the highest request number the sender knows, sent whether or not `requests` is empty: the least
	// number a requester may pick next. 0, to a requester: the node has heard no other node yet and cannot tell.
	uint32_t next = 0;
	uint64_t roster = 0;		// the digest of the sender's roster
	std::vector<Listing> entries;	// roster entries the receiver may lack, the most recently changed first
	bool asking = false;		// an ask: the receiver answers with at least one datagram
	bool meeting = false;		// ... and it opens a meeting: the answer carries the ago column below
	// How long ago each node was last known alive, as the sender has it when it sends: one byte per node from
	// ago_from on, in units of ago_unit, rounded up; ago_unknown: unknown, or longer than a byte can say. A
	// meeting's answer carries a column and so does the reply to that answer, each as many nodes as fit one
	// datagram.
	uint16_t ago_from = 0;
	std::vector<uint8_t> ago;
	std::vector<Ask> asks;
	std::vector<Answer> answers;	// one for each value the datagram being answered asked for
	std::optional<AsBefore> as_before;	// stands for the asks the sender has left with the receiver
	std::optional<AsBefore::Answer> as_before_answer;	// the reply to an as_before
	bool operator==(const Datagram &) const = default;
};

// The most bytes in a datagram: the smallest MTU less the IP and UDP headers.
constexpr size_t datagram_bytes = device::min_mtu - device::ip_udp_header_bytes;
// The bytes of a value in each piece; the value's last piece may have fewer.
constexpr uint32_t piece_bytes = (uint32_t)device::piece_bytes;
// The ago column (Datagram::ago). ago_unit: its unit, ns. ago_unknown: the code for unknown. ago_most: the most nodes
// in one datagram, as many as a piece has bytes. ago_head_bytes: what the column takes besides, for ago_from and its
// count.
constexpr uint64_t ago_unit = 25'000'000;
constexpr uint8_t ago_unknown = 255;
constexpr size_t ago_most = device::piece_bytes, ago_head_bytes = 4;
// The most a datagram's header may take when asks follow it: a piece's worth of bytes is left for them.
constexpr size_t header_most = datagram_bytes - piece_bytes;
// pieces_of: how many pieces a value of `total` bytes has (an empty value has one, empty). piece_len: the size of its
// piece at `off`.
constexpr uint32_t pieces_of(uint32_t total) { return total == 0 ? 1 : (uint32_t)(((uint64_t)total + piece_bytes - 1) / piece_bytes); }
constexpr uint32_t piece_len(uint32_t total, uint32_t off) { return std::min(piece_bytes, total - std::min(off, total)); }
// The offsets of the pieces an ask covers in a value of `total` bytes, at least one: from the ask's offset, rounded
// down to a piece boundary, for its length (0: `window` bytes). An offset past the value's end asks from its start.
std::vector<uint32_t> pieces_asked(const Ask &a, uint32_t total, uint32_t window);
Piece piece_at(const Name &n, const std::vector<char> &bytes, uint32_t off);
std::vector<Piece> pieces_asked(const Ask &a, const std::vector<char> &bytes, uint32_t window);
// The parity of the `count` pieces from off. off must be a piece boundary and all `count` pieces within the value.
Piece parity_at(const Name &n, const std::vector<char> &bytes, uint32_t off, uint32_t count);
// Whether a parity is consistent with the value it names: its offset is a piece boundary, every piece it covers is
// within the value, and it is as long as the first of them.
bool parity_fits(const Piece &parity);
// Piece k of a parity's run, rebuilt from the others. bytes: the value as far as it has arrived, zeros elsewhere; the
// result is right when k is the only piece of the run that is missing.
std::vector<char> restored(const Piece &parity, const std::vector<char> &bytes, uint32_t k);

// The group's identity: a digest of what all its nodes must agree on (the layout, the terms, the agreed timings) and of
// the wire format's version. Every datagram begins with it, and bytes that begin otherwise are no datagram: a node of
// another group looks absent, which can leave a request unfinished but never finished wrong.
uint32_t group_identity(const Layout &layout, const Terms &terms, const Timing &times);

std::vector<char> encode(const Datagram &d, uint32_t group);
bool decode(const std::vector<char> &bytes, uint32_t group, Datagram &d);	// false: not a datagram of this group
// Whether what a datagram says is of the layout: each name it asks for or answers of is one of the layout's values
// (Graph::of_layout), and what it says of a node's shards, its sender's and each roster entry's, is within the layout's
// (the one it is on, those its storage holds besides, those it left). A datagram of the group that is not, is dropped.
bool of_layout(const Layout &l, const Graph &graph, const Datagram &d);
// The encoded size of a datagram; and the sizes of a name, an ask, an answer (plus one byte for their count when there
// are any), an as_before and its answer.
size_t header_size(const Datagram &d);
constexpr size_t name_bytes = 20, ask_bytes = name_bytes + 8, answer_bytes = name_bytes + 4, as_before_bytes = 6, as_before_answer_bytes = 5;

// Answers in a datagram whose header is there: the bytes so many take, and as many of them as fit, put in it.
size_t answers_size(size_t answers, bool as_before);
void put_answers(Datagram &d, std::vector<Answer> &&answers, const std::optional<AsBefore::Answer> &as_before);

// A piece travels in a datagram of its own with no stamp, no echo and nothing its sender says. A value is what its name
// says, whoever sends it, so a piece is no word of its sender, and receiving one is not hearing from that node (the ask
// for the pieces is answered separately, and that answer is). It begins with piece_identity, which no general datagram
// begins with; then the sender, the value's name, the piece's offset, the value's total, the parity count, and the
// piece's bytes to the end.
constexpr uint32_t piece_identity(uint32_t group) { return group ^ 0x6b6c7562; }
constexpr size_t piece_head_bytes = 4 + 4 + name_bytes + 9;
static_assert(piece_head_bytes + piece_bytes <= datagram_bytes);
std::vector<char> encode_piece(const Piece &p, int32_t from, uint32_t group);
// False: not a piece datagram of this group. from: the sender it names.
bool decode_piece(const std::vector<char> &bytes, uint32_t group, Piece &p, int32_t *from = nullptr);
// The kind of the value a piece datagram carries (nullopt: not a piece datagram). The simulator accounts traffic by it.
std::optional<Kind> piece_kind(const std::vector<char> &bytes, uint32_t group);

// Encoded sizes. head_bytes: a datagram with no asks, no roster entries and no section (group, from, the stamps, self,
// the roster's digest, the counts). section_bytes: the section (the request and the record).
constexpr size_t head_bytes = 56, section_bytes = 28;
// said_bytes: one request reported. requests_bytes: all of them, with their count and `next`.
constexpr size_t said_bytes = 12;
inline size_t requests_bytes(const Datagram &d) { return d.requests.empty() && !d.next ? 0 : 5 + said_bytes * d.requests.size(); }
// storage_bytes: Self::storage; nothing when it equals the layout, else `lacks`, the byte count of `more` and `more`
// itself, with no_tables before `more` when it is nonzero. listings_bytes: the roster entries carried, with their
// count.
constexpr size_t off_layout_bytes = 4 + 1, tables_lacked_bytes = 4;
inline size_t storage_bytes(const OffLayout &o)
{
	return o == OffLayout{} ? 0 : off_layout_bytes + (o.no_tables ? tables_lacked_bytes : 0) + o.more.size();
}
inline size_t listings_bytes(const std::vector<Listing> &entries)
{
	size_t n = entries.empty() ? 0 : 1;
	for (const Listing &e : entries)
		n += listing_bytes(e);
	return n;
}

// The largest header without asks or roster entries (the section, the most requests, the largest layout, the fullest
// storage report) is within header_most, and leaves room for a full ago column.
constexpr size_t header_least_most = head_bytes + section_bytes + 5 + said_bytes * requests_most + off_layout_bytes + tables_lacked_bytes + shards_most / 8;
static_assert(header_least_most <= header_most && header_least_most + ago_head_bytes + ago_most <= datagram_bytes);

}	// namespace protocol
