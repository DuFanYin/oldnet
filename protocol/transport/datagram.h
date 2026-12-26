// The two datagrams of the protocol: the one it says everything in, and the one that carries a piece of a value and
// nothing else (encode_piece). Every one of the first carries
// the sender's evidence: its stamp, the last stamp of the receiver's it heard (its echo: the receiver knows how old what
// follows is), what it tells of itself, and a section: the request its lane computes and its record of it (a requester's:
// its request, and the tokens it has). And the digest of its roster (who is where: protocol/evidence/roster.h),
// with the entries of it the receiver may lack. Besides, an ask carries the names asked (none: tell me of yourself), an
// answer what is said of each.
// Nothing is a session: no sequence numbers, no acknowledgements. A value still missing is asked again; a value that
// came twice is put once.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "device/network.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"

namespace protocol {

// bytes [off, off + len) of a value (len 0: up to its end). ready: only if the node asked holds the value now (in its
// storage too: read, then given): it gives it, or does nothing of the ask (it keeps none, and makes nothing for it). So a value can be looked for, by name, of
// nodes that may hold it while its ask waits with the node that is to make it, and comes of one of them at most. of: what
// the value is wanted for (Class). lost: its asker has evidence that these bytes were lost on their way to it (what
// was given after them came, and a jitter's span went by): they are given again however lately they left (Uplink::give)
struct Ask {
	Name name;
	uint32_t off = 0, len = 0;	// (len: under 2^28)
	bool ready = false;
	Class of = Class::step;
	bool lost = false;
	bool operator==(const Ask &) const = default;
};

// What a node says of a value it was asked for, in the datagram that answers the ask, one of three: it does not hold it;
// it holds it, in its memory or its storage, and so many bytes of the ask's class are to leave by its link up before it
// (ahead); or (reading) what is next to leave of that class, the value or one before it, is still being read of its
// storage. (That it gives the value a piece of it says.) Who asked goes by it (Fetch::answered): of a node that does not
// hold the value it is asked no more in this turn; and one that holds it and, from one answer to the next, neither gave
// a piece of it nor says fewer bytes before it, is asked after the others. A read is not compared: it ends, if only in
// the storage being emptied.
//
// kept: it does not hold it, and keeps the ask as it says so: it gives the value once it has it, asked no more
// (Giving::answer). That it heard the ask is not that
struct Answer {
	Name name;
	bool held = false;
	uint32_t ahead = 0;	// (held: under 2^32 - 3)
	bool reading = false;
	bool kept = false;
	bool operator==(const Answer &) const = default;
};

// "As before": what a node says in place of saying again, one by one, the asks it left with the node it speaks to and
// that one said it keeps (Answer::kept): how many they are, and the digest of their names (name_digest, of each; their
// xor). The node asked reckons the two of what it keeps for the sender, as it is then. The same: it keeps each of them
// as if it had been said again, and answers so, with the digest it answers to. Other: it does nothing, and answers
// that; they are said one by one next, and each answered as any ask is (Asking::as_before; Node::answer)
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

// bytes [off, off + bytes.size()) of a value of `total` bytes. Or, with parity n > 0, none of its bytes but the parity
// of its n pieces from off: their xor, as long as the first of them (the value's last piece may be shorter: what it
// lacks counts as zeros). Any one of the n is the parity less the others (restored); of one piece, it is the piece
struct Piece {
	Name name;
	uint32_t off = 0, total = 0;
	std::vector<char> bytes;
	uint8_t parity = 0;
	bool operator==(const Piece &) const = default;
};

// A process's life: its incarnation (a node's one more each time its process starts, which its storage keeps; a
// requester's 0) and a draw of its own, so that no two processes have the same, though a storage wiped gives an
// incarnation again
struct Life {
	uint32_t incarnation = 0, draw = 0;
	auto operator<=>(const Life &) const = default;
};

// A stamp: the sender's life and its clock in it. A device's clock goes back as it restarts; a node's stamps, by its
// incarnation first, never do. An echo is of the receiver's clock only if it is of the receiver's life
struct Stamp {
	Life life;
	uint64_t t = 0;		// 0: none
	auto operator<=>(const Stamp &) const = default;
};

// A node's entry in the roster (protocol/evidence/roster.h): where it is and what it holds, as it said itself, by
// its own count of what it said in its life. Of a node's two the later stands: by the life, then by the count. Of its
// storage it says all, a shard's weights and a stage's tables each by itself (OffLayout); of the values it holds of
// shards it left it may say less
struct Listing {
	int32_t node = -1;
	Life life;
	uint32_t seq = 0;		// its count of its entries in that life: one more each time what follows is other
	int32_t shard = -1;		// the shard it is on (-1: none)
	OffLayout storage;		// what its storage holds of the shards' weights and of the tables, where not as the layout
	// the shards it is on no more and holds a request's values of, ascending: what it made there with a KV cache it
	// let go of since. The last it left, left_most at most: of those before them it says nothing, so what it alone holds
	// of them is made again, which costs time and nothing else
	std::vector<int32_t> left;
	bool later_than(const Listing &o) const { return life != o.life ? life > o.life : seq > o.seq; }
	bool operator==(const Listing &) const = default;
};
// the bytes an entry takes in a datagram, and at most as many entries as a datagram's one byte counts
size_t listing_bytes(const Listing &e);
constexpr size_t listings_most = 255;
constexpr size_t left_most = 12;
// an entry's digest: of its bytes as a datagram carries them. A roster's is the xor of its entries'
uint64_t listing_digest(const Listing &e);

// what the sender says of its lane: the request it computes (none: it computes none), and how far it is. A requester's is of
// its request: that it has it, and the tokens it has
struct Section {
	RequestId request;
	LaneRecord rec;
	bool operator==(const Section &) const = default;
};

constexpr size_t requests_most = 3;	// the requests a datagram speaks of at most

struct Datagram {
	int32_t from = -1;
	Stamp stamp;			// the sender's
	Stamp echo;			// the receiver's the sender last heard (t 0: none)
	Self self;			// a node's
	Section section;
	// The requests a node speaks of, each once (Node::speak_of): one in its turn,
	// then the one it computes and the one the receiver does; to a requester, its own. A requester speaks of its own
	std::vector<RequestSaid> requests;
	// ... and, whether it speaks of any or not, one past the greatest number of any request it knows of: the least a
	// requester may take for its next (0, to a requester: it has not heard another node yet, and does not know)
	uint32_t next = 0;
	uint64_t roster = 0;		// the digest of the sender's roster
	std::vector<Listing> entries;	// entries of its roster, the latest changed first: those the receiver may lack
	bool asking = false;		// an ask: answered at least with a datagram back
	bool meeting = false;		// ... that begins a meeting: answered with the column below
	// How long ago each node was last known alive (Evidence::alive_at), as its sender has it as it sends, of the nodes
	// from ago_from on, a byte each: in ticks of ago_unit, rounded up; ago_unknown: longer than that says, or not known.
	// A meeting's answer has it and the word back to that (Peers::met_answers), a datagram's part at a time
	uint16_t ago_from = 0;
	std::vector<uint8_t> ago;
	std::vector<Ask> asks;
	std::vector<Answer> answers;	// of the values the datagram it answers asked for, each once
	std::optional<AsBefore> as_before;	// of the asks its sender left with the receiver, in place of each
	std::optional<AsBefore::Answer> as_before_answer;	// ... what is said to the datagram that said so
	bool operator==(const Datagram &) const = default;
};

// a datagram's bytes at most: the smallest MTU's, less the IP and UDP headers
constexpr size_t datagram_bytes = device::min_mtu - device::ip_udp_header_bytes;
// a value's pieces: the bytes of each datagram that carries one, the last fewer (the network's: device/network.h)
constexpr uint32_t piece_bytes = (uint32_t)device::piece_bytes;
// a column of how long ago each node was last known alive (Datagram::ago): the unit, ns; what says none; and the nodes a
// datagram tells of at most, as many as a piece has bytes; and what the column takes besides, its place and its count
constexpr uint64_t ago_unit = 25'000'000;
constexpr uint8_t ago_unknown = 255;
constexpr size_t ago_most = device::piece_bytes, ago_head_bytes = 4;
// what a datagram's header takes at most where asks are to follow it: as many bytes as a piece's are left for them
constexpr size_t header_most = datagram_bytes - piece_bytes;
// how many pieces a value of `total` bytes is (one at least: an empty value's, of no bytes), and the bytes of its piece
// at `off`: wherever pieces are counted or measured
constexpr uint32_t pieces_of(uint32_t total) { return total == 0 ? 1 : (uint32_t)(((uint64_t)total + piece_bytes - 1) / piece_bytes); }
constexpr uint32_t piece_len(uint32_t total, uint32_t off) { return std::min(piece_bytes, total - std::min(off, total)); }
// the pieces of a value of `total` bytes an ask asks for, by their offsets (one at least): from its offset (a piece's),
// its length's bytes (0: `window` bytes); an offset past the value's end asks from its start
std::vector<uint32_t> pieces_asked(const Ask &a, uint32_t total, uint32_t window);
Piece piece_at(const Name &n, const std::vector<char> &bytes, uint32_t off);
std::vector<Piece> pieces_asked(const Ask &a, const std::vector<char> &bytes, uint32_t window);
// the parity of the `count` pieces from off (a piece's offset; all of them the value's)
Piece parity_at(const Name &n, const std::vector<char> &bytes, uint32_t off, uint32_t count);
// A parity's pieces are of the value it says (its offset a piece's, each of its pieces one of the value's, its bytes as
// many as the first of them)
bool parity_fits(const Piece &parity);
// The piece k of a parity's run, by the others: `bytes` the value's as far as it came, zeros where it did not (so that
// with k alone missing of the run, they are the others')
std::vector<char> restored(const Piece &parity, const std::vector<char> &bytes, uint32_t k);

// the request, as a value: its requester and number, n_gen, chunk_len, the prompt's length and tokens, int32 each
std::vector<char> encode_request(const Request &r);
bool decode_request(const std::vector<char> &b, Request &r);

// The group's identity: a digest of what all its nodes must agree on (the layout, the group's terms, the timetable's
// agreed numbers) and of this datagram's form. Every datagram begins with it, and bytes that begin otherwise are no
// datagram: a node of another group is as one that is not there, which leaves a request not done, never done wrong
uint32_t group_identity(const Layout &layout, const Terms &terms, const Timing &times);

std::vector<char> encode(const Datagram &d, uint32_t group);
bool decode(const std::vector<char> &bytes, uint32_t group, Datagram &d);	// false: not one of the group's
// the bytes a datagram takes; of them, an ask's and an answer's (and a byte for the answers' count, where there are any)
size_t header_size(const Datagram &d);
constexpr size_t name_bytes = 20, ask_bytes = name_bytes + 8, answer_bytes = name_bytes + 4, as_before_bytes = 6, as_before_answer_bytes = 5;

// A piece of a value goes in a datagram of its own, which carries the piece and nothing else: no stamp, no echo,
// nothing its sender tells. A value is what its name says, whoever gives it and whatever becomes of that one; so a
// piece is no word of its sender, and one that came is not its sender heard (who asks for the pieces asks to be
// answered, and that answer is). It begins with the group's other identity, which no datagram of the first kind begins
// with; then who sends it, the value's name, the piece's offset, the value's total and the parity's count, and the
// piece's bytes to the datagram's end
constexpr uint32_t piece_identity(uint32_t group) { return group ^ 0x6b6c7562; }
constexpr size_t piece_head_bytes = 4 + 4 + name_bytes + 9;
static_assert(piece_head_bytes + piece_bytes <= datagram_bytes);
std::vector<char> encode_piece(const Piece &p, int32_t from, uint32_t group);
// false: no such datagram of the group's. from: who it says sent it
bool decode_piece(const std::vector<char> &bytes, uint32_t group, Piece &p, int32_t *from = nullptr);
// the kind of value one says it is of (none: it does not begin as one): what a simulation charges it by
std::optional<Kind> piece_kind(const std::vector<char> &bytes, uint32_t group);

// ... of a datagram with no ask and no entry of the roster, but its section (the group, from, the stamps, self, the
// roster's digest, the counts); of the section (the request, the record)
constexpr size_t head_bytes = 56, section_bytes = 28;
// ... of the requests it speaks of: their count, the number past the greatest it knows of, and each
constexpr size_t said_bytes = 12;
inline size_t requests_bytes(const Datagram &d) { return d.requests.empty() && !d.next ? 0 : 5 + said_bytes * d.requests.size(); }
// ... of what a node tells of its storage (Self::storage), nothing of one that is as the layout has it: the shards it
// lacks, how many bytes follow of those it holds besides, and those, a bit a shard; before them, of one that lacks
// tables, the stages it lacks them of; and of the roster's entries it carries (their count, and each)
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

// (a header with its section and the requests it speaks of, of the most shards a layout has, with a storage that says
// the most, is within what a header takes at most; and a column of the most nodes has room beside it)
constexpr size_t header_least_most = head_bytes + section_bytes + 5 + said_bytes * requests_most + off_layout_bytes + tables_lacked_bytes + shards_most / 8;
static_assert(header_least_most <= header_most && header_least_most + ago_head_bytes + ago_most <= datagram_bytes);

}	// namespace protocol
