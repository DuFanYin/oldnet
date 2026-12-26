// The datagram the protocol says everything in, and the one that carries a piece of a value no step waits for
// and nothing else (encode_bulk). Every one of the first carries
// the sender's evidence: its stamp, the last stamp of the receiver's it heard (its echo: the receiver knows how old what
// follows is), what it tells of itself, and a section a lane: what it is told of the lane and its record in it. A
// requester's has one section, its request's. And the digest of its roster (who is where: protocol/evidence/roster.h),
// with the entries of it the receiver may lack. Besides, an ask carries the names asked (none: tell me of yourself); an answer one piece of a value.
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
// the value is wanted for (Class)
struct Ask {
	Name name;
	uint32_t off = 0, len = 0;	// (len: under 2^29)
	bool ready = false;
	Class of = Class::step;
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

// a requester's section, its request not heard to be in a lane
constexpr uint8_t no_lane = 255;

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
	int32_t shard = -1;		// the shard it is on (-1: none: it holds the coordinator's role)
	OffLayout storage;		// what its storage holds of the shards' weights and of the tables, where not as the layout
	// the shards it is on no more and holds a request's values of, ascending: what it made there with a KV cache it
	// let go of since, checkpoints in its storage that the layout does not have it hold
	std::vector<int32_t> left;
	bool later_than(const Listing &o) const { return life != o.life ? life > o.life : seq > o.seq; }
	bool operator==(const Listing &) const = default;
};
// the bytes an entry takes in a datagram, and at most as many entries as a datagram's one byte counts
size_t listing_bytes(const Listing &e);
constexpr size_t listings_most = 255;
// an entry's digest: of its bytes as a datagram carries them. A roster's is the xor of its entries'
uint64_t listing_digest(const Listing &e);

// what the sender says of a lane
struct Section {
	uint8_t lane = no_lane;
	Told told;
	LaneRecord rec;		// of the admission told says
	bool operator==(const Section &) const = default;
};

struct Datagram {
	int32_t from = -1;
	Stamp stamp;			// the sender's
	Stamp echo;			// the receiver's the sender last heard (t 0: none)
	Self self;			// a node's; a requester's: the coordinator it takes, and nothing else
	std::vector<Section> sections;	// a node's lanes, as many as fit; a requester's request, in the lane it heard it is in
	uint64_t roster = 0;		// the digest of the sender's roster
	std::vector<Listing> entries;	// entries of its roster, the latest changed first: those the receiver may lack
	bool over = false;		// ... to a requester: its request is done, and no node there still takes it as not done
	bool asking = false;		// an ask: answered at least with a datagram back
	bool meeting = false;		// ... that begins a meeting: answered with the column below
	// How long ago each node was last known alive (Evidence::alive_at), as its sender has it as it sends, of the nodes
	// from ago_from on, a byte each: in ticks of ago_unit, rounded up; ago_unknown: longer than that says, or not known.
	// A meeting's answer has it and the word back to that (Peers::met_answers), a datagram's part at a time
	uint16_t ago_from = 0;
	std::vector<uint8_t> ago;
	std::vector<Ask> asks;
	std::vector<Answer> answers;	// of the values the datagram it answers asked for, each once
	std::optional<Piece> piece;
	bool operator==(const Datagram &) const = default;
};

// a datagram's bytes at most: the smallest MTU's, less the IP and UDP headers
constexpr size_t datagram_bytes = device::min_mtu - device::ip_udp_header_bytes;
// a value's pieces: the bytes of each datagram that carries one, the last fewer (the network's: device/network.h)
constexpr uint32_t piece_bytes = (uint32_t)device::piece_bytes;
// a column of how long ago each node was last known alive (Datagram::ago): the unit, ns; what says none; and the nodes a
// datagram tells of at most, a piece's bytes (what it takes besides, the place and the count, is in a piece's header's)
constexpr uint64_t ago_unit = 25'000'000;
constexpr uint8_t ago_unknown = 255;
constexpr size_t ago_most = device::piece_bytes;
// what a datagram takes besides its piece's bytes, beside a whole piece at most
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
// the bytes a datagram takes but its piece's bytes, room for a piece's header kept when it has none yet; of them, a
// section's, an ask's and an answer's (and a byte for the answers' count, where there are any)
size_t header_size(const Datagram &d);
size_t section_size(const Section &s);
constexpr size_t name_bytes = 20, ask_bytes = name_bytes + 8, answer_bytes = name_bytes + 4;

// A piece of a value no step waits for goes in a datagram of its own, which carries the piece and nothing else:
// no stamp, no echo, nothing its sender tells. It is no evidence of its sender (who asks for the pieces asks to be
// answered, and that answer is), and no sender is written in it: a node's datagrams are known by where they come from.
// It begins with the group's other identity, which no datagram of the first kind begins with; then the value's name,
// the piece's offset, the value's total and the parity's count, and the piece's bytes to the datagram's end
constexpr uint32_t bulk_identity(uint32_t group) { return group ^ 0x6b6c7562; }
constexpr size_t bulk_head_bytes = 4 + name_bytes + 9;
std::vector<char> encode_bulk(const Piece &p, uint32_t group);
bool decode_bulk(const std::vector<char> &bytes, uint32_t group, Piece &p);	// false: no such datagram of the group's
bool begins_bulk(const std::vector<char> &bytes, uint32_t group);	// begins as one: what a simulation charges it by

// ... of a datagram with no section, no ask and no entry of the roster (the group, from, the stamps, self, the
// roster's digest, the counts; a piece's own: its name, offset, total and size); of a section whose record tells of no
// checkpoint and of nothing made before (the lane, what it is told, the record); of each thing a record tells it made
// before
constexpr size_t head_bytes = 69 + name_bytes + 12, section_bytes = 78, made_bytes = 12;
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

// What a record tells it made before it let go of a KV cache (LaneRecord::made) at most, the latest: a node let go of
// more of them in an attempt when it was moved again and again; what it says less of it is asked less for
constexpr size_t made_most = 3;
// The bytes the checkpoints a record tells of (LaneRecord::stored) take, of `steps` steps of `shards` shards each (as
// put_stored writes them: a count, the shards, a count, and each step with a bit a shard)
constexpr size_t stored_bytes_of(size_t shards, size_t steps) { return 1 + (shards && steps ? 4 * shards + 1 + steps * (4 + (shards + 7) / 8) : 0); }
// ... at most: what a lane's section leaves them beside a whole piece, a record telling the most it made before, less
// what the node tells of its storage (storage_bytes): that is told whole, for there is nothing in its place, and of the
// checkpoints fewer, for an earlier start is there always
constexpr size_t stored_room = header_most - head_bytes - section_bytes - made_bytes * made_most;
// (of the most shards a layout has, with a storage that says the most: two steps of six shards, the completed checkpoint
// and the one being completed)
static_assert(off_layout_bytes + tables_lacked_bytes + shards_most / 8 + stored_bytes_of(6, 2) <= stored_room);
// The checkpoints a record tells of at most. Their steps: the completed one, the attempt's start, and those after the
// completed one that a storage holds while a checkpoint is completed within a checkpoint interval of the low
// watermark's passing it: the one being completed, the one before it, and those its node made ahead of the low
// watermark, of which two are told of; but as many as there is room for (stored_room), for a datagram that carries a piece
// carries a section whatever its size (Sender::head), and the steps a record says first are those a new attempt and
// the checkpoint being completed go by (Node::make_record, which counts the room by the shards it names: a node moved
// from shard to shard names more). Of a step: the shards the layout has a storage hold, and the node's own off them.
// (So a datagram counts a record's shards and its steps in a byte each.)
inline int stored_steps_most(const Layout &l, const RequestTerms &t)
{
	if (t.checkpoint_every <= 0)
		return 0;
	const size_t shards = (size_t)l.store + 1;
	size_t fit = 0;
	while (stored_bytes_of(shards, fit + 1) <= stored_room)
		fit++;
	return (int)std::min<size_t>(6, fit);
}
inline size_t stored_most(const Layout &l, const RequestTerms &t) { return (size_t)stored_steps_most(l, t) * (size_t)(l.store + 1); }

}	// namespace protocol
