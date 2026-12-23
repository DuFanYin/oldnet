// The one datagram the protocol sends (docs/protocol.md, "One datagram"). Every one carries
// the sender's evidence: its stamp, the last stamp of the receiver's it heard (its echo: the receiver knows how old what
// follows is), what it tells of itself, and a section a lane: what it is told of the lane and its record in it. A
// requester's has one section, its request's. Besides, a coordinator's carries what it would have the receiver do (its
// wish: a shard) and the nodes on shards not their home; an ask carries the names asked (none: tell me of yourself); an
// answer one piece of a value. Nothing is a session: no sequence numbers, no acknowledgements. A value still missing is
// asked again; a value that came twice is put once.
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "device/network.h"
#include "protocol/names.h"

namespace protocol {

// bytes [off, off + len) of a value (len 0: up to its end). ready: only if the node asked holds the value now: it gives
// it, or does nothing of the ask (it keeps none, and makes nothing for it). So a value can be looked for, by name, of
// nodes that may hold it while its ask waits with the node that is to make it, and comes of one of them at most
struct Ask {
	Name name;
	uint32_t off = 0, len = 0;	// (len: under 2^31)
	bool ready = false;
	bool operator==(const Ask &) const = default;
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

// a node on a shard other than its home: the coordinator tells (Datagram::guests); and a node that holds values it
// made on a shard it is on no more (Datagram::holders)
struct Guest {
	int32_t node = -1, shard = -1;
	bool operator==(const Guest &) const = default;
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
	int32_t wish = -1;		// a coordinator's: the shard it would have the receiver on (-1: none)
	std::vector<Guest> guests;	// a coordinator's
	std::vector<Guest> holders;	// a coordinator's: who holds a shard's values off it, by the records it believes
	bool asking = false;		// an ask: answered at least with a datagram back
	std::vector<Ask> asks;
	std::optional<Piece> piece;
	bool operator==(const Datagram &) const = default;
};

// a datagram's bytes at most: the smallest MTU's, less the IP and UDP headers
constexpr size_t datagram_bytes = device::min_mtu - device::ip_udp_header_bytes;
// a value's pieces: the bytes of each datagram that carries one, the last fewer (the network's: device/network.h)
constexpr uint32_t piece_bytes = (uint32_t)device::piece_bytes;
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

std::vector<char> encode(const Datagram &d);
bool decode(const std::vector<char> &bytes, Datagram &d);	// false: not one
// the bytes a datagram takes but its piece's bytes, room for a piece's header kept when it has none yet; of them, a
// section's and an ask's
size_t header_size(const Datagram &d);
size_t section_size(const Section &s);
constexpr size_t name_bytes = 24, ask_bytes = name_bytes + 8;

// What a record tells it made before it let go of a KV cache (LaneRecord::made) at most, the latest: a node let go of
// more of them in an attempt, within the steps kept, when it was moved again and again; what it says less of it is
// asked less for
constexpr size_t made_most = 4;
}	// namespace protocol
