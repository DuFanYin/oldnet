// The one datagram the protocol sends (docs/protocol.md, "One datagram"). Every one carries
// the sender's evidence: its stamp, the last stamp of the receiver's it heard (its echo: the receiver knows how old what
// follows is), what it is told and its record. Besides, a coordinator's carries what it would have the
// receiver do (its wish: a shard) and the nodes on shards not their home; an ask carries the names asked (none: tell me
// your record); an answer one piece of a value. Nothing is a session: no sequence numbers, no acknowledgements. A value
// still missing is asked again; a value that came twice is put once.
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "device/network.h"
#include "protocol/names.h"

namespace protocol {

// bytes [off, off + len) of a value (len 0: up to its end)
struct Ask {
	Name name;
	uint32_t off = 0, len = 0;
	bool operator==(const Ask &) const = default;
};

// bytes [off, off + bytes.size()) of a value of `total` bytes
struct Piece {
	Name name;
	uint32_t off = 0, total = 0;
	std::vector<char> bytes;
	bool operator==(const Piece &) const = default;
};

// a node on a shard other than its home: the coordinator tells (Datagram::guests)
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

struct Datagram {
	int32_t from = -1;
	Stamp stamp;			// the sender's
	Stamp echo;			// the receiver's the sender last heard (t 0: none)
	Told told;
	Record rec;
	int32_t wish = -1;		// a coordinator's: the shard it would have the receiver on (-1: none)
	std::vector<Guest> guests;	// a coordinator's
	bool asking = false;		// an ask: answered at least with a datagram back
	std::vector<Ask> asks;
	std::optional<Piece> piece;
	bool operator==(const Datagram &) const = default;
};

// a datagram's bytes at most: the smallest MTU's, less the IP and UDP headers
constexpr size_t datagram_bytes = device::min_mtu - device::ip_udp_header_bytes;
// a value's pieces: the bytes of each datagram that carries one, the last fewer (the network's: device/network.h)
constexpr uint32_t piece_bytes = (uint32_t)device::piece_bytes;
// the pieces of a value of `total` bytes an ask asks for, by their offsets (one at least): from its offset (a piece's),
// its length's bytes (0: `window` bytes); an offset past the value's end asks from its start
std::vector<uint32_t> pieces_asked(const Ask &a, uint32_t total, uint32_t window);
Piece piece_at(const Name &n, const std::vector<char> &bytes, uint32_t off);
std::vector<Piece> pieces_asked(const Ask &a, const std::vector<char> &bytes, uint32_t window);

// the request, as a value: its id, the requester, n_gen, chunk_len, the prompt's length and tokens, int32 each
std::vector<char> encode_request(const Request &r);
bool decode_request(const std::vector<char> &b, Request &r);

std::vector<char> encode(const Datagram &d);
bool decode(const std::vector<char> &bytes, Datagram &d);	// false: not one
// the bytes a datagram takes but its piece's bytes: what is left of datagram_bytes for them
size_t header_size(const Datagram &d);

}	// namespace protocol
