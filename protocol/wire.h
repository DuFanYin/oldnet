// The wire format between nodes and coordinators: a message is a fixed 64-byte header and `bytes` of
// data. What the type (protocol/msg.h, MsgKind) and the other fields mean is the protocol's.
#pragma once
#include <cstdint>
#include <vector>

#include "device/network.h"
#include "protocol/settings.h"

namespace protocol {

enum class MsgKind : uint16_t;	// protocol/msg.h

struct MsgHeader {
	uint32_t magic;
	uint16_t version;
	MsgKind type;
	uint32_t request_id;	// the request
	uint32_t step;		// type-specific from here on, but for bytes and src
	int32_t pos;
	int32_t T;
	uint32_t bytes;		// data after the header: set where the message goes out (Msg::data's size)
	int32_t to = -1;
	int32_t aux = 0;	// type-specific (protocol/msg.h)
	uint32_t part = 0;	// a piece of a value sent in pieces: their count << 16 | this one's index (0: the
				// whole value; protocol/pieces.h)
	uint64_t attempt = 0;	// the request's attempt (protocol/msg.h)
	int32_t from = -1;
	uint32_t aux2 = 0;	// type-specific (protocol/msg.h)
	int32_t src = -1;	// the node or coordinator that sent it
	uint16_t flags = 0;
	uint16_t age = 0;	// a node's: how long ago, in whole seconds rounded up, a coordinator's message
				// about the request got to it (RequestCoordinators::age)
};
static_assert(sizeof(MsgHeader) == 64, "the header is 64 bytes on the wire");
static_assert(sizeof(MsgHeader) == device::NetworkSpec{}.header_bytes, "the network's facts count each datagram's header as it is");

constexpr uint32_t msg_magic = 0x4e444c4f;	// "OLDN"
constexpr uint16_t msg_version = 27;	// raised with every change of what a message says or how: one of another version is dropped

struct Msg {
	MsgHeader h{};
	std::vector<char> data;
};

inline Msg make_msg(MsgKind type, uint32_t request_id, uint32_t step, int32_t pos, int32_t T)
{
	Msg m;
	m.h.magic = msg_magic;
	m.h.version = msg_version;
	m.h.type = type;
	m.h.request_id = request_id;
	m.h.step = step;
	m.h.pos = pos;
	m.h.T = T;
	return m;
}

}	// namespace protocol
