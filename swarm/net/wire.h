// The wire format between nodes and clients: a message is a fixed 64-byte header and `bytes` of
// data. What the type (swarm/core/msg.h, Kind) and the other fields mean is the protocol core's.
#pragma once
#include <cstdint>
#include <vector>

struct MsgHeader {
	uint32_t magic;
	uint16_t version;
	uint16_t type;
	uint32_t seq;		// the conversation
	uint32_t step;		// type-specific from here on, but for bytes and src
	int32_t pos;
	int32_t T;
	uint32_t bytes;		// data after the header: set where the message goes out (Msg::data's size)
	int32_t to = -1;
	int32_t aux = 0;	// type-specific (swarm/core/msg.h)
	uint32_t unused = 0;
	uint64_t round = 0;	// the conversation's round (swarm/core/msg.h)
	int32_t from = -1;
	uint32_t gen = 0;
	int32_t src = -1;	// the node or client that sent it
	uint16_t flags = 0;
	uint16_t age = 0;	// a node's: how long ago, in whole seconds rounded up, a client's message
				// about the conversation got to it (Core::msg)
};
static_assert(sizeof(MsgHeader) == 64, "the header is 64 bytes on the wire");

constexpr uint32_t MSG_MAGIC = 0x4d525753;	// "SWRM"
constexpr uint16_t MSG_VERSION = 5;	// 5: snapshots as saves (4: the first of swarm/core/)

struct Msg {
	MsgHeader h{};
	std::vector<char> data;
};

inline Msg make_msg(uint16_t type, uint32_t seq, uint32_t step, int32_t pos, int32_t T)
{
	Msg m;
	m.h.magic = MSG_MAGIC;
	m.h.version = MSG_VERSION;
	m.h.type = type;
	m.h.seq = seq;
	m.h.step = step;
	m.h.pos = pos;
	m.h.T = T;
	return m;
}
