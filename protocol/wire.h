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
constexpr uint16_t msg_version = 24;	// raised with every change of what a message says or how: one of another version is dropped

// A TCP connection, the same in the runtime (runtime/endpoint.h) and the simulation (FakeNetwork::FakeConn): one from a
// sender to a peer, made on the first message to it; a connect refused is tried again every connect_retry_s and
// given up after connect_timeout_s, what it was given lost; for connect_timeout_s after a connection failed, the messages to that
// peer are lost, and the one after makes a new connection; one whose data is not acknowledged for tcp_user_timeout_s is
// reset.
constexpr double connect_timeout_s = 1;
constexpr double connect_retry_s = 0.02;
constexpr double tcp_user_timeout_s = 20;

// A connection's state: IDLE none; CONNECTING being made; UP made; RESET broken, not written to since; DEAD given
// up, or written to after a reset.
enum class ConnState { idle, connecting, up, reset, dead };

// What sending one message to a peer does to its connection, in state st (since: when it became DEAD) at now, in
// ns: one DEAD for connect_s (connect_timeout_s) or more is none, and a new one is made (CONNECT); DEAD, the message is lost
// (LOSE); RESET, its write fails: lost, and the connection DEAD from now; CONNECTING, it waits for the connection
// (QUEUE); UP, it is written (WRITE).
enum class ConnSend { connect, lose, queue, write };
inline ConnSend conn_send(ConnState &st, uint64_t &since, uint64_t now, double connect_s)
{
	if (st == ConnState::dead && now - since >= s_ns(connect_s))
		st = ConnState::idle;
	switch (st) {
	case ConnState::idle:
		return ConnSend::connect;
	case ConnState::connecting:
		return ConnSend::queue;
	case ConnState::up:
		return ConnSend::write;
	case ConnState::reset:
		st = ConnState::dead;
		since = now;
		return ConnSend::lose;
	case ConnState::dead:
		break;
	}
	return ConnSend::lose;
}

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
