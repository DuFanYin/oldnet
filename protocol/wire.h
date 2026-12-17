// The wire format between nodes and clients: a message is a fixed 64-byte header and `bytes` of
// data. What the type (protocol/msg.h, MsgKind) and the other fields mean is the protocol's.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/settings.h"

namespace protocol {

struct MsgHeader {
	uint32_t magic;
	uint16_t version;
	uint16_t type;
	uint32_t req_id;	// the request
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
	int32_t src = -1;	// the node or client that sent it
	uint16_t flags = 0;
	uint16_t age = 0;	// a node's: how long ago, in whole seconds rounded up, a client's message
				// about the request got to it (RequestClients::age)
};
static_assert(sizeof(MsgHeader) == 64, "the header is 64 bytes on the wire");

constexpr uint32_t MSG_MAGIC = 0x4e444c4f;	// "OLDN"
constexpr uint16_t MSG_VERSION = 23;	// 23: what the hold rule needs: a record says the start its node's shard must
					// make from and whether it must start over (RequestStatus::start_state, must_start_over), no
					// longer its
					// attempt, whether its state is usable, whether it pulls one, the last stage's step,
					// whether it holds its next step's input; a poll carries the tokens collected (aux)
					// and tells on each stage's fronts and the shards that must start over (PollData::
					// stages, due); the nodes an assignment keeps say no attempt; 22: the client is a role a node takes on: a request names its requester, a
					// record its tokens, a poll the node's place and the tokens it lacks; 21: a record
					// says the last stage's step its node knows (RequestStatus::top, in the word of its flags); 20: the head over every shard (HEAD_ALLREDUCE: a stage's partner
					// gives it the head's input and takes its shards' bests, the last
					// stage sums its partners'), a whole state's copy named (ValueName::copy); 19: a step's all-reduces numbered in its order, the PLE layer's
					// split with one of its own (model/stage_plan.h: Subgraph::ar_number); 18: a
					// partial sum's own bytes first, not added (a share of a value put
					// together), its slices of what is added after them; 17: a value's
					// parity, a piece of index PARITY (protocol/pieces.h); 16: a
					// checkpoint or whole state at its taker's pace (a burst unasked,
					// the rest pulled a window at a time), a PullItem's bitmap from its first piece;
					// 15: the whole state named (V_STATE) and in pieces, a K_STATE without
					// data saying it is on its way, a snapshot's values (14: a "no"'s progress
					// word, a record's catching-up bit, WANT_SAY, a value's pieces passed on as
					// datagrams, checkpoints named and in pieces as values are, partial sums and
					// sums in slices (a name's slice in the header's to, wants' and names' slice
					// byte, IN_TURN); 13: a record says which
					// of its checkpoints are written (CheckpointEntry::written) and whether the node
					// pulls one (RequestStatus::getting), a poll the level below the common checkpoint, the
					// last stage's step and the holders of a shard's checkpoints (PollData); 12: a
					// record says whether a node holds its next step's input, RequestStatus::has_input; 11: a
					// client's poll asks of nodes, a record answering it tells of them,
					// NodeRecord::heard; 10: values in pieces of a datagram, pulled by piece; 9: HEARD in
					// flags; 8: multicast messages in pieces; 7: the directory's anti-entropy by
					// digests; 6: records' versions of 64 bits; 5: snapshots as checkpoints; 4: the
					// first of protocol/)

// A TCP connection, the same in the runtime (runtime/endpoint.h) and the simulation (FakeNetwork::FakeConn): one from a
// sender to a peer, made on the first message to it; a connect refused is tried again every CONNECT_RETRY_S and
// given up after CONNECT_S, what it was given lost; for CONNECT_S after a connection failed, the messages to that
// peer are lost, and the one after makes a new connection; one whose data is not acknowledged for TCP_TIMEOUT_S is
// reset.
constexpr double CONNECT_S = 1;
constexpr double CONNECT_RETRY_S = 0.02;
constexpr double TCP_TIMEOUT_S = 20;

// A connection's state: IDLE none; CONNECTING being made; UP made; RESET broken, not written to since; DEAD given
// up, or written to after a reset.
enum class ConnState { IDLE, CONNECTING, UP, RESET, DEAD };

// What sending one message to a peer does to its connection, in state st (since: when it became DEAD) at now, in
// ns: one DEAD for connect_s (CONNECT_S) or more is none, and a new one is made (CONNECT); DEAD, the message is lost
// (LOSE); RESET, its write fails: lost, and the connection DEAD from now; CONNECTING, it waits for the connection
// (QUEUE); UP, it is written (WRITE).
enum class ConnSend { CONNECT, LOSE, QUEUE, WRITE };
inline ConnSend conn_send(ConnState &st, uint64_t &since, uint64_t now, double connect_s)
{
	if (st == ConnState::DEAD && now - since >= s_ns(connect_s))
		st = ConnState::IDLE;
	switch (st) {
	case ConnState::IDLE:
		return ConnSend::CONNECT;
	case ConnState::CONNECTING:
		return ConnSend::QUEUE;
	case ConnState::UP:
		return ConnSend::WRITE;
	case ConnState::RESET:
		st = ConnState::DEAD;
		since = now;
		return ConnSend::LOSE;
	case ConnState::DEAD:
		break;
	}
	return ConnSend::LOSE;
}

struct Msg {
	MsgHeader h{};
	std::vector<char> data;
};

inline Msg make_msg(uint16_t type, uint32_t req_id, uint32_t step, int32_t pos, int32_t T)
{
	Msg m;
	m.h.magic = MSG_MAGIC;
	m.h.version = MSG_VERSION;
	m.h.type = type;
	m.h.req_id = req_id;
	m.h.step = step;
	m.h.pos = pos;
	m.h.T = T;
	return m;
}

}	// namespace protocol
