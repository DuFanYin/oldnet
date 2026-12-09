// The wire protocol between swarm nodes and the client (docs/survival.md): a message is a fixed
// 64-byte header and `bytes` of data; its type says what the data is.
#pragma once
#include <cstdint>
#include <vector>

// Messages that concern a seat (docs/survival.md) carry it (to), the
// sender's seat and that seat's generation in the sender's view (from, gen): a node that
// is not to's primary passes the message on to the one it knows and corrects the sender's view; a
// sender that is no longer a member of its seat is told (MSG_FENCE). -1: none.
enum MsgType : uint16_t {
	MSG_HELLO = 1,		// first message on a connection: step = role (ROLE_*), pos = the sender's node id
	MSG_REQUEST,		// client -> any node -> the owner (seat 0's primary): T prompt tokens; step
				// = tokens to generate; then the client's listening address (int32 port, ip)
	MSG_FORWARD,		// a seat -> the next group's same rank (or the head's): T tokens (int32) then
				// [n_embd*hc, T] f32 hidden state
	MSG_TOKEN,		// a seat with rows of the head -> the owner: its best token at pos (int32
				// id, f32 logit)
	MSG_OUTPUT,		// the owner -> the client: one generated token (int32); step = its index from
				// 1; T = 1 if it is the last
	MSG_END,		// the owner -> group 0, then each seat to the next group and its copies:
				// the sequence is over, free its state; pos = where every seat's state ends
	MSG_SHUTDOWN,		// client -> any node -> the owner, then as MSG_END to every node: exit
	MSG_PREFILL,		// as MSG_FORWARD, for a piece of a prompt before its last: no token comes of it
	MSG_PARTIAL,		// to the group's other seats: a partial result to be summed; step, pos and T
				// as the step's; int32 sender rank, int32 sync (2 * layer + 0 after the mixer,
				// + 1 after the experts), then [n_embd, T] f32
	MSG_STEP,		// the owner -> group 0's other seats: the next token of a sequence (int32)
	MSG_RESEND,		// a part not in: seq and pos as its; int32 the node asking, int32 sync; sent
				// again over TCP if the asked node has sent it (it keeps the last decode steps')
	MSG_RESENT,		// the part asked for, over TCP: as MSG_PARTIAL
	MSG_STATE,		// a primary -> its copies, after each step: Runner::pack of it
	MSG_BEAT,		// UDP, every beat, between a seat's members: pos = the sender's node id
	MSG_VIEW,		// a seat's new entry (pack_entry): to the nodes it concerns (View::interest)
	MSG_LOST,		// a seat's members all confirmed dead: int32 seat, uint32 its gen (claim it)
	MSG_RESTART,		// -> the owner: compute sequence seq of round `round` again from its start
	MSG_RESET,		// the owner -> as MSG_END: forget sequence seq's round `round` (a new one starts)
	MSG_PONG,		// the answer to a hello of ROLE_PROBE (whose `to` asks for a seat's entry), on
				// its connection, which then closes: uint64 progress (steps done), int32 its
				// seat, then the entry asked for (pack_entry) if any
	MSG_DOWN,		// within a node (receiver thread -> main thread): node int32 closed its
				// connection without a bye
	MSG_BYE,		// the last message on a connection a node closes on purpose
	MSG_FENCE,		// to a node no longer a member of its seat: stop (pos = that seat)
	MSG_HERE,		// a new owner -> the client: I am the owner now (pos = its node id); the client
				// answers with MSG_RESUME
	MSG_RESUME,		// client -> the owner, after the owner changed: seq; step = tokens to generate;
				// T prompt tokens, then the tokens received (int32 count, ids), then its address
	MSG_DONATE,		// a seat's primary -> another's (or an idle node): may one of your members
				// move to seat int32 q (int32 members q has)? answered by MSG_DONATE back: int32
				// q, int32 node (-1: no)
	MSG_SNAPSHOT,		// a primary -> a node joining its seat: one sequence's whole state
				// (State::save) at seq, pos = n_past; T = 1 on the last sequence
	MSG_STORED,		// a node's storage record -> every node, when it changes: uint32 version,
				// int32 count, the seats whose shares it stores (written by that node only).
				// The protocol core: seq = the node it is of + 1 when another node passes it
				// on (0: the sender's); flags 1, 2: not a record but the versions of the
				// records the sender has, by node (anti-entropy, spread.cpp)
	MSG_STORE,		// a seat's primary -> a node: will you store seat int32 q's share? answered by
				// MSG_STORE back: int32 q, int32 yes (then the copy is timed, MSG_STORED)
	MSG_KEEPALIVE,		// the owner -> the client, every 5 beats
	MSG_LEAVE,		// a member that claimed another seat -> its old seat's primary: drop me
	MSG_JOIN,		// joining a seat: int32 seat, int32 phase: 1 the seat's primary -> an idle
				// node: join; 0 the node: yes (it reads the share); -1 the node: no; 2 the node:
				// read, send the snapshots; 3 the primary: all sent; 4 the node: in step, add
				// me; -2 the primary: not expected (any more): give it up
	MSG_VOTE,		// a voter's answer to a hello of ROLE_PREPARE or ROLE_ACCEPT (section 5), on its
				// connection: flags 1 yes, 0 no; then its own entry of the seat (pack_entry),
				// and for a promise int32 1 and the (uint64 ballot, entry) it accepted, or int32 0
	MSG_REVIVE,		// a node fenced and back as incarnation `inc` (idle, section 7.8): to the nodes
				// the seats it stores concern and to the owner
	// the protocol core's (the design notes)
	MSG_PING,		// is the node there? over the node's ordinary channel; seq = a number the
				// answer carries back; to = a seat whose entry the answer is to carry (-1: none)
	MSG_PING_ACK,		// the answer: seq as asked; int32 the answering node's seat, uint64 its
				// progress (steps done), then the entry asked for (pack_entry), if any
	MSG_PING_REQ,		// an indirect probe: is node int32 there, from where you are? seq = the
				// asker's number, carried back by the answer
	MSG_PING_REQ_ACK,	// its answer: seq as asked; int32 the node, int32 1 it answered, 0 it did not
	MSG_LOOK,		// the protocol core's hint: a seat's entry (pack_entry) is not what its members
				// say they do; the node told looks at the seat itself (swarm/core/look.cpp)
	MSG_NEED,		// the protocol core's pull: a node waiting on seat `to` tells its primary what it
				// has of each sequence (Have, swarm/core/data.h); the primary sends again what it
				// kept beyond that (flags: NEED_FRESH, NEED_STATE)
};

enum HelloRole : uint32_t { ROLE_CLIENT = 1, ROLE_UPSTREAM = 2, ROLE_PROBE = 3, ROLE_OWNER = 4, ROLE_PREPARE = 5,
		       ROLE_ACCEPT = 6 };
// CLIENT: requests from a client; UPSTREAM: a node's messages; PROBE: is the node there?; OWNER:
// the owner's outputs to a client; PREPARE, ACCEPT: a vote's two phases (section 5: `to` = the seat,
// gen = the generation voted on, data = uint64 ballot, and for ACCEPT the entry proposed)

struct MsgHeader {
	uint32_t magic;
	uint16_t version;
	uint16_t type;
	uint32_t seq;		// sequence (request) id
	uint32_t step;		// generated tokens so far in this sequence (type-specific for HELLO, REQUEST)
	int32_t pos;		// seat of the first token of this step
	int32_t T;		// tokens in this step
	uint32_t bytes;		// data after the header
	int32_t to = -1;	// the seat it is for (-1: the node itself)
	uint64_t sent_ns;	// CLOCK_MONOTONIC when the sender started writing (shared by all nodes)
	uint64_t round = 0;	// the sequence's round: computed again from its start, a greater one
				// (the protocol core: seat 0's generation, its writer, a count; Core::new_round)
	int32_t from = -1;	// the sender's seat
	uint32_t gen = 0;	// from's generation in the sender's view
	int32_t src = -1;	// the node that sent it (Node::send sets it)
	uint16_t flags = 0;	// type-specific
	uint16_t inc = 0;	// src's incarnation (section 7.8)
};
static_assert(sizeof(MsgHeader) == 64, "the header is 64 bytes on the wire");

constexpr uint32_t MSG_MAGIC = 0x4d525753;	// "SWRM"
constexpr uint16_t MSG_VERSION = 3;

struct Msg {
	MsgHeader h{};
	std::vector<char> data;
};

inline Msg make_msg(MsgType type, uint32_t seq, uint32_t step, int32_t pos, int32_t T)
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
