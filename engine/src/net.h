// Messages between swarm nodes over TCP (and partial sums over UDP multicast), and the per-node
// event trace.
//
// A message is a fixed 64-byte header and `bytes` of data. Each outgoing connection has a
// sender thread that writes queued messages whole, so a node's compute never waits on a slow
// write and nodes in a ring cannot block each other by all writing at once. A multicast message
// is one datagram, header and data, sent by a sender thread of its own.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Messages that concern a seat (the design notes, sections 3-5) carry it (to), the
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
				// the sequence is over, free its state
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
	MSG_STORED,		// a node that now stores seat int32 q's share -> the nodes q concerns
	MSG_STORE,		// a seat's primary -> a node: will you store seat int32 q's share? answered by
				// MSG_STORE back: int32 q, int32 yes (then the copy is timed, MSG_STORED)
	MSG_KEEPALIVE,		// the owner -> the client, every 5 beats
	MSG_LEAVE,		// a member that claimed another seat -> its old seat's primary: drop me
	MSG_JOIN,		// joining a seat (section 10): int32 seat, int32 phase: 1 the seat's primary ->
				// a donated node: load it; 2 the node -> the primary: loaded, send snapshots; 3
				// the node -> the primary: in step, add me
	MSG_VOTE,		// a voter's answer to a hello of ROLE_PREPARE or ROLE_ACCEPT (section 5), on its
				// connection: flags 1 yes, 0 no; then its own entry of the seat (pack_entry),
				// and for a promise int32 1 and the (uint64 ballot, entry) it accepted, or int32 0
	MSG_REVIVE,		// a node fenced and back as incarnation `inc` (idle, section 7.8): to the nodes
				// the seats it stores concern and to the owner
};

enum Role : uint32_t { ROLE_CLIENT = 1, ROLE_UPSTREAM = 2, ROLE_PROBE = 3, ROLE_OWNER = 4, ROLE_PREPARE = 5,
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
	uint64_t bytes;		// data after the header
	uint64_t sent_ns;	// CLOCK_MONOTONIC when the sender started writing (shared by all nodes)
	int32_t to = -1;	// the seat it is for (-1: the node itself)
	int32_t from = -1;	// the sender's seat
	uint32_t gen = 0;	// from's generation in the sender's view
	uint32_t round = 0;	// the sequence's round: computed again from its start, round + 1
	int32_t src = -1;	// the node that sent it (Node::send sets it)
	uint16_t flags = 0;	// type-specific
	uint16_t inc = 0;	// src's incarnation (section 7.8)
};
static_assert(sizeof(MsgHeader) == 64, "the header is 64 bytes on the wire");

constexpr uint32_t MSG_MAGIC = 0x4d525753;	// "SWRM"
constexpr uint16_t MSG_VERSION = 2;

struct Msg {
	MsgHeader h{};
	std::vector<char> data;
};

Msg make_msg(MsgType type, uint32_t seq, uint32_t step, int32_t pos, int32_t T);
uint64_t now_ns();

int listen_on(const std::string &ip, int port);
int accept_one(int lfd);
int connect_to(const std::string &ip, int port, int timeout_ms, bool must = true);	// retries until the peer
											// listens; -1 after timeout_ms unless must
bool read_msg(int fd, Msg &m);						// false on a clean end of stream

// UDP multicast on the interface with address if_ip: a socket that receives what is sent to
// group:port (joined, bound to the group), and one that sends to it (connected; not looped back)
constexpr size_t MAX_DATAGRAM = 65000;		// header and data of one multicast message, at most
int multicast_rx(const std::string &group, int port, const std::string &if_ip, bool join = true);
void multicast_join(int fd, const std::string &group, const std::string &if_ip);	// a socket made with join false
void multicast_leave(int fd, const std::string &group, const std::string &if_ip);
int multicast_tx(const std::string &group, int port, const std::string &if_ip);
bool read_datagram(int fd, Msg &m);		// one whole message; false if it is not one

// UDP: a socket bound to ip:port (heartbeats come to a node's own address and port), one to send
// from, and a message (header and data, one datagram) to ip:port; a datagram lost is lost
int udp_bind(const std::string &ip, int port);
int udp_socket();
void udp_send(int fd, const std::string &ip, int port, const Msg &m);

// Probe nodes at once (addrs: ip, port): connect, send hello, wait for one message back, all within
// timeout_ms; the answers by index (a header with type 0: no answer). need > 0: done as soon as
// that many answers have flags 1 (a vote's majority: the others are not waited for)
std::vector<Msg> probe_many(const std::vector<std::pair<std::string, int>> &addrs, const Msg &hello, int timeout_ms,
			    int need = 0);

// ---------------------------------------------------------------- trace

enum EventKind : uint16_t {
	EV_RECV = 1,	// a whole message read as it arrives, by the receiver thread (a = message type, b = the sender's sent_ns)
	EV_COMPUTE,	// traces before 12-08: EV_STEP with a = build ns (wraps at 4.3 s)
	EV_SEND_START,	// the sender thread starts writing (a = message type)
	EV_SEND_DONE,	// ... and has written it all
	EV_SYNC,	// with the step's EV_STEP (split layers; every node since 12-08): a = graphs computed,
			// b = ns waiting for the other nodes' partial results (t: the step's start)
	EV_CPU,		// emulating a slower CPU, with the step's EV_STEP: a = us of padding added, b = ns
			// memory bound (products reading weights, ops on data beyond a core's cache)
	EV_STEP,	// a step computed (StepTimes): t = start; a = build us (alloc, inputs, reading back
			// and the host's work between graphs included), b = compute ns
	EV_REPLAY,	// a copy standing by followed its primary's step (Runner::replay): t = start, a = us
			// in all (the cache rows written included), b = compute ns
	EV_PACK,	// a primary packed its step for its copies (Runner::pack): t = start, a = bytes, b = ns
	EV_DOWN,	// a node found gone (its connection closed without a bye, or no heartbeats): a = the node
	EV_TAKEOVER,	// this node became a seat's primary: a = the seat, b = the primary before it (all
			// ones: it claimed the seat, its members all gone)
	EV_RESTART,	// the owner computes a sequence again: seq = it, a = the old round, b = tokens given
	EV_LOAD,	// this node loaded a seat's share: a = the seat, b = ns (from storage after the first)
	EV_VIEW,	// a seat's entry adopted: a = the seat, b = its generation
};

struct Event {
	uint64_t t;
	uint64_t b;
	uint32_t seq, step;
	uint32_t a;
	uint16_t kind, node;
};

struct Trace {
	int node = 0;
	std::mutex mu;
	std::vector<Event> ev;

	void add(EventKind k, uint32_t seq, uint32_t step, uint32_t a, uint64_t b, uint64_t t = 0);
	void write(const std::string &path);
};

// ---------------------------------------------------------------- sender

struct Sender {
	int fd = -1;
	std::atomic<bool> dead{ false };	// a write failed (the peer is gone), or it never connected:
						// the rest is dropped
	std::atomic<uint64_t> dead_at{ 0 };	// when
	Trace *trace = nullptr;
	double pad = 0;		// emulating a slower CPU: wait this many times the CPU the last write took
				// before each write (the design notes)
	bool lossy = false;	// a datagram socket: a write that fails drops the message (counted), as the
				// network may (multicast partial results, asked for again over TCP), not the node.
				// A stream whose write fails is dead (its peer is gone, the design notes)
	uint64_t dropped = 0;

	void start(int fd, Trace *trace);
	// as start, the connection to ip:port made by the sender thread itself (within timeout_ms):
	// the caller never waits for a connect; messages queued meanwhile go once it is made
	void start_to(const std::string &ip, int port, int timeout_ms, Trace *trace);
	void send(Msg &&m);		// queue it; the thread writes it whole
	void stop();			// write what is queued, then end the thread and close
	~Sender() { stop(); }

private:
	std::mutex mu;
	std::condition_variable cv;
	std::deque<Msg> q;
	bool stopping = false;
	std::thread th;
	std::string ip;		// start_to's peer
	int port = 0, timeout_ms = 0;
	uint64_t last_cost = 0;	// CPU ns of the last write
	void loop();
};
