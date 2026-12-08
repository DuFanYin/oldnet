// Messages between swarm nodes over TCP (and partial sums over UDP multicast), and the per-node
// event trace.
//
// A message is a fixed 40-byte header and `bytes` of data. Each outgoing connection has a
// sender thread that writes queued messages whole, so a node's compute never waits on a slow
// write and nodes in a ring cannot block each other by all writing at once. A multicast message
// is one datagram, header and data, sent by a sender thread of its own.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

enum MsgType : uint16_t {
	MSG_HELLO = 1,		// first message on a connection: step = role (ROLE_*)
	MSG_REQUEST,		// client -> node 0: T prompt tokens; step = tokens to generate
	MSG_FORWARD,		// node i -> i+1, or the last with layers -> the head's nodes (T = 1):
				// T tokens (int32) then [n_embd*hc, T] f32 hidden state
	MSG_TOKEN,		// a node with rows of the head -> node 0: its best token at pos (int32 id, f32 logit)
	MSG_OUTPUT,		// node 0 -> client: one generated token; T = 1 if it is the last
	MSG_END,		// along the ring: the sequence is over, free its state
	MSG_SHUTDOWN,		// client -> node 0, then along the ring: write the trace and exit
	MSG_PREFILL,		// as MSG_FORWARD, for a piece of a prompt before its last: no token comes of it
	MSG_PARTIAL,		// split layers, to every other node of the layer: a partial result to be summed;
				// step, pos and T as the step's; int32 sender rank, int32 sync (2 * layer + 0 after
				// the mixer, + 1 after the experts), then [n_embd, T] f32
	MSG_STEP,		// split layers, node 0 -> the rest of group 0: the next token of a sequence to
				// step with (int32), at step and pos; node 0 alone orders group 0's steps
	MSG_RESEND,		// split layers, over TCP: a partial sum sent by multicast has not come; seq and
				// pos as its; int32 the node asking, int32 sync. The other node sends it again
				// over TCP if it has sent it (the design notes)
	MSG_RESENT,		// the partial result asked for, over TCP: as MSG_PARTIAL (a type of its own, so
				// that the trace tells it from the part sent once by multicast)
};

enum Role : uint32_t { ROLE_CLIENT = 1, ROLE_UPSTREAM = 2 };

struct MsgHeader {
	uint32_t magic;
	uint16_t version;
	uint16_t type;
	uint32_t seq;		// sequence (request) id
	uint32_t step;		// generated tokens so far in this sequence (type-specific for HELLO, REQUEST)
	int32_t pos;		// position of the first token of this step
	int32_t T;		// tokens in this step
	uint64_t bytes;		// data after the header
	uint64_t sent_ns;	// CLOCK_MONOTONIC when the sender started writing (shared by all nodes)
};
static_assert(sizeof(MsgHeader) == 40, "the header is 40 bytes on the wire");

constexpr uint32_t MSG_MAGIC = 0x4d525753;	// "SWRM"
constexpr uint16_t MSG_VERSION = 1;

struct Msg {
	MsgHeader h{};
	std::vector<char> data;
};

Msg make_msg(MsgType type, uint32_t seq, uint32_t step, int32_t pos, int32_t T);
uint64_t now_ns();

int listen_on(const std::string &ip, int port);
int accept_one(int lfd);
int connect_to(const std::string &ip, int port, int timeout_ms);	// retries until the peer listens
bool read_msg(int fd, Msg &m);						// false on a clean end of stream

// UDP multicast on the interface with address if_ip: a socket that receives what is sent to
// group:port (joined, bound to the group), and one that sends to it (connected; not looped back)
constexpr size_t MAX_DATAGRAM = 65000;		// header and data of one multicast message, at most
int multicast_rx(const std::string &group, int port, const std::string &if_ip);
int multicast_tx(const std::string &group, int port, const std::string &if_ip);
bool read_datagram(int fd, Msg &m);		// one whole message; false if it is not one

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
	Trace *trace = nullptr;
	double pad = 0;		// emulating a slower CPU: wait this many times the CPU the last write took
				// before each write (the design notes)
	bool lossy = false;	// a datagram socket: a write that fails drops the message (counted), as the
				// network may (multicast partial results, asked for again over TCP), not the node
	uint64_t dropped = 0;

	void start(int fd, Trace *trace);
	void send(Msg &&m);		// queue it; the thread writes it whole
	void stop();			// write what is queued, then end the thread and close

private:
	std::mutex mu;
	std::condition_variable cv;
	std::deque<Msg> q;
	bool stopping = false;
	std::thread th;
	uint64_t last_cost = 0;	// CPU ns of the last write
	void loop();
};
