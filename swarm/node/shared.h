// What a node's threads share (the main thread, the receiver thread, the heartbeat thread), each
// with its own lock inside: whatever else is in Node (node_impl.h) is the main thread's, except the
// view and the votes (Node::view_mu).
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "swarm/net/net.h"

using Addr = std::pair<std::string, int>;	// ip, port

// Messages for the main thread: from the receiver thread as they arrive, and from the node itself.
struct Inbox {
	void push(Msg &&m, bool front = false);
	bool pop_for(uint64_t ns, Msg &m);	// the next message, if one comes within ns

private:
	std::mutex mu;
	std::condition_variable cv;
	std::deque<Msg> q;
};

// The connections to the other nodes, one Sender each, made on first use by the sender's own thread
// (Sender::start_to): no thread of this node ever waits for a connect. A connection that failed
// (never made, or a write failed) is made again only after `backoff` ns; meanwhile messages to that
// node are dropped (the kept messages, anti-entropy and the watchdog cover what is lost). Nothing
// goes to a node declared dead. The main thread and the receiver thread (MSG_RESENT) both send.
struct Peers {
	void init(int self, std::vector<Addr> addrs, uint64_t backoff, double pad, Trace *trace);
	bool send(int to, Msg &&msg, uint32_t inc);	// queued on the connection to `to`; false if not
	void gone(int n);		// declared dead: nothing goes to it
	void back(int n);		// back as a new incarnation: sent to again, on a new connection
	void bye();			// the run is over: a bye on every connection, which then closes

private:
	std::mutex mu;
	std::map<int, std::unique_ptr<Sender>> out;
	std::set<int> dead;
	int self = -1;
	std::vector<Addr> addrs;
	uint64_t backoff = 0;
	double pad = 0;
	Trace *trace = nullptr;
};

// Heartbeats (docs/survival.md, Detection): a thread that sends one every beat over UDP to the nodes
// it is aimed at, carrying this node's seat, that seat's generation and this node's incarnation; and
// what comes in (the receiver thread reads the socket): when each node's last heartbeat came, and
// the newest generation of each seat seen in them.
struct Beats {
	int rx = -1;		// the socket they come to: this node's address and port, polled by the receiver

	void open(const std::string &ip, int port);
	bool on() const { return tx >= 0; }
	// the thread: every beat a heartbeat to the nodes aimed at; every `k`-th beat also each()
	void start(int self, uint64_t beat, int k, std::function<void()> each);
	void stop();				// the thread ended
	void close();				// the sockets closed (the receiver thread done with rx)
	void aim(std::vector<std::pair<int, Addr>> to, int seat, uint32_t gen, uint32_t inc);
	void heard(int n, int seat, uint32_t gen);	// the receiver thread: n's heartbeat came
	void touch(int n);			// n answered a probe: as good as a heartbeat
	bool last(int n, uint64_t &at) const;	// when n's last heartbeat came; false if none ever did
	uint64_t since() const { return start_ns; }	// when this node's began (0: not yet)
	std::map<int, uint32_t> gens() const;	// seat -> the newest generation seen in heartbeats
	void datagram(const Addr &to, const Msg &m);	// another message from the same socket (anti-entropy)

private:
	mutable std::mutex mu;
	int tx = -1;
	std::thread th;
	std::atomic<bool> running{ false };
	uint64_t start_ns = 0;
	std::map<int, uint64_t> last_at;
	std::map<int, uint32_t> seen_gen;
	std::vector<std::pair<int, Addr>> to;
	int seat = -1;
	uint32_t gen = 0, inc = 1;
};

// The owner's connection to its client, made by its sender thread (the owner never waits); the main
// thread pushes outputs, the heartbeat thread keepalives.
struct ClientLink {
	// to ip:port, unless already connected there, or a connection there failed less than backoff ns ago
	void connect(const std::string &ip, int port, int self, uint64_t backoff, Trace *trace);
	bool push(Msg &&m);		// false if not connected (or the connection failed): not sent
	void stop();			// what is queued written, then closed

private:
	std::mutex mu;
	std::unique_ptr<Sender> s;
	std::string ip;
	int port = 0;
};

// The partial sums this node sent (sync.cpp), kept for MSG_RESEND: a decode step's whole, a prompt
// piece's as a stub naming the nodes it went to (flags 1); the receiver thread looks them up.
struct PartLog {
	void add(Msg &&pm, size_t keep);	// the last `keep` stay
	bool find(uint32_t seq, int32_t pos, int32_t sync, uint32_t round, Msg &out);
	void clear();

private:
	std::mutex mu;
	std::deque<Msg> q;
};
