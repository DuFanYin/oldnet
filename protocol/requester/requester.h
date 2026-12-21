// A request's requester (docs/protocol.md, "The requester"): the one outside the nodes who asks. It sends the request to
// every node, takes the tokens the request's coordinator hands on, pulls by name those it lacks (every node holds them),
// gives the request to a node that pulls it (one that heard of it from those pulls only: the request lost in flight),
// and decides nothing: whether the request is answered is the nodes' and their coordinator's, whatever becomes of the
// requester. Like the protocol's other parties it does no I/O and reads no clock.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/collected_tokens.h"
#include "protocol/io.h"
#include "protocol/link.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/request_steps.h"
#include "protocol/settings.h"

namespace protocol {

class Requester {
public:
	// id: its endpoint (Layout::is_requester); up: its process's link up, which everything it sends waits for (a process
	// of its own: the link up is the process's, as a device's is the device's)
	Requester(const Layout &l, const Settings &s, NodeNetwork &io, Uplink &up, int id, uint32_t request_id,
		  std::vector<int32_t> prompt, int n_gen);
	// Events
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);
	void woken(uint64_t t);		// at the time it asked (NodeNetwork::wake_at): more of what waits for its link up goes
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }

	// The run's givens and the request's
	const Layout &layout;
	const Settings &set;
	const int id;
	const uint32_t request_id;
	const int M;		// the prompt's steps

	// What the simulation and the runtime read of it
	const Request &request() const { return request_; }
	const CollectedTokens &tokens() const { return tokens_; }
	bool on() const { return on_; }		// it has started: its request fits
	bool done() const { return tokens_.done(); }
	uint64_t started() const { return started_; }

private:
	Msg msg(MsgKind k) const;
	void token_msg(const Msg &m, int src);
	void request_pulled(const Msg &m);
	void pull();
	void send_request(int n);	// the request to node n, in pieces
	void pace();
	// An event of the requester's, from its start (the time set) to its end: what waits for its link up goes at both, as a
	// node's does (Node::Event)
	struct Event {
		Event(Requester &q, uint64_t t) : q(q)
		{
			q.now = t;
			q.pace();
		}
		~Event() { q.pace(); }
		Event(const Event &) = delete;
		Event &operator=(const Event &) = delete;
		Requester &q;
	};

	NodeNetwork &io;
	Uplink &up;
	Bytes request_bytes;		// the request packed, once: its pieces to every node share them
	Request request_;
	CollectedTokens tokens_;
	bool on_ = false;
	uint64_t now = 0, started_ = 0;
	int coordinator = -1;
	uint64_t coordinator_heard = 0;
	uint32_t pulls = 0;	// rounds of pulls so far: the nodes asked turn with them
};

}	// namespace protocol
