// A request's requester (docs/protocol.md, "The requester"): the one outside the nodes who asks. It sends the request to
// every node, takes the tokens the request's client hands on, pulls by name those it lacks (every node holds them),
// gives the request to a node that pulls it (one that heard of it from those pulls only: the request lost on its way),
// and decides nothing: whether the request is answered is the nodes' and their client's, whatever becomes of the
// requester. Like the protocol's other parties it does no I/O and reads no clock.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/collected_tokens.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/settings.h"

namespace protocol {

class Requester {
public:
	// id: its endpoint (Layout::is_requester)
	Requester(const Layout &l, const Settings &s, NodeNetwork &io, int id, uint32_t req_id, std::vector<int32_t> prompt, int n_gen);
	// Events
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }

	// The run's givens and the request's
	const Layout &lay;
	const Settings &set;
	const int id;
	const uint32_t req_id;
	const int M;		// the prompt's steps

	// What the simulation, the runtime and the tests read of it
	const Request &request() const { return req; }
	const CollectedTokens &tokens() const { return tokens_; }
	bool on() const { return on_; }		// it has started: its request fits
	bool done() const { return tokens_.done(); }
	uint64_t started() const { return started_; }
	int client() const { return client_; }	// the client it last heard from (-1: none)
	// its prompt and the tokens to generate fit in a node's state (Settings::n_ctx)
	bool fits() const { return set.n_ctx <= 0 || (int64_t)req.prompt.size() + req.n_gen - 1 <= set.n_ctx; }

private:
	Msg msg(MsgKind k) const;
	void token_msg(const Msg &m, int src);
	void request_pulled(const Msg &m);
	void pull();

	NodeNetwork &io;
	Request req;
	CollectedTokens tokens_;
	bool on_ = false;
	uint64_t now_ = 0, started_ = 0;
	int client_ = -1;
	uint64_t client_heard = 0;
	uint32_t pulls = 0;	// rounds of pulls so far: the nodes asked turn with them
};

}	// namespace protocol
