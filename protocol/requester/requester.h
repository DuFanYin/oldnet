// A request's requester: the one outside the nodes who asks. It names the request, and tells the coordinator of it each
// poll period: until the coordinator admits it into a lane, that it waits; then, how many tokens it has. Until it hears of
// a coordinator, it tells the first nodes in the order, and takes the first of them that answers and is not heard to say
// it cannot be spared as the coordinator (which takes the role). It gives the request and the tokens it collected to
// whoever asks for them, and takes the tokens by name, one after another, of the nodes that hold them; once it has them
// all, it says so until the coordinator says that every node there knows (over). Its request pushed out of its lane by another before it is
// done, it waits again, with the tokens it has. It decides nothing. Like the protocol's other parties it does no I/O and
// reads no clock.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/roster.h"
#include "protocol/base/graph.h"
#include "protocol/io/network.h"
#include "protocol/base/layout.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"

namespace protocol {

class Requester {
public:
	// l, m: the group's layout and the model's shape on it (the nodes'); id: its endpoint (Layout::is_requester);
	// number: its own of the request, one it has not used before
	Requester(const Layout &l, const ModelShape &m, const Settings &s, NodeNetwork &net, int id, uint32_t number, std::vector<int32_t> prompt, int n_gen);
	Requester(const Requester &) = delete;
	Requester &operator=(const Requester &) = delete;

	// ---- events
	void start(uint64_t t);
	void message(uint64_t t, int from, std::vector<char> &&bytes);
	void tick(uint64_t t);
	uint64_t tick_ns() const { return times.tick; }

	const Layout &layout;
	const Terms terms;	// the group's
	const Switches switches;
	const Timing times;
	const uint32_t group;	// the group's identity
	const int id;
	const RequestId request_id;

	// ---- what the simulation and the runtime read of it
	struct Tokens {
		std::vector<int32_t> out_;	// the tokens generated, in order
		std::vector<uint64_t> came_at_;	// ... when each came
		const std::vector<int32_t> &out() const { return out_; }
		const std::vector<uint64_t> &came_at() const { return came_at_; }
	};
	const Request &request() const { return req; }
	const Tokens &tokens() const { return tokens_; }
	bool on() const { return on_; }		// it started: its request fits
	bool done() const { return on_ && (int)tokens_.out_.size() >= req.n_gen; }
	bool over() const { return over_; }	// done, and every node there knows, as the coordinator says: nothing is left to say
	uint64_t started() const { return started_; }

private:
	NodeNetwork &net;
	Graph graph;
	Evidence ev;
	Roster roster;				// who is where, as the nodes' own: whom a token is asked of
	Request req;
	std::vector<char> req_bytes;
	RequestSteps steps;
	uint8_t lane = no_lane;			// the lane its request is in, as the nodes say
	Told told_;				// ... of its admission (of epoch 0: it waits for one)
	Tokens tokens_;
	std::map<int32_t, int32_t> ahead;	// tokens that came before an earlier one
	std::map<int32_t, std::pair<uint64_t, int32_t>> asked;	// by step: when, and of which node
	bool on_ = false, over_ = false;
	uint64_t now = 0, started_ = 0, told_at = 0;	// ... when it last told its coordinator
	int32_t told_to = -1;				// ... whom it took as it

	void talk();
	void collect(int32_t step, int32_t token);
	void hear(const Section &s);
	int32_t coordinator() const;		// that it hears of (-1: none)
	std::vector<int32_t> first_nodes() const;	// ... none: whom it tells instead, the one it takes as it first
	int32_t token_target(int32_t i, int32_t last, bool any) const;
	bool holds(int32_t x, const Entry &e, const Name &n) const;
	Datagram head_to(int32_t to);
	void send(int32_t to, Datagram &&d);
};

}	// namespace protocol
