// A request's requester: the one outside the nodes who asks. It speaks to the nodes in an order of its own, of those that
// answer the first. It names the request itself: a number past the greatest it hears of from a node, once it has begun with
// this request, and past every one it used before; so its request is behind those there were. It says it to so many nodes
// (Settings::nodes_said) until each has said that it wrote it: from then on the request is the nodes' to keep (accepted),
// and nothing waits for the requester. A node counts for itself alone; none vouches for the others. It takes the tokens by
// name, one after another, of the nodes that hold them; once it has them all it says its next number, of which there is no
// request, to as many nodes, by which they know that this one ended (over). Nodes that all lost the request hear of it
// again by what it goes on to say, and have it of it again. It decides nothing. Like the protocol's other parties it does
// no I/O and reads no clock.
//
// Its numbers only grow, over all its processes: by one the nodes know that those before it ended. Where they know of a
// greater one than it says, its request is taken as ended (refused): it began below a number it had used.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/evidence/evidence.h"
#include "protocol/base/graph.h"
#include "protocol/io/network.h"
#include "protocol/base/layout.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"

namespace protocol {

class Requester {
public:
	// l, m: the group's layout and the model's shape on it (the nodes'); id: its endpoint (Layout::is_requester)
	Requester(const Layout &l, const ModelShape &m, const Settings &s, NodeNetwork &net, int id, std::vector<int32_t> prompt, int n_gen);
	Requester(const Requester &) = delete;
	Requester &operator=(const Requester &) = delete;

	// ---- events
	void start(uint64_t t, uint32_t used);	// used: the greatest number it used before, over all its processes (0: none)
	void message(uint64_t t, int from, std::vector<char> &&bytes);
	void tick(uint64_t t);
	uint64_t tick_ns() const { return times.tick; }

	const Layout &layout;
	const Terms terms;	// the group's
	const Switches switches;
	const Timing times;
	const uint32_t group;	// the group's identity
	const int id;
	const RequestId &request_id;	// its request's name (number 0: it has none yet)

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
	uint32_t used() const { return used_; }	// the greatest number it used
	bool accepted() const { return wrote_.size() >= enough_ || done(); }	// enough nodes have written it: it is theirs to keep
	bool over() const { return done() && wrote_.size() >= enough_; }	// done, and enough have written that: nothing is left to say
	bool refused() const { return refused_; }	// a node knows a number of its past the one it says
	uint64_t started() const { return started_; }

private:
	NodeNetwork &net;
	Graph graph;
	Evidence ev;
	Request req;
	std::vector<char> req_bytes;
	RequestSteps steps;
	Tokens tokens_;
	std::map<int32_t, int32_t> has_;	// by node: the tokens it said last it has of the request
	int32_t collected_ = 0;			// the step whose token it takes next
	std::map<int32_t, int32_t> ahead;	// tokens that came before an earlier one
	std::map<int32_t, std::pair<uint64_t, int32_t>> asked;	// by step: when, and of which node
	bool on_ = false, refused_ = false;
	uint64_t now = 0, started_ = 0;
	uint32_t used_ = 0;			// the number it says now, once its request has one
	const size_t enough_;			// so many nodes are to write what it says
	std::set<int32_t> wrote_;		// ... those that said last that they have
	std::map<int32_t, uint64_t> spoke_;	// by node: when it last spoke to it, of what it says now

	void says(uint32_t number);
	void talk();
	void collect(int32_t step, int32_t token);
	void hear(const Datagram &d);
	int32_t token_target(int32_t i, int32_t last, bool any) const;
	bool holds(int32_t x, const Entry &e, const Name &n) const;
	Datagram head_to(int32_t to);
	void send(int32_t to, Datagram &&d);
};

}	// namespace protocol
