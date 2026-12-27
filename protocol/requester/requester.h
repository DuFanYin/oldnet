// The requester: the endpoint outside the nodes that submits one request and collects its tokens. It decides nothing,
// and like the rest of the protocol it does no I/O and reads no clock.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/placement.h"
#include "protocol/base/graph.h"
#include "protocol/io/network.h"
#include "protocol/base/layout.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"

namespace protocol {

// It numbers its request itself: past the highest number any node reports (Datagram::next) and past every number it
// used before, so the request queues behind those there were. It repeats the request to nodes_said nodes until each
// says it wrote it: from then on the request is accepted, the nodes' to keep, and nothing waits for the requester. A
// node counts for itself alone; none vouches for others. It fetches the tokens by name, in order, from nodes that hold
// them. With all of them it announces its next number, which names no request, to as many nodes: by that they know this
// request ended (over). If every node lost the request, they hear of it again from what the requester keeps saying, and
// fetch it from the requester.
//
// Its numbers only grow, across all its processes: by a number the nodes know that those before it ended. Where a node
// knows a higher number than the requester says, the request counts as ended (refused): it began below a number already
// used.
class Requester {
public:
	// l, m: the group's layout and the model's shape on it, as the nodes have them; id: its endpoint
	// (Layout::is_requester)
	Requester(const Layout &l, const ModelShape &m, const Settings &s, NodeNetwork &net, int id, std::vector<int32_t> prompt, int n_gen);
	Requester(const Requester &) = delete;
	Requester &operator=(const Requester &) = delete;

	// Attached, the ask for a token no node is said to hold is left with one for which this is true (n: the token; x, e: a
	// node, and what it says), if there is one; else each candidate is asked in rotation.
	using Makes = bool (*)(const Graph &graph, int32_t x, const Entry &e, const Name &n);
	void attach(Makes makes) { makes_ = makes; }

	// ---- events
	void start(uint64_t t, uint32_t used);	// used: the highest number any of its processes used (0: none)
	void message(uint64_t t, int from, std::vector<char> &&bytes);
	void tick(uint64_t t);
	uint64_t tick_ns() const { return times.tick; }

	const Layout &layout;
	const Terms terms;	// the group's
	const Timing times;
	const uint32_t group;	// the group's identity
	const int id;
	const RequestId &request_id;	// its request's id (number 0: none yet)

	// ---- read by the simulator and the runtime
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
	uint32_t used() const { return used_; }	// the highest number it has used
	bool accepted() const { return wrote_.size() >= enough_ || done(); }	// enough nodes wrote it: theirs to keep
	// done, and enough nodes wrote that: nothing is left to say
	bool over() const { return done() && wrote_.size() >= enough_; }
	bool refused() const { return refused_; }	// a node knows a higher number of its than the one it says
	uint64_t started() const { return started_; }

private:
	NodeNetwork &net;
	const Graph graph;
	const Placement placement;	// the nodes as the layout places them: a requester keeps no roster
	Evidence ev;
	Request req;
	std::vector<char> req_bytes;
	RequestSteps steps;
	Tokens tokens_;
	std::map<int32_t, int32_t> has_;	// by node: how many of the request's tokens it last said it has
	int32_t collected_ = 0;			// the step whose token it collects next
	std::map<int32_t, int32_t> ahead;	// by step: tokens that arrived before an earlier one
	std::map<int32_t, std::pair<uint64_t, int32_t>> asked;	// by step: when its token was last asked, and from whom
	bool on_ = false, refused_ = false;
	uint64_t now = 0, started_ = 0;
	uint32_t used_ = 0;			// the number it says now, once its request has one
	const size_t enough_;			// how many nodes must write what it says
	std::set<int32_t> wrote_;		// the nodes that last said they have
	std::map<int32_t, uint64_t> spoke_;	// by node: when it last told it what it says now
	Makes makes_ = nullptr;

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
