// A request's coordinator (Polling, Assign, Recompute, the tokens handed on; docs/protocol.md): the one place where the
// two decisions are made. Like a node's protocol it does no I/O and reads no clock. Its things: what it knows of the
// nodes and how it asks them (node_view.h), the two decisions (decisions.h), the tokens it collects (CollectedTokens)
// and the completed checkpoint it tells. Coordinator is the coordinator itself: it takes the events, decides in its
// period in their order, and alone sends and logs.
//
// It is a role a node takes on (protocol/succession.h): it begins from what that node has of the request (CoordinatorStart:
// the request and its tokens, the attempt, the completed checkpoint, which every node holds), and its
// device ends it when its node steps down for a coordinator before it in the order, or once it is done (told_done). It does not
// know whether it is the only one: a coordinator that sees a greater attempt of its request than its own (another coordinator's
// doing) follows it, and two coordinators' assignments are kept safe by the nodes' guard.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/coordinator/decisions.h"
#include "protocol/coordinator/node_view.h"
#include "protocol/collected_tokens.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/msg.h"

namespace protocol {

class Coordinator {
public:
	// what it did, for the simulation and the runtime's output: nothing is decided by them
	struct Counts {
		struct Recomputation {		// Recompute
			uint64_t ends, begins;	// the attempt it ended, the attempt it began
			std::vector<int> shards;	// the shards no node could progress on
		};
		std::vector<Recomputation> recomputations;	// in order
		uint64_t assigns = 0;
	};

	// id: its endpoint (Layout::coordinator_of its node)
	Coordinator(const Layout &l, const Settings &s, NodeNetwork &io, int id, CoordinatorStart &&start);
	// Events
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);

	// The run's givens and the request's
	const Layout &layout;
	const Settings &set;
	const int id;			// its endpoint (Layout::is_coordinator)
	const int node;			// the node whose device holds it
	const uint32_t request_id;
	const int M;			// the prompt's steps

	// What the simulation and the runtime read of it
	uint64_t attempt() const { return attempt_; }
	uint64_t started() const { return nodes_.since(); }
	const CollectedTokens &tokens() const { return tokens_; }
	const NodeView &nodes() const { return nodes_; }
	const Counts &counts() const { return counts_; }
	bool done() const { return tokens_.done(); }
	// it has said it has every token (poll_done), and every node not failed has answered since
	bool told_done() const;
	// its prompt and the tokens to generate fit in a node's KV cache (Settings::n_ctx)
	bool fits() const { return set.n_ctx <= 0 || (int64_t)request_.prompt.size() + request_.n_gen - 1 <= set.n_ctx; }

	// For the simulation only (simulator/), one for all the coordinators of a run; none in the runtime. Its
	// counterfactual is the run again with only the recomputations before the one it judges; its checks at the end look
	// at the nodes' KV caches before the coordinators let them go.
	struct Simulation {
		int64_t recomputations = -1;	// how many more the run's coordinators may make, each spending one (below 0: any)
		bool hold_done = false;		// the polls do not say a coordinator has every token (poll_done) until this is
						// false again
	};
	Simulation *simulation = nullptr;

private:
	// Sending: a message of this coordinator; a question to node n (also through other nodes when n has been suspect); any
	// message to node n, directly; m through other nodes; an answer, the way the question came
	Msg msg(MsgKind k) const;
	void ask_to(int n, Msg &&m);
	void send(int n, Msg &&m, bool reliable);
	void through_others(int n, const Msg &m, bool reliable);
	void answer(const ReturnPath &asker, Msg &&m, bool reliable);

	// What it does: a message as it came (via: the node that passed it on, -1: none), a record, a token or a pull; the
	// tokens handed on to the requester; the period's decisions in their order; the tokens it lacks pulled; a greater
	// attempt followed; Assign; Recompute when it is due, from its start; the poll
	void handle(Msg &&m, int via);
	void record_msg(const Msg &m, int src);
	void token_msg(const Msg &m, int src);
	void pull_msg(const Msg &m, const ReturnPath &from);
	void hand_on(size_t from, size_t to);
	void period();
	void want();
	void follow(uint64_t top);
	void assign(ShardSummary &pic);
	void recompute_if_due(const ShardSummary &pic);
	void recompute(const std::vector<int> &shards, uint64_t attempt);
	void poll();
	std::vector<int> to_ask_of(const std::vector<char> &due) const;

	NodeNetwork &io;
	Request request_;
	bool on_ = false;
	uint64_t now_ = 0;
	uint64_t attempt_ = make_attempt(1, -1);
	CollectedTokens tokens_;
	int32_t last_token_step_ = -1;		// the last stage's step as its tokens tell it: the greatest step whose token it has,
					// made in this attempt (the attempt's start when it begins)
	uint32_t done_poll_ = 0;
	std::vector<int32_t> places_;	// by node: its place in the order of succession, told in the polls (-1: none)
	NodeView nodes_;
	std::vector<char> failed_;	// for the trace: by node, whether it took it to have failed (period)
	PollSchedule polls_;
	Assignments assignments_;
	int32_t completed_checkpoint_ = -1;		// the completed checkpoint: it only rises, a recomputation or another attempt followed
					// leaves it; the nodes drop the checkpoints older than it but their attempt's start (Drop)
	Counts counts_;
};

}	// namespace protocol
