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
#include "protocol/link.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/request_steps.h"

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
	// io: the coordinator endpoint's way out; up: its device's link up, which everything it sends waits for
	Coordinator(const Layout &l, const Settings &s, NodeNetwork &io, Uplink &up, int id, CoordinatorStart &&start);
	// Events
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);
	// at the time it asked (NodeNetwork::wake_at): what waits for its device's link up goes on (on a device its node,
	// woken, does it for both: protocol::Device::woken)
	void woken(uint64_t t);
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
	int32_t completed_checkpoint() const { return completed_checkpoint_; }
	int32_t last_token_step() const { return last_token_step_; }
	const CollectedTokens &tokens() const { return tokens_; }
	const NodeView &nodes() const { return nodes_; }
	const Counts &counts() const { return counts_; }
	bool done() const { return tokens_.done(); }
	// it has said it has every token (poll_done), and every node not failed has answered since (counted as they answer and
	// fail: one look a tick, whatever the nodes)
	bool told_done() const;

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
	void send(int n, Msg &&m);
	void through_others(int n, const Msg &m);
	void answer(const ReturnPath &asker, Msg &&m);
	void pace();	// what may go now of what waits for the link up goes; woken when more may
	// An event of the coordinator's, from its start (the time set) to its end: what waits for its device's link up goes
	// at both, as a node's does (Node::Event): nothing in between, what it queued in the link's order
	struct Event {
		Event(Coordinator &c, uint64_t t) : c(c)
		{
			c.now = t;
			c.nodes_.judge(t);	// who has failed, as of the event
			c.pace();
		}
		~Event()
		{
			c.trace_flips();
			c.pace();
		}
		Event(const Event &) = delete;
		Event &operator=(const Event &) = delete;
		Coordinator &c;
	};

	// What it does: a message as it came (via: the node that passed it on, -1: none), its requester's pull of the tokens,
	// a node's record, token or pull; the tokens handed on to the requester; the period, its scheduler: a greater attempt followed, then the spec's actions
	// in their order, each when its guard holds and its policy lets it; the tokens it lacks pulled; the poll
	void handle(Msg &&m, int via);
	void requester_pull_msg(const Msg &m);
	void record_msg(const Msg &m, int src);
	void token_msg(const Msg &m, int src);
	void pull_msg(const Msg &m, const ReturnPath &from);
	void hand_on(size_t from, size_t to);
	void period();
	void pull_tokens(const std::vector<int> &reps);
	void follow(uint64_t attempt);
	// the poll to the nodes Polling wants asked (each shard's representative, reps: -1 none; empty: every node), the
	// representatives asked to pass it on to their shards
	void poll(const std::vector<int> &reps);
	std::vector<int> representatives(const View &v) const;
	void trace_flips();	// DeclareFailed, HeardAgain: whether nodes are alive, as it changed (NodeView::take_flips)
	// The spec's actions: CollectToken, token k (tok) from node src (fresh: new); Advance, the completed checkpoint by
	// the view (summary); Assign, a node to each shard without one; Recompute, of the shards stalled, from the attempt's
	// start `attempt`
	CollectedTokens::Came collect_token(int k, int32_t tok, int src);
	void advance(const ShardSummary &summary);
	void assign(ShardSummary &summary);
	void recompute(const ShardSummary &summary, const std::vector<int> &shards);
	// Recompute's guard (the integrated model's: a shard none of whose nodes can progress, stalled_shards) and, being
	// the scheduler's, when it is done: the policies that wait meanwhile (probe_first, start_steady, tokens_quiet)
	void recompute_if_due(const ShardSummary &summary);
	std::vector<int> stalled_shards(const ShardSummary &summary) const;
	bool probe_first(const std::vector<int> &shards, const View &v);
	bool start_steady(const ShardSummary &summary) const;
	bool tokens_quiet() const;
	std::vector<int> to_ask_of(const std::vector<char> &due) const;

	NodeNetwork &io;
	Uplink &up;
	Request request;
	bool on = false;
	uint64_t now = 0;
	uint64_t attempt_ = make_attempt(1, -1);
	CollectedTokens tokens_;
	int32_t last_token_step_ = -1;		// the last stage's step as its tokens tell it: the greatest step whose token it has,
					// made in this attempt (the attempt's start when it begins)
	uint32_t done_poll = 0;
	std::vector<char> untold;	// by node: alive, and has answered no poll since done_poll (told_done)
	int untold_n = 0;		// ... how many
	std::vector<int> reps_;		// each shard's representative, as the latest period found them (representatives)
	std::vector<int32_t> places;	// by node: its place in the order of succession, told in the polls (-1: none)
	NodeView nodes_;
	std::vector<std::vector<int>> stored_by;	// by shard: the nodes whose storage holds it by the layout
	bool movers = false;	// a shard is without a node: who can go to it is asked (poll)
	PollSchedule polls_;
	Assignments assignments;
	int32_t completed_checkpoint_ = -1;		// the completed checkpoint: it only rises, a recomputation or another attempt followed
					// leaves it; the nodes drop the checkpoints older than it but their attempt's start (Drop)
	Counts counts_;
};

// What a coordinator of one request takes at most (the budget's: runtime/node/budget.h), by the nodes, one entry a node
// each at most: what it has of it (NodeView: the newest record, whose lists fit a datagram as it came, the contact, its
// question pending, whether it failed, when and by whom it was last heard of, its shard and its place by shard; the poll
// schedule's and the order's entries; a period's view of it and whom it polls), and a poll to it waiting for the device's
// link up (a period's polls, every node's at most: at the start, once it has every token, or with every shard in doubt)
uint64_t coordinator_most(const Layout &layout, size_t datagram_max);

}	// namespace protocol
