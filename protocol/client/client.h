// A request's client (Polling, Assign, Recompute, the tokens handed on): the one place where the two decisions are made.
// Like a node's protocol it does no I/O and reads no clock. Its things: what it knows of the nodes and how it asks them
// (node_view.h), the two decisions (decisions.h), the tokens it collects (CollectedTokens) and the common checkpoint
// (common_checkpoint.h, the nodes' type too). Client is the client itself: it takes the events, decides in its period in
// their order, and alone sends and logs.
//
// It is a role a node takes on (protocol/succession.h): it begins from what that node has of the request (ClientStart:
// the request and its tokens, the attempt, the common checkpoint and the level below, which every node holds), and its
// device ends it when its node yields to a client before it in the order, or once it is done (told_done). It does not
// know whether it is the only one: a client that sees a greater attempt of its request than its own (another client's
// doing) follows it, and two clients' assignments are kept safe by the nodes' guard.
//
//   Polling: every poll period it polls every node for its record. What it has of each node is one view: the node's
//       newest record (one told later in the node's life or in a later life replaces it, never an older one)
//       and when it last heard of the node: directly, through others, or from the node's neighbours. A node is
//       there while heard of within gone_ms. Of a node it has not heard from for two poll periods it asks the
//       node's neighbours in its polls (ask_neighbours): one that heard from it within gone_ms keeps it there,
//       its questions go through those first, and the record they have of it is taken when newer. Every decision
//       (Assign, Recompute, the common checkpoint, the start) is made on the newest records of the nodes that are
//       there, and only in a period in which some node answered its latest poll (one that hears no node is the one cut
//       off). A node not heard of for two poll periods is quiet: a decision that rests on what it says waits until it
//       is heard of again or gone; it still counts as a shard's ready node for Recompute. A node gone is polled, and
//       asked of, every 2, 4, 8 ... periods up to backoff_max, every period again once anyone hears it. Each poll
//       tells the node its place in the order of succession, as the client's view has the nodes that can be spared
//       (succession_places), and carries it the tokens from the first its record says it lacks
//   The tokens: those the last stage pushes it, each handed on to the requester as it comes in order; those it lacks
//       pulled by name
//   Tell the holders: in its poll to a node whose record has no usable state of the request in this attempt, it tells
//       the holders it counts of the node's shard's checkpoints (any_holder), and the last stage's step in this
//       attempt it knows (Get's bound)
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "protocol/client/decisions.h"
#include "protocol/client/node_view.h"
#include "protocol/collected_tokens.h"
#include "protocol/common_checkpoint.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/msg.h"

struct ProtocolTest;	// what the protocol's tests set that no event sets as they need it (tests/protocol/harness.h)

namespace protocol {

class Client {
public:
	struct Recomputation {
		uint64_t t;
		std::vector<int> shards;	// the shards without a usable state
		uint64_t attempt;		// the new attempt
	};
	// what it did, for the simulation and the runtime's output: nothing is decided by them
	struct Counts {
		std::vector<Recomputation> recomputations;
		uint64_t assigns = 0;
	};

	// id: its endpoint (Layout::client_of its node)
	Client(const Layout &l, const Settings &s, NodeNetwork &io, int id, ClientStart &&start);
	// Events
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }

	// The run's givens and the request's
	const Layout &lay;
	const Settings &set;
	const int id;			// its endpoint (Layout::is_client)
	const int node;			// the node whose device holds it
	const uint32_t req_id;
	const int M;			// the prompt's steps

	// What the simulation, the runtime and the tests read of it
	const Request &request() const { return req; }
	bool on() const { return on_; }	// it has started: its request fits
	uint64_t attempt() const { return attempt_; }
	uint64_t now() const { return now_; }
	uint64_t started() const { return nodes_.since(); }
	const CollectedTokens &tokens() const { return tokens_; }
	uint32_t done_poll() const { return done_poll_; }	// the first poll that said it has every token (0: none yet)
	const std::vector<int32_t> &places() const { return places_; }	// by node, as its polls tell them (-1: none)
	const NodeView &nodes() const { return nodes_; }
	const RememberedDeadEnds &dead_ends() const { return dead_ends_; }
	const PollSchedule &polls() const { return polls_; }
	const Assignments &assignments() const { return assignments_; }
	const CommonCheckpoint &common() const { return common_; }	// the one it tells the nodes in this attempt
	const Counts &counts() const { return counts_; }
	bool done() const { return tokens_.done(); }
	// it has said it has every token (POLL_DONE), and every node not gone has answered since
	bool told_done() const;
	// its prompt and the tokens to generate fit in a node's state (Settings::n_ctx)
	bool fits() const { return set.n_ctx <= 0 || (int64_t)req.prompt.size() + req.n_gen - 1 <= set.n_ctx; }

	// For the simulation only (simulator/): its counterfactuals, its judging of every recomputation, and a
	// broken client to check that its checks see one. A real client leaves them as they are.
	struct Simulation {
		bool no_recompute = false;
		bool blind = false;	// a broken client: it recomputes as soon as one ready node of a shard
					// has no usable state, whatever the others have and whether or not tokens
					// are still coming; and it assigns any node to a shard, a shard's
					// lowest-numbered good one too
		std::function<bool(const std::vector<int> &)> on_recompute;	// before the attempt goes up; false: not now
		bool hold_done = false;	// its polls do not say it has every token (POLL_DONE) until this is false again
	} simulation;

private:
	friend struct ::ProtocolTest;

	// Sending: a message of this client; a question to node n (also through other nodes when n has been quiet); any
	// message to node n, directly; m through other nodes; an answer, the way the question came
	Msg msg(MsgKind k) const;
	void ask_to(int n, Msg &&m);
	void send(int n, Msg &&m, bool reliable);
	void through_others(int n, const Msg &m, bool reliable);
	void answer(const ReturnPath &asker, Msg &&m, bool reliable);

	// What it does: a message as it came (via: the node that passed it on, -1: none), a record, a token or a pull; the
	// tokens handed on to the requester; the period's decisions in their order; the tokens it lacks pulled; a greater
	// attempt followed; Assign; Recompute when it is due, and the step it starts from; the poll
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
	void recompute(const std::vector<int> &shards, int32_t start);
	int32_t recompute_from(int32_t made) const;
	void poll();
	std::vector<int> to_ask_of(const std::vector<char> &due) const;
	// The last stage's step in this attempt as the client knows it, the view `v` taken in: Get's bound and the kept
	// line go by it, and its polls tell it to the nodes. The greatest it has heard of in the attempt (NodeView::last_step):
	// it never goes down while a node that told it leaves the view, and it is at least what every node in the view says
	// it knows, so the client counts no state behind a line a node draws (Where a shard's state comes from)
	int32_t last_step(const View &v);

	NodeNetwork &io;
	Request req;
	bool on_ = false;
	uint64_t now_ = 0;
	uint64_t attempt_ = make_attempt(1, -1);
	int32_t last_step_ = -1;	// last_step: the attempt's start when it begins
	CollectedTokens tokens_;
	int32_t tok_top_ = -1;		// Get's bound as its tokens tell it: the greatest step whose token it has, made in
					// this attempt (the attempt's start when it begins)
	uint32_t done_poll_ = 0;
	std::vector<int32_t> places_;	// by node: its place in the order of succession, told in the polls (-1: none)
	NodeView nodes_;
	RememberedDeadEnds dead_ends_;
	PollSchedule polls_;
	Assignments assignments_;
	CommonCheckpoint common_;	// a recomputation sets it to the attempt's start; the level below (keep_level_below): the
					// common checkpoint told before it in this attempt (at first the start): the nodes drop
					// what is older (Drop)
	Counts counts_;
};

}	// namespace protocol
