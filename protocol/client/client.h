// A request's client (Polling, Hand the request on, Assign, Recompute): the one place where the two decisions are made.
// Like a node's protocol it does no I/O and reads no clock. Its things: what it knows of the nodes and how it asks them
// (node_view.h), the two decisions (decisions.h), the tokens it collects (CollectedTokens, below) and the common
// checkpoint (common_checkpoint.h, the nodes' type too). Client is the client itself: it takes the events, decides in
// its period in their order, and alone sends and logs.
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
//       asked of, every 2, 4, 8 ... periods up to backoff_max, every period again once anyone hears it
//   Hand the request on: it hands the request to the nodes of stage 0 and pulls the tokens it lacks by name
//   Tell the holders: in its poll to a node whose record has no usable state of the request in this attempt, it tells
//       the holders it counts of the node's shard's checkpoints (any_holder), and the last stage's step in this
//       attempt it knows (Get's bound)
// A client that sees a greater attempt of its request than its own (another client's doing: a
// delegate) follows it.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "protocol/client/decisions.h"
#include "protocol/client/node_view.h"
#include "protocol/common_checkpoint.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/msg.h"

struct ProtocolTest;	// what the protocol's tests set that no event sets as they need it (tests/protocol/harness.h)

namespace protocol {

// The tokens it collects (Hand the request on, POLL_DONE): by number (0: the first generated), those in order from the
// first and when each came; Get's bound as its tokens tell it (tok_top: the greatest step whose token it has, made in
// this attempt); the first poll that said it has every token. A token, once it has it, never changes.
class CollectedTokens {
public:
	struct Came {		// what a token that came did
		bool fresh;	// it is new; if not, the one it had:
		int32_t had;
		size_t from;	// how many it had in order before: out()[from ...] came in order with it
	};

	// n_gen: the tokens to generate; have: the generated ones the user already has (a delegate's taking over), have_at:
	// when the user got each (none: when the client starts)
	CollectedTokens(int n_gen, std::vector<int32_t> have, std::vector<uint64_t> have_at);

	const std::vector<int32_t> &out() const { return out_; }	// those in order from the first
	const std::vector<uint64_t> &came_at() const { return tok_t; }	// when each came
	uint64_t last_came() const { return tok_last; }
	uint64_t pulled_at() const { return t_want; }	// when it last pulled those it lacks
	int32_t tok_top() const { return tok_top_; }
	uint32_t done_poll() const { return done_poll_; }	// the first poll that said it has every token (0: none yet)
	bool done() const { return (int)out_.size() >= n_gen; }
	// it lacks a token earlier than one it has: that one's push was lost
	bool lacks_earlier() const { return !toks.empty() && toks.rbegin()->first > (int)out_.size(); }
	// the tokens it lacks next, by number: of the next 8, those it has not
	std::vector<int> missing() const;

	void start(uint64_t t);	// the client starts: the tokens it has came then, unless it was told when
	// token k came, `tok`, of step `step`; this_attempt: made in this attempt (the last stage did the step: Get's bound)
	Came came(int k, int32_t tok, int32_t step, bool this_attempt, uint64_t now);
	void pulled(uint64_t now) { t_want = now; }
	void attempt_begins(int32_t start) { tok_top_ = start; }
	void said_done(uint32_t poll)	// poll `poll` says it has every token
	{
		if (!done_poll_)
			done_poll_ = poll;
	}

private:
	const int n_gen;
	std::map<int, int32_t> toks;
	std::vector<int32_t> out_;
	std::vector<uint64_t> tok_t;
	uint64_t tok_last = 0, t_want = 0;
	int32_t tok_top_ = -1;
	uint32_t done_poll_ = 0;
};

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

	// have: the generated tokens the user already has (a delegate's taking over), have_at: when the user got each (none:
	// when the client starts)
	Client(const Layout &l, const Settings &s, NodeNetwork &io, int id, uint32_t req_id, std::vector<int32_t> prompt, int n_gen,
	       std::vector<int32_t> have = {}, std::vector<uint64_t> have_at = {});
	// Events
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }

	// The run's givens and the request's
	const Layout &lay;
	const Settings &set;
	const int id;			// its endpoint (>= lay.N)
	const uint32_t req_id;
	const int M;			// the prompt's steps

	// What the simulation, the runtime and the tests read of it
	const Request &request() const { return req; }
	bool on() const { return on_; }	// it has started: its request fits
	uint64_t attempt() const { return attempt_; }
	uint64_t now() const { return now_; }
	uint64_t started() const { return nodes_.since(); }
	const CollectedTokens &tokens() const { return tokens_; }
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
	// request handed to stage 0; the period's decisions in their order; the tokens it lacks pulled; a greater attempt
	// followed; Assign; Recompute when it is due, and the step it starts from; the poll
	void handle(Msg &&m, int via);
	void record_msg(const Msg &m, int src);
	void token_msg(const Msg &m, int src);
	void pull_msg(const Msg &m, const ReturnPath &from);
	void hand_in();
	void period();
	void want();
	void follow(uint64_t top);
	void assign(ShardSummary &pic);
	void recompute_if_due(const ShardSummary &pic);
	void recompute(const std::vector<int> &shards, int32_t start);
	int32_t recompute_from(int32_t made) const;
	void poll();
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
