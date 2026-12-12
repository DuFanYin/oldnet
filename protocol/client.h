// A request's client (R7 - R10): the one place where the two decisions are made. Like a node's protocol it
// does no I/O and reads no clock.
//
//   R7  every poll period it polls every node for its record; a node is not there once the client
//       itself has waited gone_ms for it in vain. What makes it act (a shard without a node to assign,
//       a shard without a usable state, the node it moves and the one that stays) is taken from the
//       answers to its latest poll only. That a shard has a ready node is taken from the node's
//       newest record while the node is there, not from the latest poll's answers alone: answers
//       are lost now and then, and a shard may be down to one node (client.cpp, period)
//   R8  it hands the request to the nodes of stage 0 and pulls the tokens it lacks by name
//   R9  assign: a shard with no node on it (none ready, none loading it, every node last seen on
//       it not there) is given a node that is not the one that stays on its shard for any request:
//       of the shard's good nodes the one farthest on, the lowest-numbered of those as far (keep_far;
//       without it the lowest-numbered good one); with no request there, the lowest-numbered node
//   R10 recompute: every shard has a ready node, and on some shard no node has a usable state of the
//       request in this attempt, by the nodes' own records or their silence: the request's
//       attempt goes up by one, and every node that hears of it computes from the attempt's start again:
//       the common checkpoint (C3: the greatest step every shard has a checkpoint of on a node heard from in the
//       latest poll), or the empty state when that is older than the greatest common checkpoint it has told (C5)
// A client that sees a greater attempt of its request than its own (another client's doing: a
// delegate) follows it.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/relay.h"

struct ClientProtocol {
	struct PollAnswer {
		Record rec;
		uint64_t t = 0;		// when it was heard
		uint32_t poll = 0;	// the poll it answers
	};
	struct Recomputation {
		uint64_t t;
		std::vector<int> shards;	// the shards without a usable state
		uint64_t attempt;		// the new attempt
	};

	const Layout &lay;
	const Settings &set;
	Net &io;
	const int id;			// its endpoint (>= lay.N)
	const uint32_t req_id;
	Request req;
	int M = 0;			// the prompt's steps
	uint64_t now = 0, t0 = 0;
	bool on = false;
	uint64_t attempt = make_attempt(1, -1);
	int32_t common = -1;		// C3: the common checkpoint it tells the nodes in this attempt: a recomputation
					// sets it to the attempt's start
	int32_t told = -1;		// C3: the greatest it has ever told, never below common: older checkpoints may be
					// gone, so it neither starts from (C5) nor tells one older
	// the tokens
	std::map<int, int32_t> toks;	// by number (0: the first generated)
	std::vector<int32_t> out;	// those in order from the first
	std::vector<uint64_t> tok_t;	// when each came
	uint64_t tok_last = 0, t_want = 0;
	// what the nodes said
	std::vector<PollAnswer> poll_answers;	// by node: its latest answer to a poll
	std::vector<int32_t> shard_of;	// the shard each node was last known on (at first: its home)
	std::vector<Link> links;	// by node: what the client heard from it, and sent it (relay.h)
	uint32_t poll_no = 0, from_poll = 0;	// answers to polls before from_poll do not count
	uint32_t done_poll = 0;			// the first poll that said it has every token (0: none yet)
	uint64_t t_poll = 0;
	std::map<int, uint64_t> pend;				// by shard: an assignment sent for it, when
	std::map<int, std::pair<uint64_t, uint64_t>> sent;	// by node: assigned at this version, when
	std::map<int, uint64_t> refused;			// by node: when it did not take one
	std::map<int, std::pair<int, int>> fetching;		// by node assigned a shard it fetches:
								// the shard, the node it fetches from; until it is
								// ready there, on another shard, or gone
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
	// what it did, for the simulation and the runtime's output: nothing is decided by them
	struct Counts {
		std::vector<Recomputation> recomputations;
		uint64_t assigns = 0;
	} counts;
	int via = -1;			// the node that passed on the message being handled
	uint64_t rng = 0;

	// have: the generated tokens the user already has (a delegate's taking over)
	ClientProtocol(const Layout &l, Net &io_, int id_, uint32_t req_id_, std::vector<int32_t> prompt, int n_gen,
	       std::vector<int32_t> have = {});
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);
	bool done() const { return (int)out.size() >= req.n_gen; }
	// it has said it has every token (POLL_DONE), and every node not gone has answered since
	bool told_done() const;
	uint64_t tick_ns() const { return lay.ns(set.tick_ms); }
	// its prompt and the tokens to generate fit in a node's state (Settings::ctx)
	bool fits() const { return set.ctx <= 0 || (int64_t)req.prompt.size() + req.n_gen - 1 <= set.ctx; }

	Msg msg(Kind k) const;
	void ask_to(int n, Msg &&m);		// a question, also through other nodes when n has been quiet
	void answer(int n, Msg &&m, bool reliable);
	void send(int n, Msg &&m, bool reliable);	// any message to node n, directly
	void through_others(int n, const Msg &m, bool reliable);
	void hand_in();
	void period();
	void want();

	// What period() goes by: the answers to the latest poll, by node, and the picture they make
	using Answers = std::map<int, const PollAnswer *>;
	struct Picture {
		std::vector<std::vector<int>> ready, loading;	// by shard: the nodes ready on it, loading it
		std::map<uint32_t, uint64_t> attempts;		// by request: the greatest attempt heard (this one's: the
								// client's own)
		std::map<uint32_t, std::vector<std::vector<int>>> goods;	// by request and shard: the ready nodes
								// whose record says their state is usable in that attempt
		void without(int n);				// node n left out (assigned)
	};
	struct Move {			// R9: a node that can go to another shard
		int node = -1;
		std::vector<Keep> keep;	// by request: the node that stays on the shard it leaves
	};
	// what the answers say (functions of them and of what the client has done)
	Answers latest() const;
	uint64_t greatest_attempt(const Answers &fresh) const;
	Picture picture(const Answers &fresh) const;
	// the checkpoints (docs/protocol.md; the node's side is checkpoints.cpp): the common checkpoint the answers
	// make (C3), the one it tells from now on (C3), the step a recomputation starts from (C5)
	int32_t common_checkpoint(const Answers &fresh) const;
	int32_t common_to_tell(int32_t made) const;
	int32_t recompute_from(int32_t made) const;
	bool without_node(int q, const Picture &pic) const;
	std::vector<Move> movable(int q, const Answers &fresh, const Picture &pic) const;
	int fetch_from(int x, int q, const Answers &fresh) const;
	bool all_ready(const Picture &pic) const;
	std::vector<int> broken(const Answers &fresh, const Picture &pic) const;
	// what the client does on them
	void follow(uint64_t top);
	void refresh(Answers &fresh);
	void assign(const Answers &fresh, Picture &pic);
	void recompute(const std::vector<int> &shards, int32_t start);
	void poll();
	// not there (Link::there); one never heard from is there for gone_ms from the client's start
	bool gone(int n) const { return links[n].heard ? !links[n].there(lay, now) : now - t0 > lay.ns(set.gone_ms); }
	int keep(int32_t step) const { return step < M ? set.chunks_kept : set.steps_kept; }
};
