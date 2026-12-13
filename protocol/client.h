// A request's client (R7 - R10): the one place where the two decisions are made. Like a node's protocol it
// does no I/O and reads no clock.
//
//   R7  every poll period it polls every node for its record. What it has of each node is one view: the node's
//       newest record (one told later in the node's life or in a later life replaces it, never an older one)
//       and when it last heard of the node: directly, through others, or from the node's neighbours. A node is
//       there while heard of within gone_ms. Of a node it has not heard from for two poll periods it asks the
//       node's neighbours in its polls (ask_neighbours): one that heard from it within gone_ms keeps it there,
//       its questions go through those first, and the record they have of it is taken when newer.
//       Every decision (R9, R10, C3, C5) is made on the newest records of the nodes that are there, and only in
//       a period in which some node answered its latest poll (one that hears no node is the one cut off). A node
//       not heard of for two poll periods is quiet: a decision that rests on what it says waits until it is heard
//       of again or gone (quiet_waits); it still counts as a shard's ready node for R10. A node gone is polled,
//       and asked of, every 2, 4, 8 ... periods up to backoff_max, every period again once anyone hears it
//   R8  it hands the request to the nodes of stage 0 and pulls the tokens it lacks by name
//   R9  assign: a shard with no node on it (none ready, none loading it, every node last seen on
//       it not there) is given a node that is not the one that stays on its shard for any request:
//       of the shard's good nodes the one farthest on, the lowest-numbered of those as far (keep_far;
//       without it the lowest-numbered good one); with no request there, the lowest-numbered node
//   R10 recompute: on some shard no node has a usable state of the request in this attempt, by the nodes' own
//       records or their silence, and the view has no state of it a node of it would take (holders_give: a
//       checkpoint within C6's bounds, farther than every state of the shard a node is stuck at, held by a node
//       there, not a dead end it remembers; in an attempt from -1 the empty state, while no node of the shard is
//       stuck), while a step still to be made needs that shard (needed_only: its stage has not done the last step,
//       and it is the last stage or the next stage, needed itself, does not hold the last step's input on every
//       shard), whether or not every shard has a ready node (recompute_loading; without it, or without
//       empty_checkpoint or holders_give, only once every shard has one): the request's attempt goes up by one, and
//       every node that hears of it computes from the attempt's start again: the common checkpoint (C3: the greatest
//       step every shard has a checkpoint of on a holder that is there, written by its storage, none found at a dead
//       end since: dead_starts, dead_ends), or the empty state when that is older than the greatest level below it
//       has told (C5)
//   C2  in its poll to a node whose record has no usable state of the request in this attempt, it tells the
//       holders it counts of the node's shard's checkpoints (holders_give), and the last stage's step in this
//       attempt it knows (C6's bound)
// A client that sees a greater attempt of its request than its own (another client's doing: a
// delegate) follows it.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <vector>

#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/relay.h"

struct ClientProtocol {
	struct Seen {			// what the client has of a node
		Record rec;		// its newest record
		uint64_t t = 0;		// when that was taken (0: none yet)
		uint32_t poll = 0;	// the latest poll the node answered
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
	int32_t below = -1;		// C3 (two_levels): the level below, the common checkpoint told before it in
					// this attempt (at first the start): the nodes drop what is older (C4)
	int32_t told = -1;		// C3: the greatest common checkpoint it has ever told, never below common
	int32_t told_below = -1;	// C3: the greatest level below it has ever told: older checkpoints may be gone,
					// so it neither starts from (C5) nor tells one older (without two_levels: told)
	int32_t tok_top = -1;		// C6's bound: the greatest step whose token it has, made in this attempt
	// the tokens
	std::map<int, int32_t> toks;	// by number (0: the first generated)
	std::vector<int32_t> out;	// those in order from the first
	std::vector<uint64_t> tok_t;	// when each came
	uint64_t tok_last = 0, t_want = 0;
	// what the nodes said
	std::vector<Seen> seen;		// by node
	std::vector<int32_t> shard_of;	// the shard each node was last known on (at first: its home)
	std::vector<Contact> contacts;	// by node: what the client heard from it, and sent it (relay.h)
	std::vector<std::map<int, uint64_t>> hearers;	// by node: the nodes that said they heard from it, and
							// when they last did (ask_neighbours)
	std::vector<uint64_t> heard_by_neighbours;	// by node: the latest of those times (0: none)
	uint32_t poll_no = 0;
	static constexpr uint32_t POLLS_KEPT = 64;
	std::array<uint64_t, POLLS_KEPT> polled{};	// when each of the latest POLLS_KEPT polls went, by number mod POLLS_KEPT
	std::vector<uint32_t> poll_gap, poll_due;	// by node: the periods between its polls while it is gone, the
							// poll it is next polled in (backoff_max)
	std::vector<uint32_t> last_probe;	// by node: the latest poll it was polled (and asked of) in
	mutable std::vector<char> probe_now;	// by node: a pending decision rests on whether it is there: polled in every poll
	uint32_t done_poll = 0;			// the first poll that said it has every token (0: none yet)
	// C5 (dead_starts): the steps a recomputation started from and found at a dead end; by step, by shard
	// at a dead end there, the holders counted as having its checkpoint then
	std::map<int32_t, std::map<int, std::set<int>>> dead_starts;
	// C2 (holders_give): by node, the holders of its shard's checkpoints the client told it last, by step
	struct Listed {
		uint32_t poll;		// the poll that told it
		uint64_t attempt;
		int shard;
		std::map<int32_t, std::set<int>> holders;
	};
	std::map<int, Listed> listed;
	// C5 (dead_ends): by shard and step, a checkpoint found at a dead end, with the holders told then: it is not
	// counted again (C3, C2, R10) until a holder not among them says it has it
	std::map<std::pair<int, int32_t>, std::set<int>> dead_ends;
	uint64_t t_poll = 0;
	std::map<int, uint64_t> pend;				// by shard: an assignment sent for it, when
	struct Sent {
		uint64_t version, t;	// the node's record's version it was sent for, when
		uint32_t poll;		// the latest poll sent before it
		int shard;		// the shard it gave the node
	};
	std::map<int, Sent> sent;				// by node: the assignment it was sent last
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
	ClientProtocol(const Layout &l, const Settings &s, Net &io_, int id_, uint32_t req_id_, std::vector<int32_t> prompt,
		       int n_gen, std::vector<int32_t> have = {});
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);
	bool done() const { return (int)out.size() >= req.n_gen; }
	// it has said it has every token (POLL_DONE), and every node not gone has answered since
	bool told_done() const;
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }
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
	void heard_of(int r, const HeardOf &h, uint64_t asked);	// what node r said it has of another (ask_neighbours), in
								// an answer to a question sent at `asked` (0: not known)

	// What period() goes by: the newest records of the nodes that are there, by node, and the picture they make
	using View = std::map<int, const Seen *>;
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
	// what the view says (functions of it and of what the client has done)
	View view() const;
	uint64_t greatest_attempt(const View &v) const;
	Picture picture(const View &v) const;
	// the checkpoints (docs/protocol.md; the node's side is checkpoints.cpp): the common checkpoint the view
	// makes (C3), the one it tells from now on (C3), the step a recomputation starts from (C5)
	int32_t common_checkpoint(const View &v, bool fresh_only) const;
	int32_t common_to_tell(int32_t made) const;
	int32_t recompute_from(int32_t made) const;
	int32_t floor_told() const { return set.two_levels ? told_below : told; }
	// C5: X(q, step) is a dead end it remembers, and none of `holders` is one it was not found at then
	bool remembered_dead(int q, int32_t step, const std::set<int> &holders) const;
	// D2: by step, the nodes in the view that hold a checkpoint of shard q, written or not
	std::map<int32_t, std::set<int>> holders_of(int q, const View &v) const;
	// C6's bound: the last stage's step in this attempt it knows
	int32_t last_step(const View &v) const;
	// C2: the holders to tell node `self` of shard q, whose state, if any, is at lo - 1: the farthest step
	// within C6's bounds and the next lower, 8 each
	std::vector<std::pair<int32_t, int>> holders_for(int q, int32_t lo, int self, const View &v, uint32_t latest) const;
	bool reachable(int q, const View &v) const;
	void dead_ends_seen(const View &v);
	bool without_node(int q, const Picture &pic) const;
	std::vector<Move> movable(int q, const View &v, const Picture &pic) const;
	int fetch_from(int x, int q, const View &v) const;
	bool loading_decides() const;
	bool all_ready(const Picture &pic) const;
	bool without_state(int q, const View &v, const Picture &pic) const;
	bool needed(int q, const View &v) const;
	std::vector<int> broken(const View &v, const Picture &pic, std::vector<int> *lacking = nullptr) const;
	void dead_start(const std::vector<int> &shards, const View &v);
	// what the client does on them
	void follow(uint64_t top);
	void refresh(View &v);
	void assign(const View &v, Picture &pic);
	void recompute(const std::vector<int> &shards, int32_t start);
	void poll();
	// not there: not heard of within gone_ms (Contact::there), by the client or by the node's neighbours
	// (ask_neighbours); one never heard of is there for gone_ms from the client's start
	bool gone(int n) const
	{
		if (set.ask_neighbours && heard_by_neighbours[n] && now - heard_by_neighbours[n] <= ms_ns(set.gone_ms))
			return false;
		return contacts[n].heard ? !contacts[n].there(set, now) : now - t0 > ms_ns(set.gone_ms);
	}
	// not there on evidence of a known age: gone, and polled (and asked of) in the latest poll, the one the client
	// decides on (R7), without being heard of since. A node gone that the backoff did not poll in it may be back (a
	// cut or a switch down that ended after its last turn, while the others answered): a decision that would take it
	// as not there waits; a gone node a pending decision rests on is polled in every poll (probe_now)
	bool absent(int n) const { return gone(n) && last_probe[n] == poll_no; }
	// quiet (quiet_waits): there, and not heard of for two poll periods, by the client or by the node's
	// neighbours: what its record says is of an age the client cannot bound; neither relied on nor taken as gone
	bool quiet(int n) const
	{
		const uint64_t last = std::max({ contacts[n].heard, set.ask_neighbours ? heard_by_neighbours[n] : 0, t0 });
		return set.quiet_waits && !gone(n) && now - last > 2 * ms_ns(set.poll_ms);
	}
	int keep(int32_t step) const { return step < M ? set.chunks_kept : set.steps_kept; }
};
