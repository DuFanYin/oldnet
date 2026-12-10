// A conversation's client (the design notes, R7 - R10): the one place where the two decisions
// are made. Like the protocol core it does no I/O and reads no clock.
//
//   R7  every ask period it asks every node for its record; a node is not there once the client
//       itself has waited gone_ms for it in vain. What makes it act (a seat without a node to fill,
//       a seat without a usable state, the node it moves and the one that stays) is taken from the
//       answers to its latest asking only. That a seat has a ready node is taken from the node's
//       newest record while the node is there (M40)
//   R8  it hands the request to the nodes of group 0 and asks for the tokens it lacks by name
//   R9  fill: a seat with no node on it (none ready, none reading its share, every node last seen on
//       it not there) is given a node that is not the lowest-numbered good one of its seat for any
//       conversation
//   R10 start over: every seat has a ready node, and on some seat no node has a usable state of the
//       conversation in this round, by the nodes' own records or their silence: the conversation's
//       round goes up by one, and every node that hears of it computes from the round's start again:
//       the common save (M45: the greatest step every seat has a save of on a node heard from in the
//       latest asking), or the empty state when that is older than the common save it has told
// A client that sees a greater round of its conversation than its own (another client's doing: a
// delegate) follows it.
#pragma once
#include <functional>
#include <map>
#include <vector>

#include "swarm/core/core.h"

struct Client {
	struct Stat {
		Record rec;
		uint64_t t = 0;		// when it was heard
		uint32_t poll = 0;	// the asking it answers
	};
	struct StartOver {
		uint64_t t;
		std::vector<int> seats;	// the seats without a usable state
		uint64_t round;		// the new round
	};

	const Layout &lay;
	const Settings &set;
	Net &io;
	const int id;			// its endpoint (>= lay.N)
	const uint32_t conv;
	Request req;
	int M = 0;			// the prompt's steps
	uint64_t now = 0, t0 = 0;
	bool on = false;
	uint64_t round = make_round(1, -1);
	int32_t common = -1;		// the common save it tells the nodes in this round (M45): a start-over
					// sets it to the round's start (M48)
	int32_t told = -1;		// the greatest it has ever told: older saves may be gone, so it neither
					// starts from nor tells one older (M48)
	// the tokens
	std::map<int, int32_t> toks;	// by number (0: the first generated)
	std::vector<int32_t> out;	// those in order from the first
	std::vector<uint64_t> tok_t;	// when each came
	uint64_t tok_last = 0, t_want = 0;
	// what the nodes said
	std::vector<Stat> stat;
	std::vector<int32_t> seat_of;	// the seat each node was last known on (at first: its home)
	std::vector<uint64_t> heard;	// by node: when last heard from, directly or passed on
	std::vector<uint64_t> direct;	// ... directly (M47)
	std::vector<uint64_t> relayed;	// ... when a question to it last also went through others
	uint32_t poll_no = 0, from_poll = 0;	// answers to askings before from_poll do not count
	uint64_t t_poll = 0;
	std::map<int, uint64_t> pend;				// by seat: an assignment sent for it, when
	std::map<int, std::pair<uint32_t, uint64_t>> sent;	// by node: assigned at this version, when
	std::map<int, uint64_t> refused;			// by node: when it did not take one
	std::map<int, std::pair<int, int>> copying;		// by node assigned a seat whose share it copies:
								// the seat, the node it copies from; until it is
								// ready there, on another seat, or gone
	// For the drill only (swarm/drill/): its counterfactuals, its judging of every start-over, and a
	// broken client to check that its checks see one. A real client leaves them as they are.
	struct Drill {
		bool no_startover = false;
		bool blind = false;	// a broken client: it starts over as soon as one ready node of a seat
					// has no usable state, whatever the others have and whether or not tokens
					// are still coming; and it fills a seat with any node, a seat's
					// lowest-numbered good one too
		std::function<bool(const std::vector<int> &)> on_startover;	// before the round goes up; false: not now
	} drill;
	std::vector<StartOver> startovers;
	uint64_t assigns = 0;
	int via = -1;			// the node that passed on the message being handled
	uint64_t rng = 0;

	// have: the generated tokens the user already has (a delegate's taking over)
	Client(const Layout &l, Net &io_, int id_, uint32_t conv_, std::vector<int32_t> prompt, int n_gen,
	       std::vector<int32_t> have = {});
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);
	void tick(uint64_t t);
	bool done() const { return (int)out.size() >= req.n_gen; }
	uint64_t tick_ns() const { return lay.ns(set.tick_ms); }
	// its prompt and the tokens to generate fit in a node's state (Settings::ctx)
	bool fits() const { return set.ctx <= 0 || (int64_t)req.prompt.size() + req.n_gen - 1 <= set.ctx; }

	Msg msg(Kind k) const;
	void ask_to(int n, Msg &&m);		// a question, also through other nodes when n has been quiet
	void answer(int n, Msg &&m, bool reliable);
	void hand_in();
	void period();
	void want();
	bool gone(int n) const { return now - (heard[n] ? heard[n] : t0) > lay.ns(set.gone_ms); }
	int keep(int32_t step) const { return step < M ? set.K_seg : set.K; }
};
