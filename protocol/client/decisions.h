// A request's client's two decisions (Assign, Recompute; docs/protocol.md): the shards as each period's view shows
// them and Recompute's judgement on it (ShardSummary), and Assign's choices and what it sent (Assignments). Like the
// view (node_view.h), each holds its own state, which only its methods write, reads what it is given and sends nothing;
// the client (client.h) decides on them in its period, sends and logs. Assignments reads the summary.
//
//   Assign: a shard with no node on it (none ready, none loading it, every node last seen on it not there) is given a
//       node that is not the one that stays on its shard for any request: of the shard's good nodes the one farthest
//       on, the lowest-numbered of those as far; with no request there, the lowest-numbered node
//   Recompute: on some shard no node has a usable state of the request in this attempt, by the nodes' own records or
//       their silence, and the view has no state of it a node of it would take (any_holder: a checkpoint within Get's
//       bounds, farther than every state of the shard a node is stuck at, held by a node there, not a dead end it
//       remembers; in an attempt from -1 the empty state, while no node of the shard is stuck), while a step still to
//       be made needs that shard (its stage has not done the last step, and it is the last stage or the next stage,
//       needed itself, does not hold the last step's input on every shard), whether or not every shard has a ready node
//       (without empty_checkpoint or any_holder, only once every shard has one): the request's attempt goes up by
//       one, and every node that hears of it computes from the attempt's start again: the common checkpoint (the
//       greatest step every shard has a checkpoint of on a holder that is there, written by its storage, none found at
//       a dead end since: RememberedDeadEnds), or the empty state when that is older than the greatest level below
//       it has told (The start)
#pragma once
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "protocol/client/node_view.h"
#include "protocol/layout.h"
#include "protocol/msg.h"

struct ProtocolTest;	// what the protocol's tests set that no event sets as they need it (tests/protocol/harness.h)

namespace protocol {

// The shards as a period's view shows them (the picture): the nodes ready on each and loading it, the requests' attempts,
// and on each shard the ready nodes whose record says their state of a request is usable in its attempt. Drawn anew every
// period; Recompute's judgement is made on it and on the view.
class ShardSummary {
public:
	// the picture of view v, the client's request (req_id) in its attempt; it holds v, which outlives it unchanged
	ShardSummary(const Layout &l, const Settings &s, uint32_t req_id, uint64_t attempt, const View &v);

	const View &view() const { return v; }

	const std::vector<int> &ready(int q) const { return ready_[q]; }
	const std::vector<int> &loading(int q) const { return loading_[q]; }
	// by request: the greatest attempt heard (this one's: the client's own)
	const std::map<uint32_t, uint64_t> &attempts() const { return attempts_; }
	// by request and shard: the ready nodes whose record says their state is usable in that attempt
	const std::map<uint32_t, std::vector<std::vector<int>>> &goods() const { return goods_; }
	void without(int n);	// node n left out (assigned)

	// Recompute decides while a shard's new node loads (empty_checkpoint and any_holder); without that, once every shard
	// has a ready node (all_ready)
	bool loading_decides() const;
	bool all_ready() const;
	// Recompute: on shard q no node has a usable state of the request in this attempt, by the view or the nodes' silence
	bool without_state(int q, bool blind) const;
	// Recompute: a step still to be made needs shard q (last: the step that gives the last token)
	bool needed(int q, int32_t last, bool blind) const;
	// Recompute: the view has a state of shard q that a node of it would take (Get), up to hi (Get's bound: the farther
	// of the last stage's step and the common checkpoint), and, once a node of q that is there is ready, none of a step
	// before the one before `line` (the kept line, kept_from)
	bool reachable(int q, const RememberedDeadEnds &dead_ends, int32_t hi, int32_t line) const;
	// Recompute: the shards without a usable state that a step still to be made needs (lacking), and of those the ones
	// that the view has no state of that a node of them would take (the result)
	std::vector<int> broken(const RememberedDeadEnds &dead_ends, int32_t last, int32_t hi, int32_t line, bool blind,
				std::vector<int> *lacking = nullptr) const;
	// The common checkpoint the view makes: the greatest step every shard has a checkpoint of on a holder that is there
	// (-1: none); fresh_only: the holders that are not quiet only
	int32_t common_checkpoint(bool fresh_only, const RememberedDeadEnds &dead_ends) const;

private:
	const Layout &lay;
	const Settings &set;
	const uint32_t req_id;
	const uint64_t attempt;
	const View &v;		// the view it is the picture of
	std::vector<std::vector<int>> ready_, loading_;	// by shard
	std::map<uint32_t, uint64_t> attempts_;
	std::map<uint32_t, std::vector<std::vector<int>>> goods_;
};

// Assign: what the client sent (pend, sent) and the fetches it started (fetching), and its choices: whether a shard is
// without a node, who can go to it, whom a node fetches the shard from.
class Assignments {
public:
	struct Move {			// a node that can go to another shard
		int node = -1;
		std::vector<StayingNode> keep;	// by request: the node that stays on the shard it leaves
	};
	struct Sent {
		uint64_t version, t;	// the node's record's version it was sent for, when
		uint32_t poll;		// the latest poll sent before it
		int shard;		// the shard it gave the node
	};

	Assignments(const Layout &l, const Settings &s) : lay(l), set(s) {}

	// by node assigned a shard it fetches: the shard, the node it fetches from; until it is ready there, on another
	// shard, or gone
	const std::map<int, std::pair<int, int>> &fetching() const { return fetching_; }
	static bool stores(const NodeRecord &r, int q);	// its storage holds shard q, by its record

	// node n refuses an assignment to `shard`: when the client sent it (0: not known), and it is over
	uint64_t refused(int n, int shard);
	// what it sent and the fetches it started, by the view; a node assigned and not yet seen to have moved is left out
	// of the view
	void refresh(View &v);
	// shard q has no node (all_gone: none is ready on it or loading it, and every node last known on it is gone)
	bool without_node(int q, const ShardSummary &pic, const PollSchedule &polls, bool &all_gone) const;
	// who can go to shard q, in the order they are taken (movable); of them, by shard (possible_moves)
	std::vector<Move> movable(int q, const ShardSummary &pic, bool blind) const;
	std::vector<Move> possible_moves(const ShardSummary &pic, bool blind) const;
	// the node shard q is fetched from by node x, one in view v that stores it (-1: none there)
	int fetch_from(int x, int q, const View &v) const;
	// node x (its record at `version`) is assigned shard q, fetched from node `from` (-1: it stores it), now, after poll
	// `poll`
	void assigned(int x, int q, uint64_t version, int from, uint64_t now, uint32_t poll);

private:
	friend struct ::ProtocolTest;
	const Layout &lay;
	const Settings &set;
	std::map<int, uint64_t> pend;	// by shard: an assignment sent for it, when
	std::map<int, Sent> sent;	// by node: the assignment it was sent last
	std::map<int, std::pair<int, int>> fetching_;
};

}	// namespace protocol
