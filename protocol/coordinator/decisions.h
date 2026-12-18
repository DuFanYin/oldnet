// A request's client's two decisions (Assign, Recompute; docs/protocol.md): the shards as each period's view shows
// them and Recompute's judgement on it (ShardSummary), and Assign's choices and what it sent (Assignments). Like the
// view (node_view.h), each holds its own state, which only its methods write, reads what it is given and sends nothing;
// the client (client.h) decides on them in its period, sends and logs. Assignments reads the summary.
//
//   Assign: a shard with no node on it (none ready, none loading it, every node last seen on it not there) is given a
//       node that is not the one that stays on its shard for any request: of the shard's good nodes the one farthest
//       on, the lowest-numbered of those as far; with no request there, the lowest-numbered node
//   Recompute: a shard is stuck: a step still to be made needs it (its stage has not done the last step, and it is the
//       last stage or the next stage, needed itself, does not hold the last step's input on every shard), nodes last
//       known on it are there, each has heard of this attempt, and none can go on by its own record
//       (RequestStatus::usable: its next step's input or sum is at a dead end; with no state, it cannot have the
//       attempt's start). The request's attempt goes up by one, and every node that hears of it drops its state and
//       takes the attempt's start (The start): the common checkpoint, if every shard has it written on a holder that is
//       there; else the empty state. The common checkpoint: the greatest step every shard has a checkpoint of, written
//       by the storage of a holder that is there, whose token the client has (an attempt from it makes the later ones);
//       it only rises
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "protocol/coordinator/node_view.h"
#include "layout/layout.h"
#include "protocol/msg.h"

struct ProtocolTest;	// what the protocol's tests set that no event sets as they need it (tests/protocol/harness.h)

namespace protocol {

// What a period's view tells of the client's request (req_id), each drawn on the nodes' records in it: the
// conclusions the client polls and decides by. Rules on the view, not what it has of a node (NodeView).
// the greatest attempt of the request the view tells of (0: none)
uint64_t greatest_attempt(const View &v, uint32_t req_id);
// The last stage's step in the attempt as the view tells it: by the tokens made in it that the client has (the
// greatest: tok_top) and the steps the last stage's nodes in it have done; at least the attempt's start
int32_t last_step(const View &v, const Layout &lay, uint32_t req_id, uint64_t attempt, int32_t tok_top);
// LeastFront: the least of the shards' fronts in the attempt as the view tells them (what the polls tell: the
// window). A shard's front (ShardFront) is the farthest step a node of it in the view (ready or loading it) has done
// in the attempt, and the attempt's start for one without such a node: a node with no state, or of an older attempt,
// works from the start, which it takes
int32_t least_front(const View &v, const Layout &lay, uint32_t req_id, uint64_t attempt);

// The shards as a period's view shows them (the picture): the nodes ready on each and loading it, the requests' attempts,
// and on each shard the ready nodes whose record says their state of a request is usable in its attempt. Drawn anew every
// period; Recompute's judgement is made on it and on the view.
class ShardSummary {
public:
	// the picture of view v, the client's request (req_id) in its attempt; it holds v, which outlives it unchanged
	ShardSummary(const Layout &l, uint32_t req_id, uint64_t attempt, const View &v);

	const View &view() const { return v; }

	const std::vector<int> &ready(int q) const { return ready_[q]; }
	const std::vector<int> &loading(int q) const { return loading_[q]; }
	// by request: the greatest attempt heard (this one's: the client's own)
	const std::map<uint32_t, uint64_t> &attempts() const { return attempts_; }
	// by request and shard: the ready nodes whose record says their state is usable in that attempt
	const std::map<uint32_t, std::vector<std::vector<int>>> &goods() const { return goods_; }
	void without(int n);	// node n left out (assigned)

	// Recompute: shard q is stuck (last: the step that gives the last token). blind: a broken client (the simulation's),
	// which takes a shard for stuck as soon as one ready node of it cannot go on, whatever the others say and whether or
	// not a step needs it
	bool stuck(int q, int32_t last, bool blind) const;
	// Recompute: a step still to be made needs shard q
	bool needed(int q, int32_t last) const;
	// The common checkpoint the view makes: the greatest step up to `upto` (the step of the latest token the client has)
	// every shard has a checkpoint of, written, on a holder that is there (-1: none); fresh_only: on one not quiet
	int32_t common_checkpoint(int32_t upto, bool fresh_only) const;
	// The start: every shard has a checkpoint of `step`, written, on a holder that is there (the empty state, -1:
	// always); fresh_only: on one not quiet
	bool stored(int32_t step, bool fresh_only) const;

private:
	const Layout &lay;
	const uint32_t req_id;
	const uint64_t attempt;
	const View &v;		// the view it is the picture of
	std::vector<std::vector<int>> ready_, loading_;	// by shard
	std::map<uint32_t, uint64_t> attempts_;
	std::map<uint32_t, std::vector<std::vector<int>>> goods_;

	// by shard, the steps of its checkpoints written on a holder that is there (fresh_only: not quiet)
	std::vector<std::set<int32_t>> written(bool fresh_only) const;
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
