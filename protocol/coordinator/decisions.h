// A request's coordinator's two decisions (Assign, Recompute; docs/protocol.md): the shards as each period's view shows
// them and Recompute's judgement on it (ShardSummary), and Assign's choices and what it sent (Assignments). Like the
// view (node_view.h), each holds its own state, which only its methods write, reads what it is given and sends nothing;
// the coordinator (coordinator.h) decides on them in its period, sends and logs. Assignments reads the summary.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "protocol/coordinator/node_view.h"
#include "protocol/layout.h"
#include "protocol/leave_guard.h"
#include "protocol/msg.h"

namespace protocol {

// What a period's view tells of the coordinator's request (request_id), each drawn on the nodes' records in it: the
// conclusions the coordinator polls and decides by. Rules on the view, not what it has of a node (NodeView).
// the greatest attempt of the request the view tells of (0: none)
uint64_t greatest_attempt(const View &v, uint32_t request_id);
// The last stage's step in the attempt as the view tells it: by the tokens made in it that the coordinator has (the
// greatest: last_token_step) and the steps the last stage's nodes in it have done; at least the attempt's start
int32_t last_stage_progress(const View &v, const Layout &layout, uint32_t request_id, uint64_t attempt, int32_t last_token_step);
// LowestProgress: the lowest progress in the attempt as the view tells them (what the polls tell, for
// retention). A shard's progress (ShardProgress) is the farthest step a node of it in the view (ready or loading it) has done
// in the attempt, and the attempt's start for one without such a node: a node with no KV cache, or of an older attempt,
// works from the start, which it takes
int32_t lowest_progress(const View &v, const Layout &layout, uint32_t request_id, uint64_t attempt);

// The shards as a period's view shows them (the picture): the nodes ready on each and loading it, the requests' attempts,
// and on each shard the ready nodes whose record says their KV cache of a request can progress in its attempt. Drawn anew every
// period; Recompute's judgement is made on it and on the view.
class ShardSummary {
public:
	// the picture of view v, the coordinator's request (request_id) in its attempt, whose last step is `last` (the step that
	// gives the last token); it holds v, which outlives it unchanged
	ShardSummary(const Layout &l, uint32_t request_id, uint64_t attempt, int32_t last, const View &v);

	const View &view() const { return v; }

	const std::vector<int> &ready(int q) const { return ready_[q]; }
	const std::vector<int> &loading(int q) const { return loading_[q]; }
	// by request: the greatest attempt heard (this one's: the coordinator's own)
	const std::map<uint32_t, uint64_t> &attempts() const { return attempts_; }
	// by request and shard: the ready nodes whose record says their KV cache can progress in that attempt
	const std::map<uint32_t, std::vector<std::vector<int>>> &can_progress_nodes() const { return can_progress_nodes_; }
	void without(int n);	// node n left out (assigned)

	// Recompute: shard q is stalled (of the nodes last known on it: NodeView::on)
	bool stalled(int q) const;
	// Recompute: a step still to be made needs shard q
	bool must_make(int q) const;
	// The completed checkpoint the view makes: the greatest step up to `latest_token_step` (the step of the latest token the coordinator has)
	// every shard has a checkpoint of, written, on a location that is alive (-1: none); fresh_only: on one not suspect
	int32_t completed_checkpoint(int32_t latest_token_step, bool fresh_only) const;
	// The start: every shard has a checkpoint of `step`, written, on a location that is alive (the empty KV cache, -1:
	// always); fresh_only: on one not suspect
	bool stored(int32_t step, bool fresh_only) const;

private:
	const Layout &layout;
	const uint32_t request_id;
	const uint64_t attempt;
	const View &v;		// the view it is the picture of
	std::vector<char> done_, holds_;	// by stage: past the last step; by shard: holding its input (must_make)
	std::vector<std::vector<int>> ready_, loading_;	// by shard
	std::map<uint32_t, uint64_t> attempts_;
	std::map<uint32_t, std::vector<std::vector<int>>> can_progress_nodes_;

	// by shard, the steps of its checkpoints written on a location that is alive (fresh_only: not suspect)
	std::vector<std::set<int32_t>> written(bool fresh_only) const;
};

// Assign: what the coordinator sent (pend, sent), and its choices: whether a shard is without a node, who can go to it,
// and whether a node that does not store it can have its weights.
class Assignments {
public:
	struct Move {			// a node that can go to another shard
		int node = -1;
		std::vector<NodeProgress> farthest;	// by request: the node that stays on the shard it leaves
	};
	struct Sent {
		uint64_t version, t;	// the node's record's version it was sent for, when
		uint32_t poll;		// the latest poll sent before it
		int shard;		// the shard it gave the node
	};

	Assignments(const Layout &l, const Settings &s) : layout(l), set(s) {}

	static bool stores(const NodeRecord &r, int q);	// its storage holds shard q, by its record

	// node n refuses an assignment to `shard`: when the coordinator sent it (0: not known), and it is over
	uint64_t refused(int n, int shard);
	// what it sent, by the view; a node assigned and not yet seen to have moved is left out of the view
	void refresh(View &v);
	// shard q has no node (all_failed: none is ready on it or loading it, and every node last known on it has failed)
	bool without_node(int q, const ShardSummary &summary, const PollSchedule &polls, bool &all_failed) const;
	// who can go to shard q, in the order they are taken (movable: storing the shard, then holding its stage's tables,
	// then by number); of them, by shard (possible_moves)
	std::vector<Move> movable(int q, const ShardSummary &summary) const;
	std::vector<Move> possible_moves(const ShardSummary &summary) const;
	// shard q's weights are in the storage of a node of view v other than x, not suspect: x can pull them (ShardPulling, at
	// the node: it finds such nodes itself)
	bool held_elsewhere(int x, int q, const View &v) const;
	// node x (its record at `version`) is assigned shard q now, after poll `poll`
	void assigned(int x, int q, uint64_t version, uint64_t now, uint32_t poll);
	// the nodes assigned a shard and not yet seen to have moved (polled: Coordinator::poll)
	std::vector<int> pending() const
	{
		std::vector<int> out;
		for (const auto &[n, a] : sent)
			out.push_back(n);
		return out;
	}

private:
	const Layout &layout;
	const Settings &set;
	std::map<int, uint64_t> pend;	// by shard: an assignment sent for it, when
	// how long an assignment sent is waited for when its node does not answer, in poll periods: the node's record shows
	// it by the next poll; the two more are for a poll or its answer lost (chosen so, not measured)
	static constexpr uint64_t assignment_wait_polls = 3;
	std::map<int, Sent> sent;	// by node: the assignment it was sent last
};

}	// namespace protocol
