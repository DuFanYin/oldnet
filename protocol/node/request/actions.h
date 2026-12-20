// The integrated model's actions at a node on a request's life (RequestActions, actions.cpp): each a function named as
// the spec's (or, of what the spec leaves to the code, as the transition log's), which changes the request's core at
// once (the spec's action is atomic) and writes its one line of the transition log; it sends nothing, and calls the
// compute side only to have it forget a KV cache. The rest of the spec's actions are with what prepares them: computing a
// step (Computing: MakePart, MakeSum, Finish), the KV cache chain (KvCacheChain: TakeStart, CatchUp, Save). The loop
// calls these at the moment the transition happens, then has delivery and pushing follow (the reactions) and
// looks at what the request can do next.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/io.h"
#include "protocol/msg.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/request/node_request.h"

namespace protocol {

class RequestActions {
public:
	RequestActions(const NodeContext &node, NodeLog &log, ComputeSide &cmp) : node(node), log(log), cmp(cmp) {}

	// LearnRequest: request `id`, in attempt `attempt`, comes to this node (its coordinators as heard are evidence, which
	// the loop takes in)
	void learn(NodeRequest &c, uint32_t id, uint64_t attempt);
	// The request's shape heard (M, last), of a value handed on or a KV cache taken: learned, or WRONG. The prompt's
	// steps and the last step are part of the request: the same for every node and for the whole request
	void shape_in(NodeRequest &c, int32_t M, int32_t last);
	// PullRequest: the request itself, m, taken if it fits: the tokens its sender has, set from step M - 1 on (nullopt:
	// not taken)
	std::optional<std::vector<int32_t>> pull_request(NodeRequest &c, const Msg &m);

	// Take: value n, m, that came from `from`, kept until it is used or retention lets it go: a sum takes the place of
	// the partial sums it stands for (a slice of it, for that slice of them), which go
	void take(NodeRequest &c, const ValueName &n, Msg &&m, int from);
	// a token, kept for the whole request: of step `step`; made: the attempt in which the last stage is known to have
	// done the step (of this attempt, it says how far the last stage is); mine: made here; from: the endpoint that gave
	// it (-1: made here). What it showed new (TokenIn::news): the last stage has done the step
	ValueStore::TokenIn take_token(NodeRequest &c, int32_t step, int32_t token, uint64_t made, bool mine, int from);

	// The KV cache goes, and what this node would have made of it: the step or the head's rows computed with it, the
	// snapshot being taken, what it waits for (the answers of this wait with it). The values it holds stay: a value is
	// the request's, of no KV cache or shard. Part of the actions that drop it, with no line of its own
	void drop_kv_cache(NodeRequest &c);
	// LoseKvCache: the compute side could not keep it (a blob that is not one of its shard, a step that failed)
	void lose_kv_cache(NodeRequest &c);
	// GiveBackRequest: given back to make room for request `first`, which waits to start its prompt
	// (prompts_at_once): it starts again from the empty KV cache, so nothing but the work done goes
	void give_back(NodeRequest &c, uint32_t first);
	// Follow: attempt `attempt`, of the request computed again from its start; its values go but the tokens (its KV
	// cache is gone before: drop_kv_cache)
	void follow(NodeRequest &c, uint64_t attempt);
	// EndRequest: its coordinator has every token; its values go but the tokens, and nothing more is done for it (its
	// KV cache is gone before)
	void end(NodeRequest &c);
	// ExpireRequest: no coordinator asked about it for Settings::expire_s
	void expire(const NodeRequest &c);

	// What it waits for now, w, looked at whenever that may have changed: true when that is not what it waited for, the
	// wait begun anew (the answers of the one before go)
	bool wait_for(NodeRequest &c, std::vector<ValueName> w);
	// it waits for nothing: the step it waited in is done, or its KV cache goes or is replaced (the answers of this
	// wait go)
	void wait_ends(NodeRequest &c);
	// DropValues (Retain): what nobody can need any more goes, by retention, on a shard or not; on a node of a stage
	// before the last, the head's values of no KV cache, and the partial sums of the head asked for, once the last
	// stage is past their step: that step (nullopt: on no such stage)
	std::optional<int32_t> drop_values(NodeRequest &c);
	// DeclareLost: value n, which the request waits for, is lost (lost.h): its KV cache cannot progress, and its record
	// says so, so that its coordinator recomputes
	void declare_lost(NodeRequest &c, const ValueName &n);

private:
	const NodeContext &node;
	NodeLog &log;
	ComputeSide &cmp;
};

}	// namespace protocol
