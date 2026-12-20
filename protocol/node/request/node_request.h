// A request as this node has it (NodeRequest): the integrated model's request at a node, its core (which attempt it
// follows, its KV cache, the values it holds, what it waits for) and the step being computed, and beside it the
// evidence this node has of it (RequestEvidence). The core is written by the request's own rules alone, in this folder
// (RequestActions, Computing, KvCacheChain: those named as the spec's actions are its transitions, the rest prepare
// them); everything else reads it.
// The evidence is written as it is heard. How the request is delivered is delivery's (RequestDelivery,
// delivery/request_delivery.h), which holds it.
#pragma once
#include <cstdint>

#include "protocol/completed_checkpoint.h"
#include "protocol/msg.h"
#include "protocol/node/kv_cache/kv_cache_source.h"
#include "protocol/node/kv_cache/kv_cache_state.h"
#include "protocol/node/values/value_wait.h"
#include "protocol/node/membership/peer_records.h"
#include "protocol/node/membership/request_coordinators.h"
#include "protocol/node/step/head.h"
#include "protocol/node/step/step_computation.h"
#include "protocol/node/values/value_answers.h"
#include "protocol/node/values/value_store.h"
#include "protocol/request_steps.h"

namespace protocol {

// The completed checkpoint of a request as its coordinators' polls tell it (Advance): it only rises
class CompletedCheckpoint {
public:
	int32_t step() const { return step_; }
	// a poll tells it is at `step`: true if it rose
	bool rise(int32_t step)
	{
		if (step <= step_)
			return false;
		step_ = step;
		return true;
	}

private:
	int32_t step_ = -1;
};

// What this node heard of a request, each from its source: its coordinators (when one was last heard of, and those
// heard here); the other nodes' records of it; what the nodes asked about what it waits for answered, in this wait;
// its partial sums of the head a node asked for (on a stage before the last); the completed checkpoint, as its
// coordinators' polls tell it (it only rises); and where the attempt's start is, as its coordinator told
struct RequestEvidence {
	RequestCoordinators coordinators;
	PeerRecords peers;
	ValueAnswers answers;
	HeadDemands head_demands;
	CompletedCheckpoint completed_checkpoint;
	KvCacheSource start;
};

class NodeRequest {
public:
	// which request and attempt, and when this node took the attempt up
	uint32_t id() const { return id_; }
	uint64_t attempt() const { return attempt_; }
	uint64_t t_attempt() const { return t_attempt_; }
	// over: its coordinator has every token (it keeps the tokens alone, and does nothing more for it)
	bool over() const { return over_; }
	// what the request is: its prompt and tokens to generate, its steps
	const RequestShape &shape() const { return shape_; }
	// its values, each from the first that is known of it to its going: Retain, what this node made until every
	// shard's progress is retention_steps steps past it (each all-reduce's sum, what the stage hands on), and what it
	// takes and has not used yet (the next step's input, the other shards' partial sums); its tokens
	const ValueStore &values() const { return values_; }
	// its KV cache on the compute side, and the checkpoint it saves
	const KvCacheState &kv_cache() const { return kv_cache_; }
	// what it waits for (Pull), and whether that is lost
	const ValueWait &wait() const { return wait_; }
	// the step being computed; on a node of a stage before the last, the step whose head's input its rows are
	// computed on (head_allreduce)
	const StepComputation &computing() const { return computing_; }
	const HeadRows &head() const { return head_; }
	// what a message about it from this node says of it, now
	RequestTag tag(uint64_t now) const { return { id_, attempt_, heard.coordinators.age(now) }; }

	RequestEvidence heard;

private:
	friend class RequestActions;
	friend class Computing;
	friend class KvCacheChain;

	uint32_t id_ = 0;
	uint64_t attempt_ = 0;
	uint64_t t_attempt_ = 0;
	bool over_ = false;
	RequestShape shape_;
	ValueStore values_;
	KvCacheState kv_cache_;
	ValueWait wait_;
	StepComputation computing_;
	HeadRows head_;
};

// The step it works from in its attempt (the integrated model's WorksFrom): its KV cache's, or with none the attempt's
// start, which it takes once ready
inline int32_t works_from(const NodeRequest &c)
{
	return c.kv_cache().held() ? c.kv_cache().done() : attempt_start(c.attempt());
}
// It can progress from its KV cache (the integrated model's CanProgressFrom): the node ready (`ready`), the KV cache
// held, and not at a lost value
inline bool can_progress_from(const NodeRequest &c, bool ready)
{
	return ready && c.kv_cache().held() && !c.wait().lost();
}
// It can progress, as its record says (the integrated model's NodeCanProgress; RequestStatus::can_progress): its KV
// cache's next step is not at a lost value; or, with no KV cache, loading its shard, what the first step from the
// attempt's start needs is not lost (Computing::wanted), and ready, the start's checkpoint it pulls is not (every
// location there has said it has not: The attempt's start)
inline bool node_can_progress(const NodeRequest &c, bool ready)
{
	return c.kv_cache().held() ? can_progress_from(c, ready) : !c.wait().lost();
}
// the checkpoints a recomputation may start from, which its storage keeps (Drop): the attempt's start, and the completed
// checkpoint and those after it
inline CheckpointRetention checkpoint_retention(const NodeRequest &c)
{
	return CheckpointRetention{ c.heard.completed_checkpoint.step(), attempt_start(c.attempt()) };
}

}	// namespace protocol
