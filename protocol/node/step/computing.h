// Computing a request's steps at this node (docs/protocol.md, "Computing"; the integrated model's Half, Finish): what
// computing's rules see of a request (StepRequest), and what it waits for.
#pragma once
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "protocol/io.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/kv_cache/kv_cache_chain.h"
#include "protocol/node/step/step_computation.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"

namespace protocol {

// A request as this node has it, as far as computing its steps goes: its KV cache chain's slice (KvCacheRequest), the step
// being computed, and on a node of a stage before the last, the step whose head's input its rows are computed on
// (head_allreduce)
struct StepRequest : KvCacheRequest {
	StepComputation computing;
	HeadRows head;
};

// The head's input of step i is taken, on a node of a stage before the last, while its rows of it are to be computed
// (takes_head_input).
bool takes_head_input(const StepRequest &c, int32_t i, const NodeContext &node);

// Computing (computing.cpp): the rules of computing a request's steps on this node. They hold no KV cache: they read and
// write a request's things up to its step (StepRequest) and call the compute side; what is made here is handed back to
// the core, which pushes it (Pushing) and looks at what the request waits for (Pulling) in its order. The node's memory
// at its most (Node::measure) is measured through `measure`, which reads every request.
class Computing {
public:
	Computing(const NodeContext &node, const Link &link, ComputeSide &cmp, NodeCounts &counts, NodeLog &log,
		  std::function<void()> measure)
		: node(node), link(link), cmp(cmp), counts(counts), log(log), measure(std::move(measure))
	{
	}

	// What it waits for now: the checkpoint it pulls to take; on a node of a stage before the last, the head's input of a
	// step whose partial sum of the head it promised; with a KV cache, the step being computed's all-reduce
	// (StepComputation::missing), or the next step's input; loading its shard, what the first step from the start needs
	std::vector<ValueName> wanted(const StepRequest &c, const StoredCheckpoints::OfRequest *held) const;

	// The request's shape heard (M, last): learned, or WRONG; the request itself, taken if it fits: the tokens its
	// sender has, set by the core from step M - 1 on (nullopt: not taken)
	void shape_in(StepRequest &c, int32_t M, int32_t last);
	std::optional<std::vector<int32_t>> request_in(StepRequest &c, const Msg &m);
	// Does this node take value n (or a piece of it) now (Retain)
	bool takes(const StepRequest &c, const ValueName &n, const Msg &m) const;

	// The compute side's KV cache of the request goes, and the step or the head's rows it computes with it; a KV cache
	// after step `step` takes its place (KV cache transfer, a checkpoint)
	void forget(StepRequest &c);
	void kv_cache_taken(StepRequest &c, int32_t step, int32_t n_past);

	// The next step, if it can begin (admitted: stage 0 may begin step 0 of it, prompts_at_once): begun, or not now;
	// computing a step already, its all-reduce gathered (GATHER: Node::gather); its input not here, what it waits for
	// looked at (WAIT: Node::wait_for)
	enum class Next : uint8_t { none, gather, wait };
	Next advance(StepRequest &c, bool admitted);

	// What the compute side gives back of the step being computed. Its partial sum of an all-reduce, kept: a value made
	// whole or in slices, pushed by the loop (Node::value_made, Pushing::push_slices), or a partner's of the head (NONE)
	enum class Made : uint8_t { none, whole, slices };
	Made partial_out(StepRequest &c, uint32_t allreduce, std::vector<char> &&partial, size_t own);
	// The all-reduce being computed, by its plan, from the first segment not made (Node::gather): the segment to begin
	// at (none: being added, or every one made, its sum given the compute side then); each in turn, its inputs all here:
	// what it put together here, kept (pushed by the core: the next follows), or nullopt (given to the compute side to
	// add, joined, or its inputs not all here: the gathering stops)
	static constexpr size_t no_segment = SIZE_MAX;
	size_t reduce_begin(StepRequest &c);
	std::optional<ValueName> reduce_segment(StepRequest &c, size_t at);
	// What the compute side added of the all-reduce being computed: the sum whole ends it (gathered: false); this node's
	// rank's slice of the sum, kept (pushed by the core if new: push), and the gathering goes on (gathered: true)
	struct Summed {
		bool gathered = false;
		std::optional<ValueName> push;
	};
	Summed sum_out(StepRequest &c, uint32_t allreduce, std::vector<char> &&sum);
	// the last stage's input to the head of the step being computed, kept: pushed by the core (nullopt: not one)
	std::optional<ValueName> hidden_out(StepRequest &c, int32_t step, std::vector<char> &&hidden);
	// On a node of a stage before the last, the head's input of a step that came, of which its rows are not computed
	// yet, to the compute side; its rows' best of it, kept as its partial sum of the head (pushed by the core: nullopt,
	// not one); the head's input of that step used
	void head_next(StepRequest &c);
	std::optional<ValueName> head_made(StepRequest &c, int32_t step, std::vector<char> &&argmax);
	void head_input_used(StepRequest &c, int32_t step);
	// The step done: its KV cache after it; what this stage hands on of it, kept (pushed by the core), on a stage before
	// the last
	void done(StepRequest &c, int32_t step);
	ValueName handed_on(StepRequest &c, int32_t step, const std::vector<char> &hidden);

private:
	void first_step_missing(const StepRequest &c, std::vector<ValueName> &out) const;
	bool in_slices(int g, uint32_t allreduce, int T) const;
	bool early_room(const StepRequest &c, const Msg &m, int32_t next, int next_allreduce) const;
	bool job_from_tokens(StepRequest &c, int32_t i, bool admitted, StepJob &j, Next &next);
	bool job_from_input(StepRequest &c, int g, int32_t i, StepJob &j, Next &next);
	bool gathered(StepRequest &c, const AllreduceSegment &s);
	void summed(StepRequest &c, uint32_t allreduce, const ValueName &sum);
	void summed_slices(StepRequest &c, uint32_t allreduce);
	void drop_partials(StepRequest &c, uint32_t allreduce);

	const NodeContext &node;
	const Link &link;
	ComputeSide &cmp;
	NodeCounts &counts;
	NodeLog &log;
	const std::function<void()> measure;
};

}	// namespace protocol
