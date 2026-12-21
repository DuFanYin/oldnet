// Computing a request's steps at this node (docs/protocol.md, "Computing"; the integrated model's MakePart, Finish), and
// what a request waits for to compute its next step (wanted).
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
#include "protocol/node/request/actions.h"
#include "protocol/node/request/kv_cache_chain.h"
#include "protocol/node/step/step_computation.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"

namespace protocol {

// The head's input of step i is taken, on a node of a stage before the last, while its rows of it are to be computed
// (takes_head_input).
bool takes_head_input(const NodeRequest &c, int32_t i, const NodeContext &node);

// The all-reduce this node gathers next: of the step being computed, the first without its sum; with none computed, the
// first of the step after the one it works from (on a stage that takes a handoff, the handoff: r, the node's roles)
struct AllreduceAt {
	int32_t step = 0;
	int allreduce = 0;
};
AllreduceAt next_allreduce(const NodeRequest &c, const ValueRoles &r);

// The rows of the tables a step reads (v_rows), on a node of a stage that reads tables it does not hold
// (Layout::holds_tables): had of a node that holds them, as delivery asks them (TableRowsPulling)
struct StepRowsSource {
	virtual ~StepRowsSource() = default;
	// request c's step i, of these tokens (the step's T, after those before them its rows are of: ComputeSide::rows_history):
	// its rows, taken, if they are here; else none, and they are asked for (the step begins once they come)
	virtual std::optional<std::vector<char>> take(const NodeRequest &c, int32_t i, int T, std::vector<int32_t> &&tokens) = 0;
};

// Computing (computing.cpp): the rules of computing a request's steps on this node. They hold no KV cache: they read and
// write a request's things up to its step (NodeRequest) and call the compute side; what is made here is handed back to
// the core, which pushes it (Pushing) and looks at what the request waits for (Pulling) in its order. The node's memory
// at its most (Node::measure) is measured through `measure`, which reads every request.
class Computing {
public:
	const AllreduceForms &allreduce_forms() const { return forms; }	// the form each all-reduce goes in, and its bytes
	Computing(const NodeContext &node, const Link &link, ComputeSide &cmp, NodeCounts &counts, NodeLog &log, RequestActions &actions,
		  std::function<void()> measure)
		: node(node), cmp(cmp), forms(node.layout, link, node.set, cmp), counts(counts), log(log), actions(actions),
		  measure(std::move(measure))
	{
	}

	// What it waits for now: the checkpoint it pulls to take; on a node of a stage before the last, the head's input of a
	// step whose partial sum of the head a node asked for (HeadDemands); with a KV cache, the step being computed's all-reduce
	// (StepComputation::missing), or the next step's input; loading its shard, what the first step from the start needs
	// (held_back: the token the steps in flight hold its next step back for, the scheduling's: Policies::held_back_by)
	std::vector<ValueName> wanted(const NodeRequest &c, const StoredCheckpoints::OfRequest *held, std::optional<int32_t> held_back) const;

	// Does this node take value n (or a piece of it), m, now (Retain): no; yes; or ahead, a partial sum (a slice of one, of
	// the sum) of an all-reduce beyond the next, which is taken while it is coming already or there is room for it
	// (the loop's: Policies::early_room)
	enum class Takes : uint8_t { no, yes, ahead };
	Takes takes(const NodeRequest &c, const ValueName &n, const Msg &m) const;

	// The next step, if it can begin (the scheduling's policies, at stage 0: prompt_room, room for it among the requests in
	// their prompt; held_back, the token the steps in flight hold it back for: Policies): begun, or not now; computing a
	// step already, its all-reduce gathered (GATHER: Node::gather); its input not here, what it waits for looked at (WAIT:
	// Node::look_at_wait); BEGUN: a step began (the loop tells catching up: CatchingUp::step_begins). On a stage that reads
	// tables this node does not hold, a step begins with its rows (rows; StepJob::rows): not here, it is not begun (NONE),
	// its input left where it is
	enum class Next : uint8_t { none, begun, gather, wait };
	Next begin_step(NodeRequest &c, bool prompt_room, std::optional<int32_t> held_back, StepRowsSource &rows);

	// What the compute side gives back of the step being computed. Its partial sum of an all-reduce, kept: a value made
	// whole or in slices, pushed by the loop (Node::value_made, Pushing::push_slices), or a partner's of the head (NONE)
	enum class Made : uint8_t { none, whole, slices };
	Made make_part(NodeRequest &c, uint32_t allreduce, std::vector<char> &&partial, size_t own);
	// The all-reduce being computed, by its plan, from the first segment not made (Node::gather): the segment to begin
	// at (none: being added, or every one made, its sum given the compute side then); each in turn, its inputs all here:
	// what it put together here, kept (pushed by the core: the next follows), or nullopt (given to the compute side to
	// add, joined, or its inputs not all here: the gathering stops)
	// Besides, an all-reduce may have its sum (MakeSum): which (sum: the sum whole), and whether by the slices of it
	// (summed). What comes of it then goes, and the sum stands for this node's partial sum where that was pushed: the
	// loop's (Node::sum_made), before what is made is pushed.
	struct SumMade {
		int32_t step = 0;
		uint32_t allreduce = 0;
		ValueName sum;
		bool slices = false;
	};
	static constexpr size_t no_segment = SIZE_MAX;
	struct Begin {
		size_t at = no_segment;
		std::optional<SumMade> summed;
	};
	Begin reduce_begin(NodeRequest &c);
	struct Segment {
		std::optional<ValueName> made;
		std::optional<SumMade> summed;
	};
	Segment reduce_segment(NodeRequest &c, size_t at);
	// What the compute side added of the all-reduce being computed: the sum whole ends it (gathered: false; summed); this
	// node's rank's slice of the sum, kept (slice: what came of it goes; pushed by the core if new: push), and the
	// gathering goes on (gathered: true)
	struct Summed {
		bool gathered = false;
		std::optional<ValueName> push;
		std::optional<ValueName> slice;
		std::optional<SumMade> summed;
	};
	Summed sum_out(NodeRequest &c, uint32_t allreduce, std::vector<char> &&sum);
	// what this stage hands on of the step being computed, as soon as it is made (at the last stage, the input to the
	// head), kept: pushed by the core (nullopt: not one)
	std::optional<ValueName> hidden_out(NodeRequest &c, int32_t step, std::vector<char> &&hidden);
	// On a node of a stage before the last, the head's input of a step that came, of which its rows are not computed
	// yet, to the compute side; its rows' best of it, kept as its partial sum of the head (pushed by the core: nullopt,
	// not one); the head's input of that step used
	void head_next(NodeRequest &c);
	std::optional<ValueName> make_head_part(NodeRequest &c, int32_t step, std::vector<char> &&argmax);
	void head_input_used(NodeRequest &c, int32_t step);
	// Finish: step `step` done (result: what the compute side gave of it): its KV cache after it, the wait ended; at the
	// last stage the step's token (a prompt's chunk before its last gives none; a step run without the head, its token
	// known, the one it has). What a stage before the last hands on went as it was made (hidden_out)
	struct Finished {
		ValueStore::TokenIn token;
	};
	Finished finish(NodeRequest &c, int32_t step, StepResult &&result);

private:
	void next_input_missing(const NodeRequest &c, std::optional<int32_t> held_back, std::vector<ValueName> &out) const;
	void partials_missing(const NodeRequest &c, uint32_t j, int32_t i, int T, std::vector<ValueName> &out) const;
	void first_step_missing(const NodeRequest &c, std::optional<int32_t> held_back, std::vector<ValueName> &out) const;
	bool job_from_tokens(NodeRequest &c, int32_t i, bool prompt_room, std::optional<int32_t> held_back, StepRowsSource &rows, StepJob &j,
			     Next &next);
	bool job_from_input(NodeRequest &c, int g, int32_t i, StepRowsSource &rows, StepJob &j, Next &next);
	// Step i's input is here (StepComputation::has_input), and so are the generated tokens before the step's own that its
	// rows are of (history_from): step i can begin once its rows are here. Those tokens are no input of the protocol's (a
	// node's record says the input alone, RequestStatus::has_input): the compute side reads its rows of them, so the node
	// asks them as it asks its input (next_input_missing); a push of one may not come (a node loading its shard is pushed none)
	bool input_here(const NodeRequest &c, int32_t i) const;
	// Of step i, the first step before i - 1 whose generated token its rows are of (ComputeSide::rows_history, the tokens
	// before the step's; the prompt's are the request's); i - 1: none (a chunk of the prompt, or a stage whose tables this
	// node holds, or that reads none)
	int32_t history_from(const NodeRequest &c, int32_t i) const;
	// step i's rows into j.rows, of its tokens (j.pos, j.T, these), if this node needs them (its stage reads tables it does
	// not hold): false while they are not here (asked for). The tokens before the step its rows are of are here
	// (input_here); false if not
	bool rows_of(const NodeRequest &c, int32_t i, const StepJob &j, const std::vector<int32_t> &tokens, StepRowsSource &rows,
		     std::vector<char> &out) const;
	bool gathered(NodeRequest &c, const AllreduceSegment &s);
	SumMade summed(NodeRequest &c, uint32_t allreduce, const ValueName &sum);
	SumMade summed_slices(NodeRequest &c, uint32_t allreduce);
	// MakeSum: all-reduce `allreduce` of the step being computed has its sum
	void make_sum(NodeRequest &c, uint32_t allreduce);

	const NodeContext &node;
	ComputeSide &cmp;
	const AllreduceForms forms;	// the form each all-reduce goes in
	NodeCounts &counts;
	NodeLog &log;
	RequestActions &actions;
	const std::function<void()> measure;
};

}	// namespace protocol
