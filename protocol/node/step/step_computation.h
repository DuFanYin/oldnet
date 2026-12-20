// A request's steps as this node computes them: the step being computed and its all-reduces (StepComputation), and, on
// a stage before the last, the head's rows it computes for the last stage (HeadRows). Computing (computing.h) begins,
// gathers and ends steps by them, on the KV cache the shard's compute side holds (KvCacheState, kv_cache_state.h).
// A request's things, as all of them are (request_delivery.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "protocol/layout.h"
#include "protocol/io.h"
#include "protocol/msg.h"
#include "protocol/reduce.h"
#include "protocol/node/values/value_store.h"
#include "protocol/node/kv_cache/kv_cache_state.h"
#include "protocol/request_steps.h"
#include "protocol/settings.h"
#include "protocol/value_roles.h"

namespace protocol {

// A segment of an all-reduce's plan (AllreducePlan): what it is made of and what it makes. Whole: the stage's partial sums,
// in the order they are added -> the sum (How::add). In slices: this node's rank's slice of each shard's partial sum -> that
// slice of the sum (How::add_slice); the slices of the sum -> the sum whole (How::slices). The head's, on a node of the last stage
// that is the partner of shards of other stages: first its rows' best and those shards' -> its partial sum (How::bests). The
// compute side adds the partial sums and their slices and gives back what it added (Node::sum_out); the bests and the
// slices of the sum the protocol puts together.
struct AllreduceSegment {
	enum class How : uint8_t { bests, add, add_slice, slices };
	explicit AllreduceSegment(How h) : how(h) {}
	How how;
	std::vector<ValueName> in;		// in the order they are added or put together
	std::vector<size_t> bytes;	// each one's, of this all-reduce
	int mine = -1;			// the one of `in` this node makes (-1: none): not waited for
	std::optional<ValueName> out;	// what it makes, kept (How::slices: the sum whole, given the compute side too)
	size_t at = 0;			// where its `in`, then its `out`, are among the values watched (AllreducePlan::watched)
	bool adds() const { return how == How::add || how == How::add_slice; }	// the compute side does
	// input k is values, and its bytes (then); all its inputs are; its output is (ValueStore::watched_held)
	bool held_in(const ValueStore &values, size_t k) const { return values.watched_held(at + k); }
	size_t bytes_in(const ValueStore &values, size_t k) const { return values.watched_bytes(at + k); }
	bool all_in(const ValueStore &values) const
	{
		for (size_t k = 0; k < in.size(); k++)
			if (!values.watched_held(at + k))
				return false;
		return true;
	}
	bool made(const ValueStore &values) const { return out && values.watched_held(at + in.size()); }
};

// An all-reduce of the step being computed, as a node gathers it (StepComputation::plan): segments, each of what the
// ones before it made
struct AllreducePlan {
	std::vector<AllreduceSegment> segments;
	bool token = false;	// the head's: the step's token stands for the sum
	// the first segment whose output is not values, nor that of any segment after it (segments.size(): the sum is)
	size_t first_not_made(const ValueStore &values) const;
	// the values it gathers and makes, as the kept values watch them (ValueStore::watch): of each segment its `in`,
	// then its `out` (AllreduceSegment::at)
	std::vector<ValueName> watched() const;
};

// The step being computed (StepComputation): which step, of what position and tokens, and how far its all-reduces are
// (the one whose partial sums are waited for, the one the compute side adds, how many have their sum; this node's
// partial sum of it: its bytes, its own first ones, whether in slices; the head's rows' best on a partner); how the
// node gathers the all-reduce being computed (AllreducePlan); what the step, or the next, waits for; the values it
// makes.
class StepComputation {
public:
	bool on() const { return on_; }
	int32_t step() const { return step_; }
	int32_t pos() const { return pos_; }	// the position it starts at
	int32_t T() const { return T_; }	// its tokens
	// step i is being computed
	bool computing(int32_t i) const { return on_ && step_ == i; }
	// its all-reduces: the one whose partial sums are waited for (-1: none), the one whose partial sums (or their
	// slice) the compute side is adding (-1: none), how far it is in them: those before this position have their sum
	// (ValueRoles::allreduce_position: the handoff of the stage before first, then the stage's own by number)
	int allreduce() const { return allreduce_; }
	int adding() const { return adding_; }
	int allreduces_done() const { return allreduces_done_; }
	// all-reduce j has its sum here, of the step being computed
	bool has_sum(uint32_t j) const { return ValueRoles::allreduce_position(j) < allreduces_done_; }
	// the all-reduce whose partial sums a node takes now: the one waited for, or with none the next: the handoff, on a
	// stage that takes one, then by number. The head's (head_allreduce) is the last of a step whatever their number: it
	// is the next only while waited for
	int next_allreduce() const
	{
		if (allreduce_ >= 0)
			return allreduce_;
		return allreduces_done_ == 0 && hands_in_ ? handoff_allreduce : std::max(allreduces_done_ - 1, 0);
	}
	// of the all-reduce waited for: this node's partial sum of it, its bytes; of them, its own first ones, not added
	// (Node::partial_out); whether in slices (AllreduceForms::sliced)
	size_t bytes() const { return bytes_; }
	size_t own() const { return own_; }
	bool sliced() const { return sliced_; }
	// the head's, on a partner (Layout::head_from): the best of its rows, before its partial sum is made of it and the
	// best of the shards it is the partner of
	const std::vector<char> &head_rows() const { return head_rows_; }

	// The all-reduce being computed (allreduce() >= 0), as this node gathers it, of its shape: the partial sums whole or
	// in slices, and on a partner the head's partial sum put together first. Made where its shape is set
	// (allreduce_out, head_partial_out), and what it gathers and makes watched by the values kept (ValueStore::watch)
	// from then until the all-reduce has its sum or the step ends: the shape changes only there, and a node's shard and
	// layout, which it is of too, only with its KV cache forgotten (the step ends).
	const AllreducePlan &plan() const { return plan_; }
	// step i's input is here, as Node::schedule takes it: on stage 0 a chunk of the prompt (the request known) or the
	// token of step i - 1 kept; on the others what the stage before hands on of step i, kept until the step takes it, and
	// on a stage that takes a handoff (ValueRoles::hands_in) the handoff in one of its forms (ValueRoles::handoff_forms)
	// (being computed, the step has it)
	bool has_input(int32_t i, const RequestShape &shape, const ValueStore &values, const Layout &layout, int32_t shard) const;
	// ... the handoff of step i is here, in one of its forms, or none is taken
	static bool handoff_here(int32_t i, const ValueStore &values, const ValueRoles &r);
	// What the step being computed waits for at its all-reduce, into out (wanted; the next step's input,
	// when none is being computed, is the request's: next_input_missing)
	void missing(const ValueStore &values, std::vector<ValueName> &out) const;
	// This node (on shard `shard`) makes such values and its KV cache is beyond the point where it made this one: a step
	// done; within the step being computed, an all-reduce that has its sum.
	bool beyond(const ValueName &n, const KvCacheState &kv_cache, const ValueRoles &r, int32_t shard) const;
	// A value of this node's making in the step being computed, made now
	Value value_made(std::vector<char> &&d, uint64_t now) const;
	// What the step being computed hands on (a stage's to the next, the last stage's input to the head): the prompt's
	// steps and the last step, the step's tokens, then the bytes
	Value value_handed_on(const std::vector<char> &hidden, const RequestShape &shape, uint64_t now) const;
	// The bytes of shard q's partial sum of the head: of a shard of the last stage, its rows' best and those of the
	// shards whose partner it is; of any other, its rows' best
	static size_t head_partial_bytes(int32_t q, const Layout &layout) { return local_argmax_bytes * (1 + layout.head_served(q).size()); }

	// step j.step begins (kept: the values values, which watch nothing then); hands_in: its stage takes the stage
	// before's handoff, its first all-reduce
	void begin(const StepJob &j, bool hands_in, ValueStore &values);
	// the compute side gives this node's partial sum of all-reduce `allreduce`, of `bytes` bytes, the first `own` its own,
	// in slices or not: its plan made, for this node on shard `shard` of layout lay (roles r), and watched by `kept`
	void allreduce_out(int allreduce, size_t bytes, size_t own, bool sliced, const Layout &layout, int32_t shard, const ValueRoles &r,
			   ValueStore &values);
	// ... on a partner, of the head's: the best of its rows; its partial sum is of `bytes` bytes, all its own
	void head_partial_out(int allreduce, std::vector<char> &&rows, size_t bytes, const Layout &layout, int32_t shard, const ValueRoles &r,
			      ValueStore &values);
	// the compute side adds all-reduce `allreduce`'s partial sums (or their slice) now
	void adding_begins(int allreduce) { adding_ = allreduce; }
	// ... and gave back what it added
	void added(int allreduce)
	{
		if (adding_ == allreduce)
			adding_ = -1;
	}
	// all-reduce `allreduce` has its sum
	void allreduce_done(int allreduce, ValueStore &values);
	// The compute side computes the step from now (it began it, or was given an all-reduce's sum or what to add) or
	// waits from now (it gave a partial sum, or a slice of the sum, or did the step); computed: how long it has
	// computed it, its waits for the all-reduces taken off (how late a node is: pushing_nodes.h, lateness)
	void computes_from(uint64_t now)
	{
		if (!computing_) {
			computing_ = true;
			since_ = now;
		}
	}
	void waits_from(uint64_t now)
	{
		if (computing_) {
			computing_ = false;
			computed_ += now - since_;
		}
	}
	uint64_t computed() const { return computed_; }
	// the step is no more computed: done, or its KV cache forgotten
	void ends(ValueStore &values)
	{
		on_ = false;
		allreduces_done_ = 0;
		no_allreduce(values);
	}

private:
	AllreducePlan make_plan(const Layout &layout, int32_t shard, const ValueRoles &r) const;
	void planned(const Layout &layout, int32_t shard, const ValueRoles &r, ValueStore &values);	// made, watched
	void no_allreduce(ValueStore &values);	// none being computed: no plan, nothing watched
	AllreducePlan plan_;
	bool on_ = false;
	int32_t step_ = -1, pos_ = 0, T_ = 0;
	bool final = false, again_ = false;
	std::vector<int32_t> tokens;
	int allreduce_ = -1;
	int adding_ = -1;
	size_t bytes_ = 0;
	size_t own_ = 0;
	bool sliced_ = false;
	int allreduces_done_ = 0;
	bool computing_ = false;
	uint64_t since_ = 0, computed_ = 0;
	bool hands_in_ = false;
	std::vector<char> head_rows_;
};

// The head's rows on a node of a stage before the last (HeadRows, head_allreduce): the step whose head's input its
// shard's rows of the head are being computed on (ComputeSide::head), one at a time; its best token is this node's
// partial sum of the head. Of no KV cache: whatever this node holds of the request, a step of it computed or not.
class HeadRows {
public:
	int32_t step() const { return step_; }	// no_step: none
	// What it takes and waits for reads who asked for its rows (HeadDemands), the values kept and the last stage's
	// step too: takes_head_input, head_input_missing

	// its rows of the head of step i are computed now
	void begin(int32_t i) { step_ = i; }
	// ... no more: made, or forgotten with the KV cache
	void ends() { step_ = no_step; }

private:
	int32_t step_ = no_step;
};

// This node's partial sums of the head that a node asked for before they were made (evidence: the node of its stage's
// partner that pulls it, PullServing::promise), on a node of a stage before the last: its rows of the head of their
// steps are to be computed, so their input is waited for (head_input_missing). Each goes as it is made, as the last
// stage is past its step, and with the request.
class HeadDemands {
public:
	// in the names' order
	const std::set<ValueName> &all() const { return names; }
	// What the head's partial sums asked for are made of: each one asked, and the head's input of its step that a node
	// of its stage's partner made and pulls it by (ValueRoles::made_by_node_pulling), in the names' order; whether n is
	// such an input
	std::vector<std::pair<ValueName, ValueName>> inputs(const ValueRoles &r) const
	{
		std::vector<std::pair<ValueName, ValueName>> out;
		for (const ValueName &p : names)
			if (const std::optional<ValueName> in = r.made_by_node_pulling(p))
				out.emplace_back(p, *in);
		return out;
	}
	bool input_asked(const ValueName &n, const ValueRoles &r) const
	{
		for (const auto &[p, in] : inputs(r))
			if (in == n)
				return true;
		return false;
	}
	// value n was asked for (only a partial sum of the head is kept)
	void asked(const ValueName &n)
	{
		if (ValueRoles::head_partial(n))
			names.insert(n);
	}
	// n is made
	void made(const ValueName &n) { names.erase(n); }
	// the last stage is past the steps up to top
	void drop_through(int32_t last_stage_progress)
	{
		std::erase_if(names, [&](const ValueName &n) { return n.step <= last_stage_progress; });
	}
	// the request is over
	void clear() { names.clear(); }

private:
	std::set<ValueName> names;
};

}	// namespace protocol
