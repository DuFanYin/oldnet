// A request's output head on a node of a stage before the last: the step whose head's rows it computes for the last
// stage (HeadRows), and its partial sums of the head a node asked for before they were made (HeadDemands). Of no KV
// cache, beside the step being computed (step_computation.h). A request's things, as all of them are
// (request_delivery.h): each reads only what its methods are given, and sends, logs and counts nothing.
#pragma once
#include <cstdint>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/msg.h"
#include "protocol/value_roles.h"

namespace protocol {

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
