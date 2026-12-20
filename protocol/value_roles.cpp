// The roles of a request's values, and the form an all-reduce goes in (value_roles.h).
#include "protocol/value_roles.h"

#include "device/network.h"
#include "protocol/io.h"
#include "protocol/link.h"
#include "protocol/settings.h"


namespace protocol {

// A partial sum: its shard's nodes. A slice of the sum: the nodes of its adding stage's shard of its rank. What a stage
// hands on: the stage's. A token: the last stage's.
bool ValueRoles::makes(int32_t q, const ValueName &n) const
{
	const auto [first, last] = making_shards(n);
	return q >= 0 && q >= first && q < last;
}

std::pair<int32_t, int32_t> ValueRoles::making_shards(const ValueName &n) const
{
	switch (n.kind) {
	case v_partial:
		if (n.at >= 0 && n.at < layout.S)
			return { n.at, n.at + 1 };
		break;
	case v_sum:
		if (n.slice >= 1 && n.slice <= layout.P && n.at >= 0 && adding_stage(n) < layout.G) {
			const int32_t q = layout.shard(adding_stage(n), slice_rank(n));
			return { q, q + 1 };
		}
		break;
	case v_hidden:
		if (n.at >= 0 && n.at < layout.G)
			return { n.at * layout.P, (n.at + 1) * layout.P };
		break;
	case v_token:
		return { (layout.G - 1) * layout.P, layout.S };
	default:
		break;
	}
	return { 0, 0 };
}

// A partial sum: the stage whose all-reduce it is of. A sum: the stage that adds it. What a stage hands on: that stage. A
// token: the last stage.
int32_t ValueRoles::made_stage(const ValueName &n) const
{
	switch (n.kind) {
	case v_partial:
		return sum_stage(n);
	case v_sum:
		return adding_stage(n);
	case v_hidden:
		return n.at;
	case v_token:
		return layout.G - 1;
	default:
		return -1;
	}
}

std::optional<ValueName> ValueRoles::made_after(const ValueName &n) const
{
	if (n.kind != v_partial || !n.slice || n.at < 0 || n.at >= layout.S || n.allreduce == handoff_allreduce)	// the next stage adds it
		return std::nullopt;
	return slice(ValueName{ v_sum, n.allreduce, layout.stage(n.at), n.step }, layout.rank(n.at));
}

std::optional<ValueName> ValueRoles::made_by_node_pulling(const ValueName &p) const
{
	if (!head_partial(p) || p.at != here || here < 0 || layout.last_stage(here))
		return std::nullopt;
	return head_input_of(p.step);
}

// A partial sum's shard; a slice of the sum, its adding stage's shard of its rank; what a stage hands on, the shard of this
// node's rank of that stage (the head's input: this node's stage's partner). None of a token or a sum whole.
int32_t ValueRoles::sender(const ValueName &n) const
{
	switch (n.kind) {
	case v_partial:
		return n.at;
	case v_sum:
		return n.slice >= 1 && n.slice <= layout.P && n.at >= 0 && adding_stage(n) < layout.G ? layout.shard(adding_stage(n), slice_rank(n)) : -1;
	case v_hidden:
		if (head_input(n))
			return layout.head_from(layout.stage(here));
		return n.at >= 0 && n.at < layout.G ? layout.shard(n.at, layout.rank(here)) : -1;
	default:
		return -1;
	}
}

int32_t ValueRoles::input_of_step(const ValueName &n) const
{
	if (here < 0)
		return -1;
	const int g = layout.stage(here);
	if (g == 0)
		return n.kind == v_token ? n.step + 1 : -1;
	return handed_in(n.step) == n ? n.step : -1;
}

std::vector<std::vector<ValueName>> ValueRoles::handoff_forms(int32_t i) const
{
	std::vector<std::vector<ValueName>> out;
	if (!hands_in())
		return out;
	const int g = layout.stage(here) - 1;
	const uint8_t mine = (uint8_t)(layout.rank(here) + 1);
	out.push_back({ ValueName{ v_sum, handoff_allreduce, g, i } });
	out.push_back({ ValueName{ v_sum, handoff_allreduce, g, i, mine } });
	for (uint8_t slice : { (uint8_t)0, mine })
		out.push_back(stands_for(ValueName{ v_sum, handoff_allreduce, g, i, slice }));
	return out;
}

// This shard, or this stage (wide); and of a partial sum or a sum, the shard that pushes it here, first (of the head's
// partial sum and the handoff's, wide too: only that shard's nodes make it); of what a stage hands on, the
// shard that pushes it here, or wide the stage that makes it; of a token, the last stage's shard of this node's rank,
// or wide the last stage
ValueRoles::Sources ValueRoles::sources(const ValueName &n, bool wide) const
{
	Sources s;
	if (wide)
		s.stages.push_back(layout.stage(here));
	else
		s.shards.push_back(here);
	const int32_t from = sender(n);
	switch (n.kind) {
	case v_partial:
	case v_sum:
		if ((!wide || head_partial(n) || handoff_partial(n)) && from >= 0)
			s.shards.push_back(from);
		break;
	case v_hidden:
		if (wide)
			s.stages.push_back(n.at);
		else if (from >= 0)
			s.shards.push_back(from);
		break;
	case v_token:
		if (wide)
			s.stages.push_back(layout.G - 1);
		else
			s.shards.push_back(layout.shard(layout.G - 1, layout.rank(here)));
		s.coordinators = true;
		break;
	case v_request:
		s.coordinators = true;
		break;
	default:
		break;
	}
	return s;
}

// The stage's, by rank (the head's: the last stage's, each with the best of the shards whose partner it is)
std::vector<int32_t> ValueRoles::adders(int g, uint32_t j) const
{
	std::vector<int32_t> out;
	for (int k = 0; k < layout.P; k++)
		out.push_back(layout.shard(j == head_allreduce ? layout.G - 1 : g, k));
	return out;
}

ValueName ValueRoles::group(const ValueName &n) const
{
	if (n.kind != v_partial || n.at < 0 || n.at >= layout.S)
		return n;
	return sum_whole(n);
}

std::optional<ValueName> ValueRoles::sum_for(const ValueName &n) const
{
	if (n.kind != v_partial || n.at < 0 || n.at >= layout.S)
		return std::nullopt;
	return ValueName{ v_sum, n.allreduce, sum_stage(n), n.step, n.slice };
}

std::vector<ValueName> ValueRoles::stands_for(const ValueName &s) const
{
	std::vector<ValueName> out;
	if (s.kind != v_sum)
		return out;
	for (int32_t q : adders(s.at, s.allreduce))
		out.push_back(ValueName{ v_partial, s.allreduce, q, s.step, s.slice });
	return out;
}

std::vector<ValueName> ValueRoles::gathers(int32_t step) const
{
	std::vector<ValueName> out;
	if (here >= 0)
		for (int q : layout.head_served(here))
			out.push_back(ValueName{ v_partial, head_allreduce, q, step });
	return out;
}

// By step; in a step by all-reduce in the order the step passes them (allreduce_position), its partial sum (or its
// slices) before the slice of the sum its shard makes: so the slice of the handoff's sum the stage after adds first.
// What its stage hands on after the step's own all-reduces, then its partial sum of the handoff (made after it), and on
// a stage before the last its partial sum of the head after that (made of the last stage's input, after the step); the
// last stage's input to the head before its partial sum of the head, after its other all-reduces. Out of it: a token
// (it goes by its own way), a sum whole (pushed only to a hot standby, which takes nothing else of its stage's), a
// checkpoint.
int64_t ValueRoles::order(const ValueName &n) const
{
	const int64_t s = (int64_t)n.step << 10;
	switch (n.kind) {
	case v_partial:
		if (head_partial(n) && n.at >= 0 && n.at < layout.S && !layout.last_stage(n.at))
			return s | 1023;
		if (handoff_partial(n))
			return s | 1022;
		return allreduce_order(n.step, allreduce_position(n.allreduce));
	case v_sum:
		return n.slice ? allreduce_order(n.step, allreduce_position(n.allreduce)) | 1 : -1;
	case v_hidden:
		return n.at == layout.G - 1 ? allreduce_order(n.step, allreduce_position(head_allreduce)) - 1 : s | 1021;
	default:
		return -1;
	}
}

// A step's values, but the head's input on a node of another stage than the last and the head's partial sums. Not a
// token: a node of the last stage whose KV cache is beyond a step has its token (the step gave it; a KV cache taken whole
// comes with the tokens). Not the head's: of a shard of another stage, of no KV cache, any node of the shard makes it
// again of the input, which the last stage keeps (a node not there for it is one for the shard's step after too); of
// a shard of the last stage, a node of it beyond the step has the step's token, which stands for the head's sum
// (gather), and the node waiting for them pulls it too (wanted). A checkpoint's lost value is its locations'
// (checkpoint_lost: protocol/node/values/lost.h).
bool ValueRoles::may_be_lost(const ValueName &n) const
{
	return of_stage_step(n) && !head_input(n) && !head_partial(n);
}

// What the stage before hands on (and before the last stage, the last stage's input to the head); the other shards'
// partial sums of the all-reduces its stage adds (its own partial sum it computes itself: its KV cache comes of it), or
// their slices of this node's rank, and at the last stage the head's of the shards whose partner it is; their sum, or
// its slices. Every node takes the tokens.
bool ValueRoles::taken_here(const ValueName &n) const
{
	const int g = layout.stage(here);
	switch (n.kind) {
	case v_hidden:
		return head_input(n) || handed_in(n.step) == n;
	case v_partial:
		return n.at >= 0 && n.at < layout.S && adding_stage(n) == g && n.at != here && whole_or_rank_here(n) &&
		       !(head_partial(n) && !layout.last_stage(n.at) && !layout.head_serves(here, n.at));
	case v_sum:
		return adding_stage(n) == g && n.slice <= layout.P;
	case v_token:
		return true;
	default:
		return false;
	}
}

// By the bytes the compute side tells of stage g's all-reduce j, a token's, T times
std::optional<AllreduceBytes> AllreduceForms::bytes_of(int g, uint32_t j) const
{
	if (j == handoff_allreduce) {
		const AllreduceBytes a = cmp.handoff_bytes(g);
		return a.own + a.added > 0 ? std::optional<AllreduceBytes>(a) : std::nullopt;
	}
	const std::vector<AllreduceBytes> &b = cmp.allreduce_bytes(g);
	return j < b.size() ? std::optional<AllreduceBytes>(b[j]) : std::nullopt;
}

bool AllreduceForms::sliced(int g, uint32_t j, int T) const
{
	const std::optional<AllreduceBytes> a = bytes_of(g, j);
	return a && device::allreduce_in_slices(link, set.delivery(), layout.P, (a->own + a->added) * (size_t)T, a->own * (size_t)T,
						j == handoff_allreduce);
}

}	// namespace protocol
