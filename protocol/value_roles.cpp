// The roles of a request's values (value_roles.h).
#include "protocol/value_roles.h"


namespace protocol {

// A partial sum: its shard's nodes. A slice of the sum: the nodes of the shard of its rank. What a stage hands on: the
// stage's. A token: the last stage's.
bool ValueRoles::makes(int32_t q, const ValueName &n) const
{
	if (q < 0)
		return false;
	switch (n.kind) {
	case v_partial:
		return q == n.at;
	case v_sum:
		return n.slice >= 1 && n.slice <= layout.P && n.at >= 0 && n.at < layout.G && q == layout.shard(n.at, n.slice - 1);
	case v_hidden:
		return layout.stage(q) == n.at;
	case v_token:
		return layout.last_stage(q);
	default:
		return false;
	}
}

// A partial sum: the stage whose all-reduce it is of. A sum, what a stage hands on: that stage. A token: the last stage.
int32_t ValueRoles::made_stage(const ValueName &n) const
{
	switch (n.kind) {
	case v_partial:
		return sum_stage(n);
	case v_sum:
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
	if (n.kind != v_partial || !n.slice || n.at < 0 || n.at >= layout.S)
		return std::nullopt;
	return ValueName{ v_sum, n.allreduce, layout.stage(n.at), n.step, (uint8_t)(layout.rank(n.at) + 1) };
}

std::optional<ValueName> ValueRoles::made_by_node_pulling(const ValueName &p) const
{
	if (!head_partial(p) || p.at != here || here < 0 || layout.last_stage(here))
		return std::nullopt;
	return ValueName{ v_hidden, 0, layout.G - 1, p.step };
}

// A partial sum's shard; a slice of the sum's rank's; what a stage hands on, the shard of this node's rank of that stage
// (the head's input: this node's stage's partner). None of a token or a sum whole.
int32_t ValueRoles::sender(const ValueName &n) const
{
	switch (n.kind) {
	case v_partial:
		return n.at;
	case v_sum:
		return n.slice >= 1 && n.slice <= layout.P && n.at >= 0 && n.at < layout.G ? layout.shard(n.at, n.slice - 1) : -1;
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
	return n.kind == v_hidden && n.at == g - 1 ? n.step : -1;
}

// This shard, or this stage (wide); and of a partial sum or a sum, the shard that pushes it here, first (of the head's
// partial sum of a shard of another stage, wide too: only that shard's nodes make it); of what a stage hands on, the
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
		if ((!wide || head_partial(n)) && from >= 0)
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
	return ValueName{ v_sum, n.allreduce, sum_stage(n), n.step };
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

// By step; in a step by all-reduce, its partial sum (or its slices) before the slice of the sum its shard makes; what
// its stage hands on after the step's all-reduces, and on a stage before the last its partial sum of the head after
// that (made of the last stage's input, after the step); the last stage's input to the head before its partial sum of
// the head, after its other all-reduces. Not pushed when made: a token (it goes by its own way), a sum whole (only
// when pulled), a checkpoint.
int64_t ValueRoles::order(const ValueName &n) const
{
	const int64_t s = (int64_t)n.step << 10;
	switch (n.kind) {
	case v_partial:
		if (head_partial(n) && n.at >= 0 && n.at < layout.S && !layout.last_stage(n.at))
			return s | 1023;
		return s | ((int64_t)n.allreduce << 1);
	case v_sum:
		return n.slice ? s | ((int64_t)n.allreduce << 1) | 1 : -1;
	case v_hidden:
		return s | (n.at == layout.G - 1 ? (head_allreduce << 1) - 1 : 1022);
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
// partial sums of its stage's all-reduces (its own partial sum it computes itself: its KV cache comes of it), or their
// slices of this node's rank, and at the last stage the head's of the shards whose partner it is; their sum, or its
// slices. Every node takes the tokens.
bool ValueRoles::taken_here(const ValueName &n) const
{
	const int g = layout.stage(here);
	switch (n.kind) {
	case v_hidden:
		return head_input(n) || (g != 0 && n.at == g - 1);
	case v_partial:
		return n.at >= 0 && n.at < layout.S && sum_stage(n) == g && n.at != here && (!n.slice || n.slice == layout.rank(here) + 1) &&
		       !(head_partial(n) && !layout.last_stage(n.at) && !layout.head_serves(here, n.at));
	case v_sum:
		return n.at == g && n.slice <= layout.P;
	case v_token:
		return true;
	default:
		return false;
	}
}

// A partial sum or a slice of the sum, to the stage; the head's partial sum of a stage before the last, to its stage's
// partner (Layout::head_from); what the stage hands on, to the nodes of this rank in the next stage, in turn; the last
// stage's input to the head, to each stage this shard is the partner of, as a partial sum to its stage.
ValueRoles::Route ValueRoles::route(const ValueName &n) const
{
	const int g = layout.stage(here), k = layout.rank(here);
	if (head_partial(n) && !layout.last_stage(here))
		return Route{ true, { layout.head_from(g) } };
	if (n.kind == v_hidden && g == layout.G - 1) {
		Route r;
		for (int s = k; s < layout.G - 1; s += layout.P)
			r.to.push_back(s);
		return r;
	}
	if (n.kind != v_hidden)
		return Route{ false, { g } };
	return Route{ true, { layout.shard(g + 1, k) } };
}

}	// namespace protocol
