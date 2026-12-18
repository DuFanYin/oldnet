// The roles of a request's values (value_roles.h).
#include "protocol/value_roles.h"

using namespace base;

namespace protocol {

// A partial sum: its shard's nodes. A slice of the sum: the nodes of the shard of its rank. What a stage hands on: the
// stage's. A token: the last stage's.
bool ValueRoles::makes(int32_t q, const ValueName &n) const
{
	if (q < 0)
		return false;
	switch (n.kind) {
	case V_PARTIAL:
		return q == n.at;
	case V_SUM:
		return n.slice >= 1 && n.slice <= lay.P && n.at >= 0 && n.at < lay.G && q == lay.shard(n.at, n.slice - 1);
	case V_HIDDEN:
		return lay.stage(q) == n.at;
	case V_TOKEN:
		return lay.last_stage(q);
	default:
		return false;
	}
}

// A partial sum: the stage whose all-reduce it is of. A sum, what a stage hands on: that stage. A token: the last stage.
int32_t ValueRoles::made_stage(const ValueName &n) const
{
	switch (n.kind) {
	case V_PARTIAL:
		return sum_stage(n);
	case V_SUM:
	case V_HIDDEN:
		return n.at;
	case V_TOKEN:
		return lay.G - 1;
	default:
		return -1;
	}
}

std::optional<ValueName> ValueRoles::made_after(const ValueName &n) const
{
	if (n.kind != V_PARTIAL || !n.slice || n.at < 0 || n.at >= lay.S)
		return std::nullopt;
	return ValueName{ V_SUM, n.allreduce, lay.stage(n.at), n.step, (uint8_t)(lay.rank(n.at) + 1) };
}

std::optional<ValueName> ValueRoles::made_by_puller(const ValueName &p) const
{
	if (!head_partial(p) || p.at != here || here < 0 || lay.last_stage(here))
		return std::nullopt;
	return ValueName{ V_HIDDEN, 0, lay.G - 1, p.step };
}

// A partial sum's shard; a slice of the sum's rank's; what a stage hands on, the shard of this node's rank of that stage
// (the head's input: this node's stage's partner). None of a token or a sum whole.
int32_t ValueRoles::sender(const ValueName &n) const
{
	switch (n.kind) {
	case V_PARTIAL:
		return n.at;
	case V_SUM:
		return n.slice >= 1 && n.slice <= lay.P && n.at >= 0 && n.at < lay.G ? lay.shard(n.at, n.slice - 1) : -1;
	case V_HIDDEN:
		if (head_input(n))
			return lay.head_from(lay.stage(here));
		return n.at >= 0 && n.at < lay.G ? lay.shard(n.at, lay.rank(here)) : -1;
	default:
		return -1;
	}
}

int32_t ValueRoles::input_of_step(const ValueName &n) const
{
	if (here < 0)
		return -1;
	const int g = lay.stage(here);
	if (g == 0)
		return n.kind == V_TOKEN ? n.step + 1 : -1;
	return n.kind == V_HIDDEN && n.at == g - 1 ? n.step : -1;
}

// This shard, or this stage (wide); and of a partial sum or a sum, the shard that pushes it here, first (of the head's
// partial sum of a shard of another stage, wide too: only that shard's nodes make it); of what a stage hands on, the
// shard that pushes it here, or wide the stage that makes it; of a token, the last stage's shard of this node's rank,
// or wide the last stage
ValueRoles::Sources ValueRoles::sources(const ValueName &n, bool wide) const
{
	Sources s;
	if (wide)
		s.stages.push_back(lay.stage(here));
	else
		s.shards.push_back(here);
	const int32_t from = sender(n);
	switch (n.kind) {
	case V_PARTIAL:
	case V_SUM:
		if ((!wide || head_partial(n)) && from >= 0)
			s.shards.push_back(from);
		break;
	case V_HIDDEN:
		if (wide)
			s.stages.push_back(n.at);
		else if (from >= 0)
			s.shards.push_back(from);
		break;
	case V_TOKEN:
		if (wide)
			s.stages.push_back(lay.G - 1);
		else
			s.shards.push_back(lay.shard(lay.G - 1, lay.rank(here)));
		s.clients = true;
		break;
	case V_REQ:
		s.clients = true;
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
	for (int k = 0; k < lay.P; k++)
		out.push_back(lay.shard(j == HEAD_ALLREDUCE ? lay.G - 1 : g, k));
	return out;
}

ValueName ValueRoles::group(const ValueName &n) const
{
	if (n.kind != V_PARTIAL || n.at < 0 || n.at >= lay.S)
		return n;
	return ValueName{ V_SUM, n.allreduce, sum_stage(n), n.step };
}

ValueName ValueRoles::other_form(const ValueName &n) const
{
	if (n.kind != V_PARTIAL || here < 0)
		return n;
	ValueName o = n;
	o.slice = n.slice ? 0 : (uint8_t)(lay.rank(here) + 1);
	return o;
}

std::optional<ValueName> ValueRoles::sum_for(const ValueName &n) const
{
	if (n.kind != V_PARTIAL || n.at < 0 || n.at >= lay.S)
		return std::nullopt;
	return ValueName{ V_SUM, n.allreduce, sum_stage(n), n.step, n.slice };
}

std::vector<ValueName> ValueRoles::stands_for(const ValueName &s) const
{
	std::vector<ValueName> out;
	if (s.kind != V_SUM)
		return out;
	for (int32_t q : adders(s.at, s.allreduce))
		out.push_back(ValueName{ V_PARTIAL, s.allreduce, q, s.step, s.slice });
	return out;
}

std::vector<ValueName> ValueRoles::gathers(int32_t step) const
{
	std::vector<ValueName> out;
	if (here >= 0)
		for (int q : lay.head_served(here))
			out.push_back(ValueName{ V_PARTIAL, HEAD_ALLREDUCE, q, step });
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
	case V_PARTIAL:
		if (head_partial(n) && n.at >= 0 && n.at < lay.S && !lay.last_stage(n.at))
			return s | 1023;
		return s | ((int64_t)n.allreduce << 1);
	case V_SUM:
		return n.slice ? s | ((int64_t)n.allreduce << 1) | 1 : -1;
	case V_HIDDEN:
		return s | (n.at == lay.G - 1 ? (HEAD_ALLREDUCE << 1) - 1 : 1022);
	default:
		return -1;
	}
}

// A step's values, but the head's input on a node of another stage than the last and the head's partial sums. Not a
// token: a node of the last stage whose state is beyond a step has its token (the step gave it; a state taken whole
// comes with the tokens). Not the head's: of a shard of another stage, of no state, any node of the shard makes it
// again of the input, which the last stage keeps (a node not there for it is one for the shard's step after too); of
// a shard of the last stage, a node of it beyond the step has the step's token, which stands for the head's sum
// (gather), and the node waiting for them pulls it too (wanted). A checkpoint's dead end is its holders'
// (checkpoint_dead_end: protocol/node/values/dead_end.h).
bool ValueRoles::may_dead_end(const ValueName &n) const
{
	return of_stage_step(n) && !head_input(n) && !head_partial(n);
}

// What the stage before hands on (and before the last stage, the last stage's input to the head); the other shards'
// partial sums of its stage's all-reduces (its own partial sum it computes itself: its state comes of it), or their
// slices of this node's rank, and at the last stage the head's of the shards whose partner it is; their sum, or its
// slices. Every node takes the tokens.
bool ValueRoles::taken_here(const ValueName &n) const
{
	const int g = lay.stage(here);
	switch (n.kind) {
	case V_HIDDEN:
		return head_input(n) || (g != 0 && n.at == g - 1);
	case V_PARTIAL:
		return n.at >= 0 && n.at < lay.S && sum_stage(n) == g && n.at != here && (!n.slice || n.slice == lay.rank(here) + 1) &&
		       !(head_partial(n) && !lay.last_stage(n.at) && !lay.head_serves(here, n.at));
	case V_SUM:
		return n.at == g && n.slice <= lay.P;
	case V_TOKEN:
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
	const int g = lay.stage(here), k = lay.rank(here);
	if (head_partial(n) && !lay.last_stage(here))
		return Route{ true, { lay.head_from(g) } };
	if (n.kind == V_HIDDEN && g == lay.G - 1) {
		Route r;
		for (int s = k; s < lay.G - 1; s += lay.P)
			r.to.push_back(s);
		return r;
	}
	if (n.kind != V_HIDDEN)
		return Route{ false, { g } };
	return Route{ true, { lay.shard(g + 1, k) } };
}

}	// namespace protocol
