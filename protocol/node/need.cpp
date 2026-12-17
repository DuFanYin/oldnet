// What of a request is needed now (need.h), by the integrated model's definitions.
//
// The model's sum of a step, Sum(g, k), is two values here: what stage g hands on (V_HIDDEN: the next stage's input;
// of the last stage, the head's input, whose token, V_TOKEN, the client collects), and the sums of the step's
// all-reduces (V_SUM), which the stage itself uses. A node keeps both of its own stage while NeededSum holds, whoever
// uses them, so that what it hands on stands for the model's sum (the hold rule pulls it, and finds it held by none);
// the sums besides while the step itself uses them. Of another stage, each is needed by who uses it: what a stage
// hands on by the next stage, the head's input by the head. A partial sum (V_PARTIAL) is the model's Part; a slice
// goes with its whole value. The head's input and partial sums are the parts of the step's token, needed while it is
// to be made.
#include "protocol/node/need.h"

#include <algorithm>

namespace protocol {

// From hi on, every step is past what the evidence speaks of: every shard heard of has a front and a start before it,
// nobody holds its sum or partial sum, so it is needed (some shard of the next stage, or of this one, or the client
// uses it) and this node's shard must make it. Below hi, the steps are worked out from the highest down: whether the
// stage's sum of step k is needed reads whether this node's shard must make a step after k.
Need::Need(const Evidence &e) : ev(e)
{
	if (ev.shard < 0 || ev.ended)
		return;
	g = ev.stage(ev.shard);
	int32_t top = ev.collected;
	auto see = [&](int32_t k) {
		if (k != NO_STATE)
			top = std::max(top, k);
	};
	for (size_t q = 0; q < ev.front.size(); q++) {
		see(ev.front[q]);
		see(ev.start_state[q]);
	}
	see(ev.mine);
	for (const std::set<int32_t> *s : { &ev.memory, &ev.storage, &ev.sums, &ev.parts })
		if (!s->empty())
			see(*s->rbegin());
	hi = std::max(top + 1, 0);
	// the shards heard of: of the next stage, of this one but this node's
	int32_t next = INT32_MAX, same = INT32_MAX;
	if (g < ev.G - 1)
		for (int q = (g + 1) * ev.P; q < (g + 2) * ev.P; q++)
			next = std::min(next, used_after(q));
	for (int q = g * ev.P; q < (g + 1) * ev.P; q++)
		if (q != ev.shard)
			same = std::min(same, used_after(q));
	sum_.assign((size_t)hi, 0);
	next_.assign((size_t)hi + 1, NO_STATE);
	next_[(size_t)hi] = hi < ev.steps ? hi : NO_STATE;
	for (int32_t k = hi - 1; k >= 0; k--) {
		const int32_t after = next_[(size_t)k + 1];	// the earliest step after k this shard must make
		const bool own = ev.front[(size_t)ev.shard] < k || (after != NO_STATE && ev.start_state_of(after) < k);	// Uses(q, k, k + 1)
		const bool needed = (g == ev.G - 1 && k >= ev.collected) || (g < ev.G - 1 && k > next) ||
				    (ev.P > 1 && (k > same || own));
		sum_[(size_t)k] = needed;
		next_[(size_t)k] = k < ev.steps && needed && !ev.sums.count(k) && !ev.parts.count(k) ? k : after;
	}
}

int32_t Need::used_after(int q) const
{
	const int32_t s = ev.start_state[(size_t)q];
	return s == NO_STATE ? ev.front[(size_t)q] : std::min(ev.front[(size_t)q], s);
}

bool Need::uses(int q, int32_t k, int32_t j0) const
{
	if (q != ev.shard)
		return k > used_after(q);
	if (ev.front[(size_t)q] < k)
		return true;
	const int32_t j = first_make(j0);
	return j != NO_STATE && ev.start_state_of(j) < k;
}

bool Need::stage_uses(int h, int32_t k, int32_t j0) const
{
	for (int q = h * ev.P; q < (h + 1) * ev.P; q++)
		if (uses(q, k, j0))
			return true;
	return false;
}

bool Need::needed_sum(int32_t k) const
{
	if (g < 0 || k < 0)
		return false;
	return k < hi ? sum_[(size_t)k] != 0 : true;
}

bool Need::step_needed(int h, int32_t k) const
{
	if (h == g)
		return needed_sum(k);
	return (h == ev.G - 1 && k >= ev.collected) || (h < ev.G - 1 && stage_uses(h + 1, k, k)) ||
	       (ev.P > 1 && stage_uses(h, k, k + 1));
}

int32_t Need::first_make(int32_t j) const
{
	if (g < 0)
		return NO_STATE;
	j = std::max(j, 0);
	if (j <= hi)
		return next_[(size_t)j];
	return j < ev.steps ? j : NO_STATE;
}

bool Need::token_wanted(int32_t k) const
{
	if (k < ev.collected)
		return false;
	for (int q = (ev.G - 1) * ev.P; q < ev.G * ev.P; q++)
		if (ev.front[(size_t)q] >= k)
			return false;
	return true;
}

bool Need::needed(const ValueName &n, bool sum_here) const
{
	if (g < 0)
		return false;
	switch (n.kind) {
	case V_REQ:
		return true;
	case V_TOKEN:
		return n.step >= ev.collected;
	case V_HIDDEN:		// of another stage: its input; of the last stage, the head's input
		if (n.at == g)
			return needed_sum(n.step);
		return n.at == ev.G - 1 ? token_wanted(n.step) : stage_uses(n.at + 1, n.step, n.step);
	case V_SUM:
		return (n.at == g && n.allreduce != HEAD_ALLREDUCE && needed_sum(n.step)) || sums_needed(n.at, n.step);
	case V_PARTIAL: {	// its sum is wanted (NeededPart), whoever wants it: what the stage hands on is made of it too
		if (n.allreduce == HEAD_ALLREDUCE)
			return token_wanted(n.step);
		const int h = ev.stage(n.at);
		return (step_needed(h, n.step) || sums_needed(h, n.step)) && !sum_here && !(h == g && ev.sums.count(n.step));
	}
	default:
		return false;
	}
}

}	// namespace protocol
