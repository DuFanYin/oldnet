// A request's steps as this node computes them (step_computation.h).
#include "protocol/node/step/step_computation.h"

#include <algorithm>

#include "protocol/reduce.h"


namespace protocol {

// ---- StepComputation

size_t AllreducePlan::first_not_made(const ValueStore &values) const
{
	for (size_t k = segments.size(); k-- > 0;)
		if (segments[k].made(values))
			return k + 1;
	return 0;
}

std::vector<ValueName> AllreducePlan::watched() const
{
	std::vector<ValueName> w;
	for (const AllreduceSegment &s : segments) {
		w.insert(w.end(), s.in.begin(), s.in.end());
		if (s.out)
			w.push_back(*s.out);
	}
	return w;
}

AllreducePlan StepComputation::make_plan(const Layout &layout, int32_t shard, const ValueRoles &r) const
{
	const uint32_t j = (uint32_t)allreduce_;
	const int rank = layout.rank(shard);
	const int32_t i = step_;
	AllreducePlan p;
	if (!sliced_) {
		if (!head_rows_.empty()) {	// a partner's: its rows' best, then the shards' it is the partner of
			AllreduceSegment b{ AllreduceSegment::How::bests };
			b.in = r.gathers(i);
			b.bytes.assign(b.in.size(), local_argmax_bytes);
			b.out = r.partial_here(j, i);
			p.segments.push_back(std::move(b));
		}
		AllreduceSegment a{ AllreduceSegment::How::add };
		a.out = r.sum_here(j, i, false);
		a.in = r.stands_for(*a.out);
		for (const ValueName &n : a.in) {
			if (n.at == shard)
				a.mine = (int)a.bytes.size();
			a.bytes.push_back(j == head_allreduce ? head_partial_bytes(n.at, layout) : bytes_);
		}
		p.segments.push_back(std::move(a));
		p.token = j == head_allreduce;
		return p;
	}
	const size_t added = bytes_ - own_;
	AllreduceSegment a{ AllreduceSegment::How::add_slice }, s{ AllreduceSegment::How::slices };
	a.out = r.sum_here(j, i, true);
	a.in = r.stands_for(*a.out);
	s.out = r.sum_here(j, i, false);
	for (int k = 0; k < layout.P; k++) {
		if (a.in[(size_t)k].at == shard)	// none at the handoff: the stage before's
			a.mine = k;
		a.bytes.push_back(slice_of(added, rank, layout.P).size + (k == rank ? own_ : 0));
		s.in.push_back(ValueRoles::slice(*s.out, k));
		s.bytes.push_back(own_ + slice_of(added, k, layout.P).size);
	}
	s.mine = rank;
	p.segments.push_back(std::move(a));
	p.segments.push_back(std::move(s));
	return p;
}

bool StepComputation::has_input(int32_t i, const RequestShape &shape, const ValueStore &values, const Layout &layout, int32_t shard) const
{
	if (shard < 0 || shard >= layout.S)
		return false;
	if (on_ && step_ == i)
		return true;
	const ValueRoles r(layout, shard);
	if (const std::optional<ValueName> in = r.handed_in(i))
		return values.has(*in) && handoff_here(i, values, r);
	if (!shape.has_request() || i > shape.last())
		return false;
	if (i < shape.M())
		return true;
	return values.token_of(i - 1) != no_token;
}

bool StepComputation::handoff_here(int32_t i, const ValueStore &values, const ValueRoles &r)
{
	const std::vector<std::vector<ValueName>> forms = r.handoff_forms(i);
	return forms.empty() || std::any_of(forms.begin(), forms.end(), [&](const std::vector<ValueName> &f) {
		       return std::all_of(f.begin(), f.end(), [&](const ValueName &n) { return values.has(n); });
	       });
}

void StepComputation::missing(const ValueStore &values, std::vector<ValueName> &out) const
{
	// What is missing of its plan's segments (plan) from the first not made: of each segment, but this node's own; a
	// segment the compute side adds is skipped (the last: nothing more). The head's, the step's token too, which stands
	// for its sum (Node::gather: a node of the last stage that has it runs the step without the head and makes no
	// partial sum of it, Node::schedule; those that lack it take it from such a node, or from a coordinator). What comes after
	// a segment the compute side is to add is made of it on every node (the slices of the sum): waited for once nothing
	// of that one is missing.
	if (allreduce_ < 0)
		return;
	const AllreducePlan &p = plan_;
	const bool adding = adding_ == allreduce_;
	for (size_t at = p.first_not_made(values); at < p.segments.size(); at++) {
		const AllreduceSegment &s = p.segments[at];
		if (s.adds() && adding)
			continue;
		const size_t before = out.size();
		for (size_t k = 0; k < s.in.size(); k++)
			if ((int)k != s.mine && !s.held_in(values, k))
				out.push_back(s.in[k]);
		if (p.token && at + 1 == p.segments.size() && values.token_of(step_) == no_token)
			out.push_back(ValueName{ v_token, 0, 0, step_ });
		if (s.adds() && out.size() > before)
			return;
	}
}

bool StepComputation::beyond(const ValueName &n, const KvCacheState &kv_cache, const ValueRoles &r, int32_t shard) const
{
	if (!kv_cache.held() || !r.makes(shard, n) || !r.goes_with_kv_cache(n))	// the head's: made again of its input
		return false;
	if (kv_cache.done() >= n.step)
		return true;
	return r.of_step_here(n) && on_ && step_ == n.step && has_sum(n.allreduce);
}

Value StepComputation::value_made(std::vector<char> &&d, uint64_t now) const
{
	Value v;
	v.data = bytes_of(std::move(d));
	v.pos = pos_;
	v.T = T_;
	v.mine = true;
	v.born = now;
	return v;
}

Value StepComputation::value_handed_on(const std::vector<char> &hidden, const RequestShape &shape, uint64_t now) const
{
	Value v;
	v.data = bytes_of(pack_hidden(shape.M(), shape.last(), tokens, hidden));
	v.pos = pos_;
	v.T = T_;
	v.final = final;
	v.again = again_;
	v.mine = true;
	v.born = now;
	return v;
}

void StepComputation::begin(const StepJob &j, bool hands_in, ValueStore &values)
{
	on_ = true;
	hands_in_ = hands_in;
	step_ = j.step;
	pos_ = j.pos;
	T_ = j.T;
	final = j.final;
	again_ = j.again;
	tokens = j.tokens;
	adding_ = -1;
	allreduces_done_ = 0;
	computing_ = false;
	computed_ = 0;
	head_rows_.clear();
	no_allreduce(values);
}

void StepComputation::allreduce_out(int allreduce, size_t bytes, size_t own, bool sliced, const Layout &layout, int32_t shard,
				    const ValueRoles &r, ValueStore &values)
{
	allreduce_ = allreduce;
	bytes_ = bytes;
	own_ = own;
	sliced_ = sliced;
	planned(layout, shard, r, values);
}

void StepComputation::head_partial_out(int allreduce, std::vector<char> &&rows, size_t bytes, const Layout &layout, int32_t shard,
				       const ValueRoles &r, ValueStore &values)
{
	allreduce_ = allreduce;
	head_rows_ = std::move(rows);
	bytes_ = own_ = bytes;
	sliced_ = false;
	planned(layout, shard, r, values);
}

void StepComputation::allreduce_done(int allreduce, ValueStore &values)
{
	if (allreduce_ == allreduce)
		no_allreduce(values);
	allreduces_done_ = std::max(allreduces_done_, ValueRoles::allreduce_position((uint32_t)allreduce) + 1);
}

void StepComputation::planned(const Layout &layout, int32_t shard, const ValueRoles &r, ValueStore &values)
{
	plan_ = make_plan(layout, shard, r);
	size_t at = 0;
	for (AllreduceSegment &s : plan_.segments) {
		s.at = at;
		at += s.in.size() + (s.out ? 1 : 0);
	}
	values.watch(plan_.watched());
}

void StepComputation::no_allreduce(ValueStore &values)
{
	allreduce_ = -1;
	plan_ = AllreducePlan{};
	values.watch({});
}

}	// namespace protocol
