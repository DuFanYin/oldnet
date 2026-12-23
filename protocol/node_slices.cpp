// All-reduces in slices (Terms::allreduce_slices, the group's): an all-reduce goes in slices where they end it sooner on a node's
// link up than the partial sums whole. Whole, a node gives its part to each of the stage's other shards (the handoff's:
// the next stage's) and adds theirs; in slices, a slice of it to each, and its slice of the sum, the own bytes first, to
// each other: a P-th of the bytes on each link. The same sum either way (protocol/reduce.h): without slices every
// all-reduce goes whole, and a step takes longer where the link up is what it waits for.
#include <algorithm>

#include "protocol/node.h"
#include "protocol/reduce.h"

namespace protocol {

// An all-reduce goes in slices where they end it sooner than the partial sums whole, by more than the trip they add.
// Only what is added, a word a slice at least; never the head's. Every node judges it alike: of the group's terms, the
// layout and the request
bool Node::sliced(const Lane &l, int sg, uint8_t j, int32_t i) const
{
	if (j == head_round || !terms.allreduce_slices)
		return false;
	const AllreduceBytes a = round_bytes(l, sg, j, i);
	return graph.in_slices(terms.link, j, a.own + a.added, a.own);
}

// a slice it holds, or cut of the whole it holds: of a part, slice r of what it adds, its own bytes first if it is of
// rank r; of a sum, the own bytes of rank r and slice r of what is added (join_slices)
std::optional<std::vector<char>> Node::slice_held(const Lane &l, const Name &n) const
{
	if (const std::vector<char> *b = held(l, n))
		return *b;
	if (n.slice < 0 || (n.kind != Kind::part && n.kind != Kind::sum))
		return std::nullopt;
	Name whole = n;
	whole.slice = -1;
	const std::vector<char> *w = held(l, whole);
	if (!w)
		return std::nullopt;
	const int P = layout.P, r = n.slice;
	const AllreduceBytes a = round_bytes(l, n.kind == Kind::part ? layout.stage(n.at) : n.at, n.round, n.step);
	const ByteRange s = slice_of(a.added, r, P);
	const size_t own_all = n.kind == Kind::part ? a.own : (size_t)P * a.own;	// what is not added, before what is
	if (w->size() != own_all + a.added)
		return std::nullopt;
	std::vector<char> out;
	if (n.kind == Kind::sum)
		out.assign(w->begin() + (long)(r * a.own), w->begin() + (long)((r + 1) * a.own));
	else if (layout.rank(n.at) == r)
		out.assign(w->begin(), w->begin() + (long)a.own);
	out.insert(out.end(), w->begin() + (long)(own_all + s.at), w->begin() + (long)(own_all + s.at + s.size));
	return out;
}

// what it lacks of an all-reduce in slices (r: its rank): the sum's slice r, or slice r of every other shard's part
// (want_sum); and the sum's other slices
void Node::want_slices(const Lane &l, std::vector<Want> &out, const Round &a) const
{
	const int r = layout.rank(res.shard);
	std::vector<Name> parts;
	for (const Name &p : a.parts)
		if (p.at != res.shard)
			parts.push_back(slice_name(p, r));
	want_sum(l, out, slice_name(a.sum, r), parts);
	for (int k = 0; k < layout.P; k++)
		if (k != r)
			want(l, out, slice_name(a.sum, k));
}

// the all-reduce in slices the step waits at (give_sums): the sum put together of its slices, once it holds them all;
// else slice r of every shard's part given to the compute side, whose sum's slice it gives back (sum_out)
bool Node::give_slices(Lane &l, const Round &a)
{
	Work &work = l.run->work;
	Step &s = *work.kv.step;
	std::vector<const std::vector<char> *> slices;
	for (int k = 0; k < layout.P; k++)
		if (const std::vector<char> *b = held(l, slice_name(a.sum, k)))
			slices.push_back(b);
	if ((int)slices.size() == layout.P) {
		put(l, a.sum, join_slices(slices, round_bytes(l, a.stage, a.round, s.i).own));
		return true;
	}
	const int r = layout.rank(res.shard);
	if (s.slicing >= 0 || held(l, slice_name(a.sum, r)))
		return false;
	std::vector<std::vector<char>> parts;
	for (const Name &p : a.parts) {
		std::optional<std::vector<char>> b = slice_held(l, slice_name(p, r));
		if (!b)
			return false;
		parts.push_back(std::move(*b));
	}
	s.slicing = a.round;
	cmp.allreduce_in(l.run->id.no, work.kv.version, s.i, a.round, AllreduceInput::of_slice((uint32_t)r, std::move(parts)));
	return true;
}

}	// namespace protocol
