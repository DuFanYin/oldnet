// A request's steps as this node computes them (step_computation.h).
#include "protocol/node/step_computation.h"

#include <algorithm>

#include "base/reduce.h"
#include "protocol/pieces.h"

using namespace base;

namespace protocol {

// ---- RequestShape

RequestShape::Fit RequestShape::shape_in(int32_t M, int32_t last)
{
	if (M < 1)
		return Fit::SAME;
	if (M_ < 1) {
		M_ = M;
		last_ = last;
		return Fit::NEW;
	}
	return M_ != M || last_ != last ? Fit::WRONG : Fit::SAME;
}

RequestShape::Taken RequestShape::take(Request &&r, int n_ctx)
{
	Taken t;
	if (n_ctx > 0 && (int64_t)r.prompt.size() + r.n_gen - 1 > n_ctx) {	// it would not fit in the state
		t.fits = false;
		t.first_too_long = !too_long_;
		too_long_ = true;
		return t;
	}
	if (!has_req) {
		steps = RequestSteps((int)r.prompt.size(), r.chunk_len);
		t.M = steps.M();
		t.last = steps.M() + r.n_gen - 2;
		t.fit = shape_in(t.M, t.last);
		req = std::move(r);
		has_req = true;
	} else
		req.tokens = std::move(r.tokens);
	t.tokens = std::move(req.tokens);
	req.tokens.clear();
	return t;
}

// ---- ShardState

bool ShardState::catch_up_begins()
{
	caught = false;
	if (catching)
		return false;
	catching = true;
	return true;
}

// ---- StepComputation

// A value goes in pieces of a datagram, each with its header; from one node, a value in pieces with its parity
// (parity_to). Whole: the pusher sends its partial sum once (a multicast), and a node takes in the stage's other P - 1
// partial sums. In slices (of what is added: a partial sum after its own bytes): a pusher sends a slice of its partial
// sum to each node of each other shard (ceil(N / S) a shard at most) and its slice of the sum, its own bytes before
// it, once (a multicast); a node takes in a slice of each other shard's partial sum and each other slice of the sum,
// from each of the shard's nodes that push a slice (NodeRequest::pushers_of).
AllreduceLoad allreduce_load(const Layout &lay, const Link &link, const Settings &set, size_t bytes, bool slices, size_t own)
{
	const int P = lay.P, per_shard = (lay.N + lay.S - 1) / lay.S;
	const size_t dmax = (size_t)link.datagram_max;
	auto datagrams = [&](size_t b, int from) {	// of a value of b bytes from `from` nodes
		const size_t n = pieces_in(b, dmax);
		return from * (double)n + (from == 1 && n > 1 ? 1 : 0);
	};
	auto sent = [&](size_t b, int from) {		// ... their bytes
		const size_t n = pieces_in(b, dmax);
		const double once = (double)b + (double)n * sizeof(MsgHeader);
		return from * once + (from == 1 && n > 1 ? (double)(dmax + 2 + sizeof(MsgHeader)) : 0);
	};
	AllreduceLoad l;
	if (!slices) {
		l.up = sent(bytes, 1);
		l.down = (P - 1) * sent(bytes, 1);
		l.out = datagrams(bytes, 1);
		l.in = (P - 1) * datagrams(bytes, 1);
		return l;
	}
	const int from = std::max(1, std::min(per_shard, std::max(set.pushers, set.slice_pushers)));
	const size_t a = slice_of(bytes - own, P - 1, P).size;		// the largest slice
	auto one = [&](size_t b, bool bytes_of) { return (bytes_of ? sent(b, from) : datagrams(b, from)) / from; };
	l.up = per_shard * (P - 1) * one(a, true) + one(own + a, true);
	l.down = from * (P - 1) * (one(a, true) + one(own + a, true));
	l.out = per_shard * (P - 1) * one(a, false) + one(own + a, false);
	l.in = from * (P - 1) * (one(a, false) + one(own + a, false));
	l.rounds = 2;
	return l;
}

// The time an all-reduce takes its busiest node: its link's busier way or its core (what it takes in and sends, at
// what each datagram costs it), whichever is the longer, as the core takes each datagram in as it comes; and a trip a
// round (the link's delay one way)
double allreduce_ms(const Layout &lay, const Link &link, const Settings &set, size_t bytes, bool slices, size_t own)
{
	const AllreduceLoad l = allreduce_load(lay, link, set, bytes, slices, own);
	const double link_ms = std::max(l.up, l.down) * 8 / (link.mbit * 1e3);
	const double core_ms = (l.in * link.core_in_us + l.out * link.core_out_us) / 1e3;
	return std::max(link_ms, core_ms) + l.rounds * link.delay_ms;
}

// An all-reduce goes in slices where they end it sooner on its busiest node than the partial sums whole, by more than
// slices_save_ms (allreduce_ms): the slices' sums go out a trip after the slices, once added, and a slice is a datagram
// its core takes in and sends however small. So never with P = 2 (a node's links carry as much, and a trip more), nor
// a partial sum of a datagram or two at 16 shards a stage once the core is charged (a mix's projection down, 1040 bytes:
// the slices take a node's core twice the datagrams); with 16 shards a stage, a decode step's 8 KB and more. Only
// what is added word by word (after a node's own bytes: partial_out) is sliced: the head's best token, all its own,
// goes whole, as a value put together of the nodes' shares alone. Every node of the stage has a partial sum of the
// same size and own bytes at an all-reduce, and the same layout and link: they all choose alike.
bool allreduce_in_slices(const Layout &lay, const Link &link, const Settings &set, size_t bytes, size_t own)
{
	if (lay.P < 2 || own > bytes || (bytes - own) % 4 || (bytes - own) / 4 < (size_t)lay.P)
		return false;
	return allreduce_ms(lay, link, set, bytes, false, own) - allreduce_ms(lay, link, set, bytes, true, own) > set.slices_save_ms;
}


size_t AllreducePlan::first_not_made(const KeptValues &kept) const
{
	for (size_t k = segments.size(); k-- > 0;)
		if (segments[k].made(kept))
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

AllreducePlan StepComputation::make_plan(const Layout &lay, int32_t shard, const ValueRoles &r) const
{
	const int g = lay.stage(shard), rank = lay.rank(shard);
	const uint32_t j = (uint32_t)allreduce_;
	const int32_t i = step_;
	AllreducePlan p;
	if (!sliced_) {
		if (!head_rows_.empty()) {	// a partner's: its rows' best, then the shards' it is the partner of
			AllreduceSegment b{ AllreduceSegment::BESTS };
			for (int q : lay.head_served(shard)) {
				b.in.push_back(ValueName{ V_PARTIAL, (uint8_t)j, q, i });
				b.bytes.push_back(8);
			}
			b.out = ValueName{ V_PARTIAL, (uint8_t)j, shard, i };
			p.segments.push_back(std::move(b));
		}
		AllreduceSegment a{ AllreduceSegment::ADD };
		for (int32_t q : r.adders(g, j)) {
			if (q == shard)
				a.mine = (int)a.in.size();
			a.in.push_back(ValueName{ V_PARTIAL, (uint8_t)j, q, i });
			a.bytes.push_back(j == HEAD_ALLREDUCE ? head_partial_bytes(q, lay) : bytes_);
		}
		a.out = ValueName{ V_SUM, (uint8_t)j, g, i };
		p.segments.push_back(std::move(a));
		p.token = j == HEAD_ALLREDUCE;
		return p;
	}
	const size_t added = bytes_ - own_;
	AllreduceSegment a{ AllreduceSegment::ADD_SLICE }, s{ AllreduceSegment::SLICES };
	for (int k = 0; k < lay.P; k++) {
		a.in.push_back(ValueName{ V_PARTIAL, (uint8_t)j, lay.shard(g, k), i, (uint8_t)(rank + 1) });
		a.bytes.push_back(slice_of(added, rank, lay.P).size + (k == rank ? own_ : 0));
		s.in.push_back(ValueName{ V_SUM, (uint8_t)j, g, i, (uint8_t)(k + 1) });
		s.bytes.push_back(own_ + slice_of(added, k, lay.P).size);
	}
	a.mine = s.mine = rank;
	a.out = ValueName{ V_SUM, (uint8_t)j, g, i, (uint8_t)(rank + 1) };
	p.segments.push_back(std::move(a));
	p.segments.push_back(std::move(s));
	return p;
}

bool StepComputation::has_input(int32_t i, const RequestShape &shape, const KeptValues &kept, const Layout &lay, int32_t shard) const
{
	if (shard < 0 || shard >= lay.S)
		return false;
	if (on_ && step_ == i)
		return true;
	const int g = lay.stage(shard);
	if (g > 0)
		return kept.has(ValueName{ V_HIDDEN, 0, g - 1, i });
	if (!shape.has_request() || i > shape.last())
		return false;
	if (i < shape.M())
		return true;
	return kept.token_of(i - 1) != NO_TOKEN;
}

void StepComputation::missing(const KeptValues &kept, std::vector<ValueName> &out) const
{
	// What is missing of its plan's segments (plan) from the first not made: of each segment, but this node's own; a
	// segment the compute side adds is skipped (the last: nothing more). The head's, the step's token too, which stands
	// for its sum (Node::gather: a node of the last stage that has it runs the step without the head and makes no
	// partial sum of it, Node::advance; those that lack it take it from such a node, or from a client). What comes after
	// a segment the compute side is to add is made of it on every node (the slices of the sum): waited for once nothing
	// of that one is missing.
	if (allreduce_ < 0)
		return;
	const AllreducePlan &p = plan_;
	const bool adding = adding_ == allreduce_;
	for (size_t at = p.first_not_made(kept); at < p.segments.size(); at++) {
		const AllreduceSegment &s = p.segments[at];
		if (s.adds() && adding)
			continue;
		const size_t before = out.size();
		for (size_t k = 0; k < s.in.size(); k++)
			if ((int)k != s.mine && !s.kept_in(kept, k))
				out.push_back(s.in[k]);
		if (p.token && at + 1 == p.segments.size() && kept.token_of(step_) == NO_TOKEN)
			out.push_back(ValueName{ V_TOKEN, 0, 0, step_ });
		if (s.adds() && out.size() > before)
			return;
	}
}

bool StepComputation::beyond(const ValueName &n, const ShardState &state, const ValueRoles &r, int32_t shard) const
{
	if (!state.held() || !r.makes(shard, n) || !r.of_state(n))	// the head's: made again of its input
		return false;
	if (state.done() >= n.step)
		return true;
	return (n.kind == V_PARTIAL || n.kind == V_SUM) && on_ && step_ == n.step && allreduces_done_ > n.allreduce;
}

Value StepComputation::value_made(std::vector<char> &&d, uint64_t now) const
{
	Value v;
	v.data = std::move(d);
	v.pos = pos_;
	v.T = T_;
	v.mine = true;
	v.born = now;
	return v;
}

Value StepComputation::value_handed_on(const std::vector<char> &hidden, const RequestShape &shape, uint64_t now) const
{
	WireWriter w;
	w.put<int32_t>(shape.M());
	w.put<int32_t>(shape.last());
	for (int32_t tok : tokens_)
		w.put<int32_t>(tok);
	w.d.insert(w.d.end(), hidden.begin(), hidden.end());
	Value v;
	v.data = std::move(w.d);
	v.pos = pos_;
	v.T = T_;
	v.final = final_;
	v.again = again_;
	v.mine = true;
	v.born = now;
	return v;
}

void StepComputation::begin(const StepJob &j, KeptValues &kept)
{
	on_ = true;
	step_ = j.step;
	pos_ = j.pos;
	T_ = j.T;
	final_ = j.final;
	again_ = j.again;
	tokens_ = j.tokens;
	adding_ = -1;
	allreduces_done_ = 0;
	head_rows_.clear();
	no_allreduce(kept);
}

void StepComputation::allreduce_out(int allreduce, size_t bytes, size_t own, bool sliced, const Layout &lay, int32_t shard,
				    const ValueRoles &r, KeptValues &kept)
{
	allreduce_ = allreduce;
	bytes_ = bytes;
	own_ = own;
	sliced_ = sliced;
	planned(lay, shard, r, kept);
}

void StepComputation::head_partial_out(int allreduce, std::vector<char> &&rows, size_t bytes, const Layout &lay, int32_t shard,
				       const ValueRoles &r, KeptValues &kept)
{
	allreduce_ = allreduce;
	head_rows_ = std::move(rows);
	bytes_ = own_ = bytes;
	sliced_ = false;
	planned(lay, shard, r, kept);
}

void StepComputation::allreduce_done(int allreduce, KeptValues &kept)
{
	if (allreduce_ == allreduce)
		no_allreduce(kept);
	allreduces_done_ = std::max(allreduces_done_, allreduce + 1);
}

void StepComputation::planned(const Layout &lay, int32_t shard, const ValueRoles &r, KeptValues &kept)
{
	plan_ = make_plan(lay, shard, r);
	size_t at = 0;
	for (AllreduceSegment &s : plan_.segments) {
		s.at = at;
		at += s.in.size() + (s.out ? 1 : 0);
	}
	kept.watch(plan_.watched());
}

void StepComputation::no_allreduce(KeptValues &kept)
{
	allreduce_ = -1;
	plan_ = AllreducePlan{};
	kept.watch({});
}

}	// namespace protocol
