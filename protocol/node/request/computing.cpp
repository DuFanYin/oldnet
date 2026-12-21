// Computing a request's steps at this node (computing.h; Compute): a node that is ready, holds a request's KV cache after
// step i - 1 and has step i's input computes step i. Every node of a shard does; none waits for another of its shard.
// Stage 0 keeps to the steps in flight: it does not start step i before the last stage has done step i - steps_in_flight
// in this attempt.
#include "protocol/node/request/computing.h"

#include <algorithm>

#include "protocol/pieces.h"
#include "protocol/reduce.h"


namespace protocol {

// The head's input of step i is taken while its rows of it are to be computed: the node is ready (its shard's rows
// are there), has not made its partial sum of the head of that step (values) nor is making it, and the last stage
// has not done the step (last_stage_progress: it has the step's token then, and nobody waits for it)
bool takes_head_input(const NodeRequest &c, int32_t i, const NodeContext &node)
{
	return node.ready && c.head().step() != i && !c.values().has(node.roles().partial_here(head_allreduce, i)) &&
	       c.heard.peers.last_stage_progress(c.attempt()) < i;
}

// What the head's rows wait for, on a node of a stage before the last: what a node that pulled a value from this one
// made (ValueRoles::made_by_node_pulling: the head's input of a step whose partial sum of the head this node promised, pulled
// by a node of its stage's partner), the value not made nor being made, the last stage not past it (last_stage_progress)
static void head_input_missing(const NodeRequest &c, const NodeContext &node, std::vector<ValueName> &out)
{
	for (const auto &[n, in] : c.heard.head_demands.inputs(node.roles()))
		if (n.step > c.heard.peers.last_stage_progress(c.attempt()) && c.head().step() != n.step && !c.values().has(n) && !c.values().has(in))
			out.push_back(in);
}

// Step i's tokens on stage g, as a node with no KV cache tells them: the request's, or those of the step's input here
// (0: neither here yet)
static int step_tokens(const NodeRequest &c, const ValueRoles &r, int32_t i)
{
	if (c.shape().has_request())
		return c.shape().T(i);
	const std::optional<ValueName> n = r.handed_in(i);
	const Value *in = n ? c.values().of(*n) : nullptr;
	return in ? in->T : 0;
}

// What the next step waits for, the node holding the KV cache after the step before and computing none (its input,
// StepComputation::has_input): on a stage after the first, what the stage before hands on of it, and the stage before's
// handoff, if it takes one, in the form it goes in (partials_missing) once the step's tokens tell it; on stage 0 the
// request, then the token before it (a generated token's step), or the token the steps in flight hold it back for
// (held_back: the scheduling's policy, Policies::held_back_by).
void Computing::next_input_missing(const NodeRequest &c, std::optional<int32_t> held_back, std::vector<ValueName> &out) const
{
	const int32_t i = works_from(c) + 1;
	const ValueRoles r = node.roles();
	if (const std::optional<ValueName> in = r.handed_in(i)) {
		if (c.shape().last() >= 0 && i > c.shape().last())
			return;
		if (!c.values().has(*in))
			out.push_back(*in);
		if (const int T = step_tokens(c, r, i); T > 0 && !StepComputation::handoff_here(i, c.values(), r))
			partials_missing(c, handoff_allreduce, i, T, out);
	} else if (!c.shape().has_request())
		out.push_back(ValueName{ v_request, 0, 0, 0 });
	else if (i <= c.shape().last()) {
		// a generated token's step waits for the token before it; a step held back by the steps in flight, for the
		// token that says the last stage is far enough
		if (i >= c.shape().M() && c.values().token_of(i - 1) == no_token)
			out.push_back(ValueName{ v_token, 0, 0, i - 1 });
		else if (held_back)
			out.push_back(ValueName{ v_token, 0, 0, *held_back });
	}
	for (int32_t s = history_from(c, i); s < i - 1; s++)	// and the tokens before them its rows are of
		if (c.values().token_of(s) == no_token)
			out.push_back(ValueName{ v_token, 0, 0, s });
}

bool Computing::input_here(const NodeRequest &c, int32_t i) const
{
	if (!c.computing().has_input(i, c.shape(), c.values(), node.layout, node.shard))
		return false;
	for (int32_t s = history_from(c, i); s < i - 1; s++)
		if (c.values().token_of(s) == no_token)
			return false;
	return true;
}

// the token of a position p past the prompt is that of step M - 1 + p - its length: of step i's (its position past the
// prompt i - M), the h before it are those of steps i - 1 - h .. i - 2, of which those from M - 1 on are generated
int32_t Computing::history_from(const NodeRequest &c, int32_t i) const
{
	const int g = node.layout.stage(node.shard);
	if (node.shard < 0 || !c.shape().has_request() || i < c.shape().M() || i > c.shape().last() || !node.layout.reads_tables(g) ||
	    node.layout.holds_tables(node.id, g))
		return i - 1;
	return std::max(c.shape().M() - 1, i - 1 - cmp.rows_history(g));
}

// What the first step from the attempt's start needs, on a node loading its shard (it has no KV cache): its input
// (next_input_missing), and its stage's other shards' partial sums of its first all-reduce, or their sum, which
// stands for them (the integrated model's CanProgressFrom of the start). What it asks tells whether the start can progress
// while the shard loads, which takes longest, not once it has the start (a lost value: lost_value, locations.h); what comes of
// them is taken (Computing::takes). Once ready it takes the start, or pulls its checkpoint, at once, and asks of its next
// step as any node with a KV cache does: the start's checkpoint is asked of its locations alone then, at their pace
// (AskedPeers), not after those nodes' answers about these values. The partial sums are asked in the form the
// all-reduce goes in (AllreduceForms::sliced: whole, or their slice of this node's rank), as the step's tokens say;
// until those are known (step_tokens), what tells them is waited for alone.
void Computing::first_step_missing(const NodeRequest &c, std::optional<int32_t> held_back, std::vector<ValueName> &out) const
{
	if (node.shard < 0)
		return;
	const int32_t i = works_from(c) + 1;
	if (c.shape().last() >= 0 && i > c.shape().last())
		return;
	next_input_missing(c, held_back, out);
	if (const int T = step_tokens(c, node.roles(), i); T > 0)
		partials_missing(c, 0, i, T, out);
}

// The partial sums of all-reduce j of step i (of T tokens) that this node adds (of the handoff, the stage before's), in
// the form the all-reduce goes in (AllreduceForms::sliced: whole, or their slice of this node's rank): those not here,
// nor stood for by their sum (of the same slice) here, this node's own aside
void Computing::partials_missing(const NodeRequest &c, uint32_t j, int32_t i, int T, std::vector<ValueName> &out) const
{
	const ValueRoles r = node.roles();
	for (const ValueName &n : r.stands_for(r.sum_here(j, i, forms.sliced(r.sum_at(j), j, T))))
		if (n.at != node.shard && !c.values().has(n) && !c.values().has(*r.sum_for(n)))
			out.push_back(n);
}

std::vector<ValueName> Computing::wanted(const NodeRequest &c, const StoredCheckpoints::OfRequest *held, std::optional<int32_t> held_back) const
{
	std::vector<ValueName> out;
	if (fetching(c, held, node))	// the start's checkpoint it pulls to take
		out.push_back(ValueName{ v_checkpoint, 0, node.shard, attempt_start(c.attempt()) });
	if (!node.ready) {
		if (!c.kv_cache().held())	// loading its shard: what the first step from the start needs
			first_step_missing(c, held_back, out);
		return out;
	}
	head_input_missing(c, node, out);	// before the last stage, the head's input: of no KV cache
	if (!c.kv_cache().held())
		return out;
	if (c.computing().on())
		c.computing().missing(c.values(), out);
	else
		next_input_missing(c, held_back, out);
	return out;
}

// ---- Computing

AllreduceAt next_allreduce(const NodeRequest &c, const ValueRoles &r)
{
	if (c.computing().on())
		return { c.computing().step(), c.computing().next_allreduce() };
	return { works_from(c) + 1, r.hands_in() ? (int)handoff_allreduce : 0 };	// with no KV cache, the start it takes
}

// Does this node take the value (or a piece of it) now: it is on a shard, does not have it, and it is of a step to
// come from the step it works from, its KV cache's or with none the start's it takes (works_from), not one
// done (nor, within the step being computed, of an all-reduce that has its sum, or whose partial
// sums the compute side is adding: given away, they are not kept, and a piece of one that came late, the copy
// of its last piece say, would begin it anew, every other piece taken for missing and pulled again).
Computing::Takes Computing::takes(const NodeRequest &c, const ValueName &n, const Msg &m) const
{
	const ValueRoles r = node.roles();
	if (r.head_input(n))
		return !c.values().has(n) && takes_head_input(c, n.step, node) ? Takes::yes : Takes::no;
	if (node.shard < 0 || c.values().has(n))
		return Takes::no;
	const int32_t from = works_from(c);	// with no KV cache, the start it takes
	const int k = node.set.retention_of(n.step, value_header(m.h).step.T, c.shape().M());
	if (n.step <= from || n.step > from + k + 1)	// of a step done, nothing is taken
		return Takes::no;
	if (const int32_t i = r.input_of_step(n); i >= 0)	// the step has its input (a second copy of it)
		return !(c.computing().on() && i == c.computing().step()) ? Takes::yes : Takes::no;
	const AllreduceAt next = next_allreduce(c, r);
	if (c.computing().on() && n.step == next.step && c.computing().has_sum(n.allreduce))	// that all-reduce has its sum here
		return Takes::no;
	if (r.order(n) < 0)	// a sum whole: it stands for all of its all-reduce
		return Takes::yes;
	if (const std::optional<ValueName> s = r.sum_for(n); s && c.values().has(*s))
		return Takes::no;
	if (n.kind == v_partial && c.computing().on() && n.step == c.computing().step() && (int)n.allreduce == c.computing().adding())
		return Takes::no;
	if (n.step == next.step && n.allreduce == next.allreduce)	// the next all-reduce's
		return Takes::yes;
	return Takes::ahead;
}

Computing::Next Computing::begin_step(NodeRequest &c, bool prompt_room, std::optional<int32_t> held_back, StepRowsSource &rows)
{
	if (!node.ready || !c.kv_cache().held() || c.kv_cache().snapshot_pending())
		return Next::none;
	if (c.computing().on())
		return Next::gather;
	const int g = node.layout.stage(node.shard);
	const int32_t i = c.kv_cache().done() + 1;
	StepJob j;
	Next next = Next::none;
	if (g == 0 ? !job_from_tokens(c, i, prompt_room, held_back, rows, j, next) : !job_from_input(c, g, i, rows, j, next))
		return next;
	j.request_id = c.id();
	j.kv_cache_version = c.kv_cache().version();
	j.step = i;
	c.computing_.begin(j, node.roles().hands_in(), c.values_);
	cmp.compute(std::move(j));
	return Next::begun;
}

// Step i at the first stage, as its job j: a chunk of the prompt (while the steps in flight allow, and the scheduler lets
// it begin: prompts_at_once), or the token generated last. False: not now (next: WAIT, its input not
// here)
bool Computing::job_from_tokens(NodeRequest &c, int32_t i, bool prompt_room, std::optional<int32_t> held_back, StepRowsSource &rows, StepJob &j,
				Next &next)
{
	if (!c.shape().has_request() || i > c.shape().last())
		return false;
	const bool chunk = i < c.shape().M();
	if (held_back)	// the steps in flight
		return false;
	if (!prompt_room)	// prompts_at_once: requests in their prompt at once (Policies::prompt_room)
		return false;
	j.pos = c.shape().pos(i);
	j.T = c.shape().T(i);
	j.final = c.shape().final(i);
	j.again = i < c.shape().last() && c.shape().T(i + 1) == j.T;
	if (chunk) {
		j.tokens.assign(c.shape().prompt().begin() + j.pos, c.shape().prompt().begin() + j.pos + j.T);
		if (i + 1 < c.shape().M()) {
			const int32_t at = c.shape().pos(i + 1);
			j.next.assign(c.shape().prompt().begin() + at, c.shape().prompt().begin() + at + c.shape().T(i + 1));
		}
		counts.chunks_ahead_most = std::max(counts.chunks_ahead_most, i - c.heard.peers.last_stage_progress(c.attempt()));
	} else {
		if (!input_here(c, i)) {
			next = Next::wait;
			return false;
		}
		j.tokens = { c.values().token_of(i - 1) };
	}
	return rows_of(c, i, j, j.tokens, rows, j.rows);
}

// Step i at stage g after the first, as its job j: from its input, what stage g - 1 handed on (taken: the nodes that
// made it keep it), and the tokens of the prompt's next chunk if its input is here already. False: its input is not
// here, or not of this KV cache (next: WAIT); its rows not here (they are asked for: NONE), the input left
bool Computing::job_from_input(NodeRequest &c, int g, int32_t i, StepRowsSource &rows, StepJob &j, Next &next)
{
	if (!input_here(c, i)) {
		next = Next::wait;
		return false;
	}
	const ValueRoles r = node.roles();
	if (const Value *in = c.values().of(*r.handed_in(i)); in && in->pos == c.kv_cache().n_past()) {
		std::vector<int32_t> tokens;	// the step's, as its input carries them
		StepJob at;
		at.pos = in->pos;
		at.T = in->T;
		if (hidden_of(*in->data, in->T, tokens, nullptr) && !rows_of(c, i, at, tokens, rows, j.rows))
			return false;
	}
	const Value v = c.values_.take(*r.handed_in(i));	// used: the nodes that made it keep it
	if (v.pos != c.kv_cache().n_past() || !hidden_of(*v.data, v.T, j.tokens, &j.hidden)) {	// logged once: gone, to be pulled again
		log.logf("WRONG: request {} step {}: input at {}, the KV cache at {}", c.id(), i, v.pos, c.kv_cache().n_past());
		next = Next::wait;
		return false;
	}
	j.pos = v.pos;
	j.T = v.T;
	// at the last stage, a step whose token this node has (computed again: in a recomputation, catching up) runs
	// without the head: its token is the one it has (done), and the head would wait for every shard's rows
	j.final = v.final && !(g == node.layout.G - 1 && c.values().token_of(i) != no_token);
	j.again = v.again;
	// a prompt's next chunk whose input is here already: its tokens (a stage with the PLE layer reads its rows ahead)
	if (i + 1 < c.shape().M()) {
		const Value *nx = c.values().of(*r.handed_in(i + 1));
		if (nx && nx->T > 0)
			hidden_of(*nx->data, nx->T, j.next, nullptr);
	}
	return true;
}

bool Computing::rows_of(const NodeRequest &c, int32_t i, const StepJob &j, const std::vector<int32_t> &tokens, StepRowsSource &rows,
			std::vector<char> &out) const
{
	const int g = node.layout.stage(node.shard);
	if (!node.layout.reads_tables(g) || node.layout.holds_tables(node.id, g))
		return true;
	// the tokens before the step its rows are of: the prompt's, then those generated (the token of position p past the
	// prompt is that of step M - 1 + p - its length)
	const int h = std::min(cmp.rows_history(g), j.pos);
	const auto &prompt = c.shape().prompt();
	std::vector<int32_t> all;
	all.reserve((size_t)h + tokens.size());
	for (int32_t p = j.pos - h; p < j.pos; p++) {
		const int32_t t = p < (int32_t)prompt.size() ? prompt[(size_t)p] : c.values().token_of(c.shape().M() - 1 + p - (int32_t)prompt.size());
		if (t == no_token)
			return false;
		all.push_back(t);
	}
	all.insert(all.end(), tokens.begin(), tokens.end());
	std::optional<std::vector<char>> got = rows.take(c, i, j.T, std::move(all));
	if (!got)
		return false;
	out = std::move(*got);
	return true;
}

// This node's partial sum of the step being computed's all-reduce, as the compute side gives it (Node::partial_out):
// a partner's of the head, its rows' best, its partial sum once the shards' it is the partner of are here (gather);
// else kept whole, or in slices (AllreduceForms::sliced), each a value (its own rank's after this node's own bytes),
// each but its own rank's pushed to the shard of its rank (of the handoff, to the next stage's: ValueRoles::adding_stage).
// Not of the bytes the compute side told: WRONG. Its partial sum of its stage's handoff is not waited for (the step
// ends); the handoff of the stage before, nothing of its own (empty), is gathered as an all-reduce of this stage's is
// (Node::gather).
Computing::Made Computing::make_part(NodeRequest &c, uint32_t allreduce, std::vector<char> &&partial, size_t own)
{
	const uint64_t now = node.now();
	const int32_t step = c.computing().step();
	const ValueRoles r = node.roles();
	auto value = [&](std::vector<char> &&d) { return c.computing().value_made(std::move(d), now); };
	const bool handoff = allreduce == handoff_allreduce;
	const bool waits_handoff = handoff && partial.empty() && r.hands_in();	// it waits for the stage before's: makes none
	if (!waits_handoff)
		log.transition("MakePart", c.id(), c.attempt(), "step={} allreduce={} shard={}", step, allreduce, node.shard);
	if (allreduce == head_allreduce && !r.gathers(step).empty()) {
		c.computing_.head_partial_out((int)allreduce, std::move(partial), StepComputation::head_partial_bytes(node.shard, node.layout),
					     node.layout, node.shard, r, c.values_);
		return Made::none;
	}
	const size_t o = std::min(own, partial.size());
	const int g = node.layout.stage(node.shard);
	const size_t T = (size_t)c.computing().T();
	if (waits_handoff) {	// the stage before's: of its bytes
		const AllreduceBytes b = forms.bytes_of(g - 1, allreduce).value_or(AllreduceBytes{});
		c.computing_.allreduce_out((int)allreduce, (b.own + b.added) * T, b.own * T, forms.sliced(g - 1, allreduce, (int)T), node.layout,
					   node.shard, r, c.values_);
		return Made::none;
	}
	if (const std::optional<AllreduceBytes> b = forms.bytes_of(g, allreduce); b && (partial.size() != (b->own + b->added) * T || o != b->own * T))
		log.logf("WRONG: request {} step {}: all-reduce {}'s partial sum of {} bytes, {} its own, told {} and {} a token for {} tokens",
			 c.id(), step, allreduce, partial.size(), o, b->own + b->added, b->own, T);
	const bool sliced = forms.sliced(g, allreduce, (int)T);
	if (!handoff)
		c.computing_.allreduce_out((int)allreduce, partial.size(), o, sliced, node.layout, node.shard, r, c.values_);
	if (!sliced) {
		c.values_.put(r.partial_here(allreduce, step), value(std::move(partial)));
		return Made::whole;
	}
	const size_t added = partial.size() - o;
	for (int s = 0; s < node.layout.P; s++) {
		const ByteRange sl = slice_of(added, s, node.layout.P);
		std::vector<char> d(partial.begin(), partial.begin() + (long)(s == node.layout.rank(node.shard) ? o : 0));
		d.insert(d.end(), partial.begin() + (long)(o + sl.at), partial.begin() + (long)(o + sl.at + sl.size));
		c.values_.put(ValueRoles::slice(r.partial_here(allreduce, step), s), value(std::move(d)));
	}
	return Made::slices;
}

// Segment s's inputs are all here, each of its size. What the compute side adds (partial sums, their slices) is looked
// at once all of it is here: one of another size is not of this all-reduce, and every one but this node's own goes,
// pulled again. What this node puts together (the bests, the slices of the sum), one by one in order: one of another
// size goes alone.
bool Computing::gathered(NodeRequest &c, const AllreduceSegment &s)
{
	const uint32_t j = (uint32_t)c.computing().allreduce();
	const int32_t i = c.computing().step();
	if (!s.adds()) {
		for (size_t k = 0; k < s.in.size(); k++) {
			if (!s.held_in(c.values(), k))
				return false;
			if (const size_t b = s.bytes_in(c.values(), k); b != s.bytes[k]) {
				if (s.how == AllreduceSegment::How::bests)
					log.logf("WRONG: request {} step {}: shard {}'s best of the head of {} bytes", c.id(), i, s.in[k].at, b);
				else
					log.logf("WRONG: request {} step {} all-reduce {}: slice {} of the sum is {} bytes", c.id(), i, j, (int)k, b);
				c.values_.drop(s.in[k]);
				return false;
			}
		}
		return true;
	}
	if (!s.all_in(c.values()))
		return false;
	measure();
	for (size_t k = 0; k < s.in.size(); k++)
		if (s.bytes_in(c.values(), k) != s.bytes[k]) {
			log.logf("WRONG: request {} step {} all-reduce {}: {} do not add up", c.id(), i, j,
				 s.how == AllreduceSegment::How::add ? "the partial sums" : "the slices of the partial sums");
			for (size_t o = 0; o < s.in.size(); o++)
				if ((int)o != s.mine)
					c.values_.drop(s.in[o]);
			return false;
		}
	return true;
}

// The all-reduce being computed, by its plan (StepComputation::plan), from the first segment not made. What the compute side adds
// is given it once all here (allreduce_in): this node's own kept (others may pull it), the others' given away; the
// compute side gives back what it added (sum_out). This node puts together a partner's partial sum of the head (kept
// and pushed), the slices of the sum and the sum whole. At the head's all-reduce the step's token, once this node has
// it, stands for the sum. Meanwhile it waits for what is missing (Node::look_at_wait), looked at again each time what
// came is handled (StepComputation::missing). The plan stays as it is until the all-reduce has its sum (summed,
// reduce_segment's last).
Computing::Begin Computing::reduce_begin(NodeRequest &c)
{
	const AllreducePlan &p = c.computing().plan();
	const uint32_t j = (uint32_t)c.computing().allreduce();
	const int32_t i = c.computing().step();
	const bool adding = c.computing().adding() == (int)j;
	if (adding && p.segments.back().adds())
		return {};
	if (const int32_t tok = c.values().token_of(i); p.token && tok != no_token && !p.segments.back().made(c.values())) {
		Value v;
		v.data = bytes_of(argmax_bytes(LocalArgmax{ tok, 0.0f }));
		v.pos = c.computing().pos();
		v.T = c.computing().T();
		c.values_.put(*p.segments.back().out, std::move(v));
	}
	const size_t at = p.first_not_made(c.values());
	if (at == p.segments.size()) {
		const ValueName sum = *p.segments.back().out;	// (summed ends the plan)
		Begin b;
		b.summed = summed(c, j, sum);
		cmp.allreduce_in(c.id(), c.kv_cache().version(), i, j, AllreduceInput::of_sum(std::vector<char>(*c.values().at(sum).data)));
		return b;
	}
	return { at, std::nullopt };
}

// Segment `at` of the all-reduce being computed, its inputs all here (gathered): the bests put together here, kept (the
// core pushes them, and the next segment follows); the partial sums or their slices given to the compute side to add
// (the segments after it waited for meanwhile: Node::gather); the slices of the sum joined, the sum given to it, and
// kept (pushed, to the hot standbys)
Computing::Segment Computing::reduce_segment(NodeRequest &c, size_t at)
{
	const AllreducePlan &p = c.computing().plan();
	if (at >= p.segments.size())
		return {};
	const AllreduceSegment &s = p.segments[at];
	const uint32_t j = (uint32_t)c.computing().allreduce();
	const int32_t i = c.computing().step();
	const bool adding = c.computing().adding() == (int)j;
	if ((s.adds() && adding) || !gathered(c, s))	// being added: meanwhile what comes after it
		return {};
	switch (s.how) {
	case AllreduceSegment::How::bests: {
		std::vector<char> d = c.computing().head_rows();
		for (const ValueName &n : s.in) {
			const std::vector<char> &b = *c.values().at(n).data;
			d.insert(d.end(), b.begin(), b.end());
		}
		c.values_.put(*s.out, c.computing().value_made(std::move(d), node.now()));
		return { *s.out, std::nullopt };
	}
	case AllreduceSegment::How::add:
	case AllreduceSegment::How::add_slice: {
		std::vector<std::vector<char>> parts;
		for (size_t k = 0; k < s.in.size(); k++)
			if ((int)k == s.mine)
				parts.push_back(*c.values().at(s.in[k]).data);
			else
				parts.push_back(*c.values_.take(s.in[k]).data);
		c.computing_.adding_begins((int)j);
		cmp.allreduce_in(c.id(), c.kv_cache().version(), i, j,
				 s.how == AllreduceSegment::How::add ? AllreduceInput::of_partials(std::move(parts))
								: AllreduceInput::of_slice((uint32_t)node.layout.rank(node.shard), std::move(parts)));
		return {};
	}
	case AllreduceSegment::How::slices: {
		std::vector<const std::vector<char> *> slices;
		for (const ValueName &n : s.in)
			slices.push_back(c.values().at(n).data.get());
		std::vector<char> whole = join_slices(slices, c.computing().own());
		const std::optional<ValueName> out = s.out;	// summed_slices may end the plan, and s with it
		const bool fresh = c.values_.try_put(*out, c.computing().value_made(std::vector<char>(whole), node.now())).second;
		const SumMade sm = summed_slices(c, j);
		cmp.allreduce_in(c.id(), c.kv_cache().version(), i, j, AllreduceInput::of_sum(std::move(whole)));
		return { fresh ? out : std::nullopt, sm };
	}
	}
	return {};
}

// What the compute side added of an all-reduce of the step being computed: the output of the segment of its plan it was
// given (StepComputation::plan), of the shape of the all-reduce being computed (it answers before it goes on). The sum of the
// partial sums whole, of an all-reduce at or after the first without its sum, ends the all-reduce, kept in their place
// (summed) and pushed (to the hot standbys): the compute side goes on with it itself. This node's rank's slice of the sum, of the all-reduce being
// computed, is kept (given part of it by another node of its shard: made here whole) and pushed to the stage, and the
// gathering goes on.
Computing::Summed Computing::sum_out(NodeRequest &c, uint32_t allreduce, std::vector<char> &&s)
{
	const uint64_t now = node.now();
	const int32_t step = c.computing().step();
	const bool sliced = c.computing().sliced();
	if (sliced ? (int)allreduce != c.computing().allreduce() : c.computing().has_sum(allreduce))
		return Summed{};
	c.computing_.added((int)allreduce);
	const ValueName n = node.roles().sum_here(allreduce, step, sliced);
	if (!sliced) {
		Value v;
		v.data = bytes_of(std::move(s));
		v.pos = c.computing().pos();
		v.T = c.computing().T();
		const bool fresh = c.values_.try_put(n, std::move(v)).second;	// one that came meanwhile stays
		Summed out;
		out.summed = summed(c, allreduce, n);
		if (fresh)
			out.push = n;
		return out;
	}
	Value v;
	v.data = bytes_of(std::move(s));
	v.pos = c.computing().pos();
	v.T = c.computing().T();
	v.mine = true;
	v.born = now;
	Summed out;
	out.gathered = true;
	out.slice = n;
	if (const auto [kept, fresh] = c.values_.try_put(n, std::move(v)); fresh)
		out.push = n;
	return out;
}

// The all-reduce has its sum, kept: the others' partial sums of it go, the step goes on. This node's own stays
// until it has the sum of its next all-reduce: the nodes it went to pull the pieces of it they miss from this
// node (the pieces came from it), and are given those pieces, not the sum whole (PullServing::pull_msg). The sum
// stands for it where it was pushed (the late), told the loop (SumMade).
Computing::SumMade Computing::summed(NodeRequest &c, uint32_t allreduce, const ValueName &sum)
{
	const int32_t i = c.computing().step();
	c.values_.made_here(sum, node.now());	// this node's partial sum of it is computed now
	make_sum(c, allreduce);
	return SumMade{ i, allreduce, sum, false };
}

// The all-reduce has its sum: the others' partial sums of it (or their slices) go, the step goes on. This node's own stays until it has the sum of its next all-reduce (its slices too); its partial sum
// of the head, on a stage before the last, until trimmed (made of no step of its own).
void Computing::make_sum(NodeRequest &c, uint32_t allreduce)
{
	const int32_t i = c.computing().step();
	c.values_.allreduce_done(i, allreduce, node.shard, node.layout.last_stage(node.shard));
	c.computing_.allreduce_done((int)allreduce, c.values_);
	counts.allreduce_sums++;
	log.transition("MakeSum", c.id(), c.attempt(), "step={} allreduce={} stage={}", i, allreduce, node.roles().sum_at(allreduce));
}

// The all-reduce in slices has its sum: each slice of it stands for this node's slice of its partial sum (it is
// given when a node pulls that: to whom that was pushed, to the late, the slice stands for it too, told the loop:
// SumMade), and for the others' slices of its rank.
Computing::SumMade Computing::summed_slices(NodeRequest &c, uint32_t allreduce)
{
	const uint64_t now = node.now();
	const int32_t i = c.computing().step();
	const ValueName whole = node.roles().sum_here(allreduce, i, false);
	for (const ValueName &n : node.roles().slices_of(whole))
		c.values_.made_here(n, now);
	make_sum(c, allreduce);
	return SumMade{ i, allreduce, whole, true };
}

// What this stage hands on of the step being computed, the same bits on every shard of it: at a stage before the last,
// to the next stage (with a handoff, made before it: the step goes on); at the last, the input to the head (its last
// position, mixed and normed), before the head's all-reduce, to be pushed to the nodes of the stages whose partner
// this shard is, which compute their rows of the head of it (head_made): with one stage no other node takes it.
std::optional<ValueName> Computing::hidden_out(NodeRequest &c, int32_t step, std::vector<char> &&hidden)
{
	if (node.layout.G < 2)
		return std::nullopt;
	const ValueName n = node.roles().handed_on_here(step);
	if (c.values().has(n))
		return std::nullopt;
	c.values_.put(n, c.computing().value_handed_on(hidden, c.shape(), node.now()));
	return n;
}

// On a node of a stage before the last, the head's input of a step that came, of which its rows are not computed yet
// (takes_head_input): to the compute side, one at a time, the earliest first. Of no KV cache: whatever this node holds
// of the request
void Computing::head_next(NodeRequest &c)
{
	if (!node.ready || node.shard < 0 || node.layout.last_stage(node.shard) || c.head().step() != no_step)
		return;
	while (const ValueName *e = c.values().first_hidden(node.layout.G - 1)) {	// by step, the earliest first
		const ValueName n = *e;
		const Value &v = c.values().at(n);
		const size_t head = hidden_header_bytes(v.T);
		if (v.data->size() < head) {	// logged once: it goes, to be pulled again
			log.logf("WRONG: request {} step {}: the head's input of {} bytes, {} tokens", c.id(), n.step, v.data->size(), v.T);
			c.values_.drop(n);
			continue;
		}
		c.head_.begin(n.step);
		cmp.head(c.id(), c.head().step(), std::vector<char>(v.data->begin() + (long)head, v.data->end()));
		return;
	}
}

// the compute side's best token of this shard's rows of the head, of the head's input of step `step`: kept as this
// node's partial sum of the head's all-reduce (made here: Retain), to be pushed to its stage's partner, the nodes promised
// told
std::optional<ValueName> Computing::make_head_part(NodeRequest &c, int32_t step, std::vector<char> &&argmax)
{
	const uint64_t now = node.now();
	c.head_.ends();
	const ValueRoles r = node.roles();
	const ValueName e = r.head_input_of(step), n = r.partial_here(head_allreduce, step);
	const Value *in = c.values().of(e);
	if (argmax.size() == local_argmax_bytes && !c.values().has(n)) {
		Value v;
		v.data = bytes_of(std::move(argmax));
		if (in) {
			v.pos = in->pos;
			v.T = in->T;
		}
		v.final = true;
		v.mine = true;
		v.born = now;
		counts.head_rows_computed++;
		c.values_.put(n, std::move(v));
		log.transition("MakePart", c.id(), c.attempt(), "step={} allreduce={} shard={}", step, head_allreduce, node.shard);
		return n;
	}
	if (argmax.size() != local_argmax_bytes)
		log.logf("WRONG: request {} step {}: the head's best of {} bytes", c.id(), step, argmax.size());
	return std::nullopt;
}

// the head's input of step `step` used (its rows' best made, or not taken): it goes, and the next is given
void Computing::head_input_used(NodeRequest &c, int32_t step)
{
	c.values_.drop(node.roles().head_input_of(step));
	head_next(c);
}

// The step done: its KV cache after it, the wait ended; at the last stage the step's token (what a stage before the
// last hands on went as it was made: hidden_out)
Computing::Finished Computing::finish(NodeRequest &c, int32_t step, StepResult &&result)
{
	c.computing_.ends(c.values_);
	c.kv_cache_.step_done(step, c.computing().pos() + c.computing().T(), node.now());
	log.transition("Finish", c.id(), c.attempt(), "step={}", step);
	actions.wait_ends(c);
	Finished f;
	if (node.layout.last_stage(node.shard))
		f.token = actions.take_token(c, step, result.has_token ? result.token : c.values().token_of(step), c.attempt(), true, -1);
	return f;
}

}	// namespace protocol
