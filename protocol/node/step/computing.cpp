// Computing a request's steps at this node (computing.h; Compute): a node that is ready, holds a request's state after step i - 1 and has step i's input computes step
// i. Every node of a shard does; none waits for another of its shard.
//
// A step's input: for stage 0 its tokens (a prompt's chunk from the request, a generated token
// from the step before), for the other stages what the stage before hands on. At each all-reduce the
// compute side gives this shard's partial sum and waits for the sum of the stage's; the protocol gathers
// the other shards' partial sums and has the compute side add them, which gives the sum back to be kept in
// their place (or takes the sum from a node that has it). A partial sum's first bytes may be the node's own (its
// share of a value put together, partial_out), which the sum takes as they are, in rank order: an all-reduce of
// shares alone is an all-gather, one trip. Where that saves time (allreduce_in_slices) the partial sums go in
// slices, one to each shard of the stage: a node gathers its rank's slice of every shard's partial sum (of what is
// added), has the compute side add them, and gives the stage that slice of the sum, its own bytes before it; with
// every slice of the sum, the compute side goes on with the sum. Each node's link down then carries 2 (P - 1) / P
// of what is added at an all-reduce, not P - 1 times. A step waiting at an all-reduce does not hold up
// another request's step: the compute side takes them as independent (yielding, which is all that keeps several
// requests from deadlocking). In the last stage a step whose head runs has one more all-reduce, the head's
// (HEAD_ALLREDUCE): the last stage makes the head's input (its last position, mixed and normed) and each of its
// shards hands it to the stages it is the partner of (hidden_out, Layout::head_from); a node of such a stage gives
// its partner the best token of its shard's rows of the head (of no state: head_made). A partner's partial sum is
// the best of its own rows, then each of those shards' (gather), and the best of the last stage's partial sums is
// the step's token. So a node of the last stage whose state is beyond a step has that step's token. A step whose
// token the node has already (computed again) runs without the head.
//
// Stage 0 keeps to the steps in flight: it does not start step i before the last stage has done
// step i - steps_in_flight in this attempt. While tokens are generated that holds by itself (the
// next token comes of the last stage's step); it matters when the input is known ahead: a prompt
// of several chunks, a request recomputed.
#include "protocol/node/step/computing.h"

#include <algorithm>

#include "protocol/pieces.h"
#include "protocol/reduce.h"

using namespace base;

namespace protocol {

// The head's input of step i is taken while its rows of it are to be computed: the node is ready (its shard's rows
// are there), has not made its partial sum of the head of that step (values) nor is making it, and the last stage
// has not done the step (top: it has the step's token then, and nobody waits for it)
bool takes_head_input(const StepRequest &c, int32_t i, const NodeFacts &node)
{
	return node.ready && c.head.step() != i && !c.values.has(ValueName{ V_PARTIAL, HEAD_ALLREDUCE, node.shard, i }) &&
	       c.peers.top(c.attempt) < i;
}

// What the head's rows wait for, on a node of a stage before the last: what a node that pulled a value from this one
// made (ValueRoles::made_by_puller: the head's input of a step whose partial sum of the head this node promised, pulled
// by a node of its stage's partner), the value not made nor being made, the last stage not past it (top)
static void head_input_missing(const StepRequest &c, const NodeFacts &node, std::vector<ValueName> &out)
{
	const ValueRoles r = node.roles();
	for (const auto &[n, by] : c.values.all_promised())
		if (const std::optional<ValueName> in = r.made_by_puller(n);
		    in && n.step > c.peers.top(c.attempt) && c.head.step() != n.step && !c.values.has(n) && !c.values.has(*in))
			out.push_back(*in);
}

// What the next step waits for, the node holding the state after the step before and computing none: on a stage after
// the first, what the stage before hands on of it; on stage 0 the request, then the token before it (a generated
// token's step), or the last stage's step that the steps in flight hold it back for. How far the last stage is (top) is
// worked out only there.
static void next_input_missing(const StepRequest &c, const NodeFacts &node, std::vector<ValueName> &out)
{
	const int g = node.lay.stage(node.shard);
	const int32_t i = works_from(c) + 1;
	if (g > 0) {
		if ((c.shape.last() < 0 || i <= c.shape.last()) && !c.values.has(ValueName{ V_HIDDEN, 0, g - 1, i }))
			out.push_back(ValueName{ V_HIDDEN, 0, g - 1, i });
		return;
	}
	if (!c.shape.has_request())
		out.push_back(ValueName{ V_REQ, 0, 0, 0 });
	else if (i <= c.shape.last()) {
		// a generated token's step waits for the token before it. A step held by the steps in
		// flight waits for the last stage to have done step i - steps_in_flight in this attempt:
		// that step's token, made in this attempt, says so
		const int w = StepComputation::in_flight_at(i, c.shape.M(), node.set, node.lay.G);
		if (i >= c.shape.M() && c.values.token_of(i - 1) == NO_TOKEN)
			out.push_back(ValueName{ V_TOKEN, 0, 0, i - 1 });
		else if (i > c.peers.top(c.attempt) + w)
			out.push_back(ValueName{ V_TOKEN, 0, 0, i - w });
	}
}

// What the first step from the attempt's start needs, on a node loading its shard (it has no state): its input
// (next_input_missing), and its stage's other shards' partial sums of its first all-reduce, or their sum, which
// stands for them (the integrated model's CanGoOnFrom of the start). What it asks tells whether the start can go on
// while the shard loads, which takes longest, not once it has the start (a dead end: Pulling::round); what comes of
// them is taken (Node::takes). Once ready it takes the start, or pulls its checkpoint, at once, and asks of its next
// step as any node with a state does: the start's checkpoint is asked of its holders alone then, at their pace
// (AskedPeers), not after those nodes' answers about these values. Whether that all-reduce goes in slices only its
// computing tells (by the bytes of its partial sums: allreduce_in_slices), so it asks of each partial sum whole and
// of its slice of this node's rank: one of them is never held, and only both at a dead end make one
// (Pulling::dead_end). Once one of them is here, neither is waited for.
static void first_step_missing(const StepRequest &c, const NodeFacts &node, std::vector<ValueName> &out)
{
	if (node.shard < 0)
		return;
	const int32_t i = works_from(c) + 1;
	if (c.shape.last() >= 0 && i > c.shape.last())
		return;
	next_input_missing(c, node, out);
	const int g = node.lay.stage(node.shard);
	for (int k = 0; k < node.lay.P; k++) {
		const int32_t q = node.lay.shard(g, k);
		if (q == node.shard)
			continue;
		const ValueRoles r = node.roles();
		const ValueName whole{ V_PARTIAL, 0, q, i }, slice = r.other_form(whole);
		if (c.values.has(whole) || c.values.has(*r.sum_for(whole)) || c.values.has(slice) || c.values.has(*r.sum_for(slice)))
			continue;	// one form here: the all-reduce goes as that one
		out.push_back(whole);
		out.push_back(slice);
	}
}

std::vector<ValueName> wanted(const StepRequest &c, const StoredCheckpoints::Held *held, const NodeFacts &node)
{
	std::vector<ValueName> out;
	if (fetching(c, held, node))	// the start's checkpoint it pulls to take
		out.push_back(ValueName{ V_CHECKPOINT, 0, node.shard, attempt_start(c.attempt) });
	if (!node.ready) {
		if (!c.state.held())	// loading its shard: what the first step from the start needs
			first_step_missing(c, node, out);
		return out;
	}
	head_input_missing(c, node, out);	// before the last stage, the head's input: of no state
	if (!c.state.held())
		return out;
	if (c.computing.on())
		c.computing.missing(c.values, out);
	else
		next_input_missing(c, node, out);
	return out;
}

// ---- Computing

// The prompt's steps and the last step are part of the request: the same for every node and for the
// whole request. A node learns them once, from the request or from a node that knows them (in
// a value handed on, in a snapshot). A sender that does not know them takes nothing away, and two
// who know must agree.
void Computing::shape_in(StepRequest &c, int32_t M, int32_t last)
{
	if (c.shape.shape_in(M, last) == RequestShape::Fit::WRONG)
		log.logf("WRONG: request %u: %d steps of prompt and last step %d, had %d and %d", c.id, M, last, c.shape.M(), c.shape.last());
}

std::optional<std::vector<int32_t>> Computing::request_in(StepRequest &c, const Msg &m)
{
	Request r;
	if (!unpack_request(m.data, r) || r.n_gen < 1 || r.prompt.empty())
		return std::nullopt;
	const size_t prompt = r.prompt.size();
	const int n_gen = r.n_gen;
	RequestShape::Taken t = c.shape.take(std::move(r), node.set.n_ctx);
	if (!t.fits) {
		if (t.first_too_long)
			log.logf("request %u: %zu prompt tokens and %d to generate do not fit in %d positions: not taken", c.id, prompt,
				 n_gen, node.set.n_ctx);
		return std::nullopt;
	}
	if (t.fit == RequestShape::Fit::WRONG)
		log.logf("WRONG: request %u: %d steps of prompt and last step %d, had %d and %d", c.id, t.M, t.last, c.shape.M(), c.shape.last());
	return std::move(t.tokens);
}

// Does this node take the value (or a piece of it) now: it is on a shard, does not have it, and it is of a step to
// come from the step it works from, its state's or with none the start's it takes (works_from), not one
// done (nor, within the step being computed, of an all-reduce that has its sum, or whose partial
// sums the compute side is adding: given away, they are not kept, and a piece of one that came late, the copy
// of its last piece say, would begin it anew, every other piece taken for lost and pulled again).
bool Computing::takes(const StepRequest &c, const ValueName &n, const Msg &m) const
{
	const ValueRoles r = node.roles();
	if (r.head_input(n))
		return !c.values.has(n) && takes_head_input(c, n.step, node);
	if (node.shard < 0 || c.values.has(n))
		return false;
	const int32_t from = works_from(c);	// with no state, the start it takes
	const int k = node.set.kept_of(n.step, value_header(m.h).step.T, c.shape.M());
	if (n.step <= from || n.step > from + k + 1)	// of a step done, nothing is taken
		return false;
	if (const int32_t i = r.input_of_step(n); i >= 0)
		return !(c.computing.on() && i == c.computing.step());	// the step has its input (a second copy of it)
	const int32_t next = c.computing.on() ? c.computing.step() : from + 1;
	const int allreduces_done = c.computing.on() ? c.computing.allreduces_done() : 0;
	const int next_allreduce = c.computing.on() ? c.computing.next_allreduce() : 0;
	if (n.step == next && n.allreduce < allreduces_done)	// that all-reduce has its sum here
		return false;
	if (r.order(n) < 0)	// not pushed when made (a sum whole): it comes only when pulled
		return true;
	if (const std::optional<ValueName> s = r.sum_for(n); s && c.values.has(*s))
		return false;
	if (n.kind == V_PARTIAL && c.computing.on() && n.step == c.computing.step() && (int)n.allreduce == c.computing.adding())
		return false;
	if ((n.step == next && n.allreduce == next_allreduce) || c.values.coming(n))	// the next all-reduce's
		return true;
	return early_room(c, m, next, next_allreduce);
}

// A partial sum (a slice of one, of the sum) that came before its all-reduce, m, is kept only while there is room: the
// next all-reduce's always (takes; next: the step computed or to be, next_allreduce: StepComputation's); of the
// all-reduces beyond, Settings::early_partials_kb in all, those coming in pieces at their whole size, a
// value let in for its first piece. What is not kept is pulled by name when its all-reduce comes.
bool Computing::early_room(const StepRequest &c, const Msg &m, int32_t next, int next_allreduce) const
{
	auto ahead = [&](const ValueName &o, bool mine) {	// a slice of a sum this node used is its own
		return ((o.kind == V_PARTIAL && o.at != node.shard) || (o.kind == V_SUM && o.slice && !mine)) &&
		       (o.step != next || o.allreduce != next_allreduce);
	};
	size_t bytes = m.h.part ? (size_t)(m.h.part >> 16) * (size_t)link.datagram_max : m.data.size();
	c.values.each([&](const ValueName &o, const Value &v) {
		if (ahead(o, v.mine))
			bytes += v.data.size();
	});
	for (const auto &[o, k2] : c.values.all_coming())
		if (ahead(o, false))
			bytes += (size_t)k2.count * (size_t)link.datagram_max;
	return bytes <= (size_t)node.set.early_partials_kb * 1024;
}

// The compute side's state of the request goes, and the step or the head's rows it computes with it: a new version of
// the state (what the compute side says of an older one is not taken: Node::of_state), which holds nothing
void Computing::forget(StepRequest &c)
{
	if (c.state.held() || c.computing.on() || c.head.step() != NO_STATE)
		cmp.forget(c.id);
	c.head.ends();
	c.state.forget();
	c.computing.ends(c.values);
}

// A whole state, after step `step`, takes the place of the compute side's (state transfer, a checkpoint: Node::take_state): a
// new version, held at that step
void Computing::state_taken(StepRequest &c, int32_t step, int32_t n_past)
{
	forget(c);
	c.state.taken(step, n_past);
}

Computing::Next Computing::advance(StepRequest &c, bool admitted)
{
	if (!node.ready || !c.state.held() || c.state.snapshot_pending())
		return Next::NONE;
	if (c.computing.on())
		return Next::GATHER;
	const int g = node.lay.stage(node.shard);
	const int32_t i = c.state.done() + 1;
	StepJob j;
	Next next = Next::NONE;
	if (g == 0 ? !job_from_tokens(c, i, admitted, j, next) : !job_from_input(c, g, i, j, next))
		return next;
	j.req_id = c.id;
	j.state_version = c.state.version();
	j.step = i;
	c.state.step_begins(i);	// caught up, if it was catching up and its input was not pulled whole
	c.computing.begin(j, c.values);
	cmp.compute(std::move(j));
	return Next::NONE;
}

// Step i at the first stage, as its job j: a chunk of the prompt (while the steps in flight allow, and the request is
// admitted to its prompt: prompts_at_once), or the token generated last. False: not now (next: WAIT, its input not
// here)
bool Computing::job_from_tokens(StepRequest &c, int32_t i, bool admitted, StepJob &j, Next &next)
{
	if (!c.shape.has_request() || i > c.shape.last())
		return false;
	const bool chunk = i < c.shape.M();
	if (i > c.peers.top(c.attempt) + StepComputation::in_flight_at(i, c.shape.M(), node.set, node.lay.G))	// the steps in flight
		return false;
	if (i == 0 && node.set.prompts_at_once > 0 && !admitted)	// prompts_at_once: requests in their prompt at once
		return false;
	j.pos = c.shape.pos(i);
	j.T = c.shape.T(i);
	j.final = c.shape.final(i);
	j.again = i < c.shape.last() && c.shape.T(i + 1) == j.T;
	if (chunk) {
		j.tokens.assign(c.shape.prompt().begin() + j.pos, c.shape.prompt().begin() + j.pos + j.T);
		if (i + 1 < c.shape.M()) {
			const int32_t at = c.shape.pos(i + 1);
			j.next.assign(c.shape.prompt().begin() + at, c.shape.prompt().begin() + at + c.shape.T(i + 1));
		}
		counts.chunks_ahead_most = std::max(counts.chunks_ahead_most, i - c.peers.top(c.attempt));
	} else {
		if (!c.computing.has_input(i, c.shape, c.values, node.lay, node.shard)) {
			next = Next::WAIT;
			return false;
		}
		j.tokens = { c.values.token_of(i - 1) };
	}
	return true;
}

// Step i at stage g after the first, as its job j: from its input, what stage g - 1 handed on (taken: the nodes that
// made it keep it), and the tokens of the prompt's next chunk if its input is here already. False: its input is not
// here, or not of this state (next: WAIT)
bool Computing::job_from_input(StepRequest &c, int g, int32_t i, StepJob &j, Next &next)
{
	if (!c.computing.has_input(i, c.shape, c.values, node.lay, node.shard)) {
		next = Next::WAIT;
		return false;
	}
	const Value v = c.values.take(ValueName{ V_HIDDEN, 0, g - 1, i });	// used: the nodes that made it keep it
	if (v.pos != c.state.n_past() || !hidden_of(v.data, v.T, j.tokens, &j.hidden)) {	// logged once: gone, to be pulled again
		log.logf("WRONG: request %u step %d: input at %d, the state at %d", c.id, i, v.pos, c.state.n_past());
		next = Next::WAIT;
		return false;
	}
	j.pos = v.pos;
	j.T = v.T;
	// at the last stage, a step whose token this node has (computed again: in a recomputation, catching up) runs
	// without the head: its token is the one it has (done), and the head would wait for every shard's rows
	j.final = v.final && !(g == node.lay.G - 1 && c.values.token_of(i) != NO_TOKEN);
	j.again = v.again;
	// a prompt's next chunk whose input is here already: its tokens (a stage with the PLE layer reads its rows ahead)
	if (i + 1 < c.shape.M()) {
		const Value *nx = c.values.of(ValueName{ V_HIDDEN, 0, g - 1, i + 1 });
		if (nx && nx->T > 0)
			hidden_of(nx->data, nx->T, j.next, nullptr);
	}
	return true;
}

// This node's partial sum of the step being computed's all-reduce, as the compute side gives it (Node::partial_out):
// a partner's of the head, its rows' best, its partial sum once the shards' it is the partner of are here (gather);
// else kept whole, or in slices, each a value (its own rank's after this node's own bytes), each but its own rank's
// pushed to the shard of its rank
Computing::Made Computing::partial_out(StepRequest &c, uint32_t allreduce, std::vector<char> &&partial, size_t own)
{
	const uint64_t now = node.now();
	const int32_t step = c.computing.step();
	const ValueRoles r = node.roles();
	auto value = [&](std::vector<char> &&d) { return c.computing.value_made(std::move(d), now); };
	log.transition("MakePart", c.id, c.attempt, "step=%d allreduce=%u shard=%d", step, allreduce, node.shard);
	if (allreduce == HEAD_ALLREDUCE && !r.gathers(step).empty()) {
		c.computing.head_partial_out((int)allreduce, std::move(partial), StepComputation::head_partial_bytes(node.shard, node.lay),
					     node.lay, node.shard, r, c.values);
		return Made::NONE;
	}
	const size_t o = std::min(own, partial.size());
	c.computing.allreduce_out((int)allreduce, partial.size(), o, allreduce_in_slices(node.lay, link, node.set, partial.size(), o), node.lay,
				  node.shard, r, c.values);
	if (!c.computing.sliced()) {
		c.values.keep(ValueName{ V_PARTIAL, (uint8_t)allreduce, node.shard, step }, value(std::move(partial)));
		return Made::WHOLE;
	}
	const size_t added = partial.size() - o;
	for (int s = 0; s < node.lay.P; s++) {
		const ByteRange sl = slice_of(added, s, node.lay.P);
		std::vector<char> d(partial.begin(), partial.begin() + (long)(s == node.lay.rank(node.shard) ? o : 0));
		d.insert(d.end(), partial.begin() + (long)(o + sl.at), partial.begin() + (long)(o + sl.at + sl.size));
		c.values.keep(ValueName{ V_PARTIAL, (uint8_t)allreduce, node.shard, step, (uint8_t)(s + 1) }, value(std::move(d)));
	}
	return Made::SLICES;
}

// Segment s's inputs are all here, each of its size. What the compute side adds (partial sums, their slices) is looked
// at once all of it is here: one of another size is not of this all-reduce, and every one but this node's own goes,
// pulled again. What this node puts together (the bests, the slices of the sum), one by one in order: one of another
// size goes alone.
bool Computing::gathered(StepRequest &c, const AllreduceSegment &s)
{
	const uint32_t j = (uint32_t)c.computing.allreduce();
	const int32_t i = c.computing.step();
	if (!s.adds()) {
		for (size_t k = 0; k < s.in.size(); k++) {
			if (!s.kept_in(c.values, k))
				return false;
			if (const size_t b = s.bytes_in(c.values, k); b != s.bytes[k]) {
				if (s.how == AllreduceSegment::BESTS)
					log.logf("WRONG: request %u step %d: shard %d's best of the head of %zu bytes", c.id, i, s.in[k].at, b);
				else
					log.logf("WRONG: request %u step %d all-reduce %u: slice %d of the sum is %zu bytes", c.id, i, j, (int)k, b);
				c.values.drop(s.in[k]);
				return false;
			}
		}
		return true;
	}
	if (!s.all_in(c.values))
		return false;
	measure();
	for (size_t k = 0; k < s.in.size(); k++)
		if (s.bytes_in(c.values, k) != s.bytes[k]) {
			log.logf("WRONG: request %u step %d all-reduce %u: %s do not add up", c.id, i, j,
				 s.how == AllreduceSegment::ADD ? "the partial sums" : "the slices of the partial sums");
			for (size_t o = 0; o < s.in.size(); o++)
				if ((int)o != s.mine)
					c.values.drop(s.in[o]);
			return false;
		}
	return true;
}

// The all-reduce being computed, by its plan (StepComputation::plan), from the first segment not made. What the compute side adds
// is given it once all here (allreduce_in): this node's own kept (others may pull it), the others' given away; the
// compute side gives back what it added (sum_out). What this node puts together it puts together: a partner's partial
// sum of the head (its rows' best, then each of the shards' whose partner it is, in shard order: an 8-byte best each,
// all its own; the compute side takes the best of all), kept and pushed; the slices of the sum, the sum whole (their own
// bytes in rank order, then what they added, one after another). Meanwhile it waits for what is missing (Node::wait_for),
// looked at again each time what came is handled: what was given the compute side, put together or summed is not
// waited for any more (StepComputation::missing), and a wait left as it was would have what came after it from its
// sender (PullTiming::sender_passed) pull it.
// The compute side adding the partial sums whole goes on with the sum it makes: nothing is given it then, a sum that
// came meanwhile neither. Adding this node's rank's slice of them, it gives that slice of the sum back and waits for the
// sum: the other slices of the sum are waited for meanwhile. The head's: the step's token, once this node has it (from a
// client, or a node of the last stage that did the step), stands for its sum, the best of every shard's rows; its logit
// is of no use and goes as 0. The nodes of the last stage that have the token run the step without the head (advance):
// their partial sums never come. The sum here, from a node that has it or of the token: the compute side goes on with
// it (summed). The plan stays as it is until the all-reduce has its sum (summed, reduce_segment's last).
size_t Computing::reduce_begin(StepRequest &c)
{
	const AllreducePlan &p = c.computing.plan();
	const uint32_t j = (uint32_t)c.computing.allreduce();
	const int32_t i = c.computing.step();
	const bool adding = c.computing.adding() == (int)j;
	if (adding && p.segments.back().adds())
		return NO_SEGMENT;
	if (const int32_t tok = c.values.token_of(i); p.token && tok != NO_TOKEN && !p.segments.back().made(c.values)) {
		Value v;
		v.data = best_bytes(BestToken{ tok, 0.0f });
		v.pos = c.computing.pos();
		v.T = c.computing.T();
		c.values.keep(*p.segments.back().out, std::move(v));
	}
	const size_t at = p.first_not_made(c.values);
	if (at == p.segments.size()) {
		const ValueName sum = *p.segments.back().out;	// (summed ends the plan)
		summed(c, j, sum);
		cmp.allreduce_in(c.id, c.state.version(), i, j, AllreduceInput::of_sum(std::vector<char>(c.values.at(sum).data)));
		return NO_SEGMENT;
	}
	return at;
}

// Segment `at` of the all-reduce being computed, its inputs all here (gathered): the bests put together here, kept (the
// core pushes them, and the next segment follows); the partial sums or their slices given to the compute side to add
// (the segments after it waited for meanwhile: Node::gather); the slices of the sum joined, the sum given to it
std::optional<ValueName> Computing::reduce_segment(StepRequest &c, size_t at)
{
	const AllreducePlan &p = c.computing.plan();
	if (at >= p.segments.size())
		return std::nullopt;
	const AllreduceSegment &s = p.segments[at];
	const uint32_t j = (uint32_t)c.computing.allreduce();
	const int32_t i = c.computing.step();
	const bool adding = c.computing.adding() == (int)j;
	if ((s.adds() && adding) || !gathered(c, s))	// being added: meanwhile what comes after it
		return std::nullopt;
	switch (s.how) {
	case AllreduceSegment::BESTS: {
		std::vector<char> d = c.computing.head_rows();
		for (const ValueName &n : s.in) {
			const std::vector<char> &b = c.values.at(n).data;
			d.insert(d.end(), b.begin(), b.end());
		}
		c.values.keep(*s.out, c.computing.value_made(std::move(d), node.now()));
		return *s.out;
	}
	case AllreduceSegment::ADD:
	case AllreduceSegment::ADD_SLICE: {
		std::vector<std::vector<char>> parts;
		for (size_t k = 0; k < s.in.size(); k++)
			if ((int)k == s.mine)
				parts.push_back(c.values.at(s.in[k]).data);
			else
				parts.push_back(c.values.take(s.in[k]).data);
		c.computing.adding_begins((int)j);
		cmp.allreduce_in(c.id, c.state.version(), i, j,
				 s.how == AllreduceSegment::ADD ? AllreduceInput::of_partials(std::move(parts))
								: AllreduceInput::of_slice((uint32_t)node.lay.rank(node.shard), std::move(parts)));
		return std::nullopt;
	}
	case AllreduceSegment::SLICES: {
		std::vector<const std::vector<char> *> slices;
		for (const ValueName &n : s.in)
			slices.push_back(&c.values.at(n).data);
		std::vector<char> whole = join_slices(slices, c.computing.own());
		summed_slices(c, j);
		cmp.allreduce_in(c.id, c.state.version(), i, j, AllreduceInput::of_sum(std::move(whole)));
		return std::nullopt;
	}
	}
	return std::nullopt;
}

// What the compute side added of an all-reduce of the step being computed: the output of the segment of its plan it was
// given (StepComputation::plan), of the shape of the all-reduce being computed (it answers before it goes on). The sum of the
// partial sums whole, of an all-reduce at or after the first without its sum, ends the all-reduce, kept in their place
// (summed): the compute side goes on with it itself. This node's rank's slice of the sum, of the all-reduce being
// computed, is kept (given part of it by another node of its shard: made here whole) and pushed to the stage, and the
// gathering goes on.
Computing::Summed Computing::sum_out(StepRequest &c, uint32_t allreduce, std::vector<char> &&s)
{
	const uint64_t now = node.now();
	const int32_t step = c.computing.step();
	const bool sliced = c.computing.sliced();
	if (sliced ? (int)allreduce != c.computing.allreduce() : (int)allreduce < c.computing.allreduces_done())
		return Summed{};
	c.computing.added((int)allreduce);
	const ValueName n{ V_SUM, (uint8_t)allreduce, node.lay.stage(node.shard), step, (uint8_t)(sliced ? node.lay.rank(node.shard) + 1 : 0) };
	if (!sliced) {
		Value v;
		v.data = std::move(s);
		v.pos = c.computing.pos();
		v.T = c.computing.T();
		c.values.try_keep(n, std::move(v));	// one that came meanwhile stays
		summed(c, allreduce, n);
		return Summed{};
	}
	c.values.drop_coming(n);
	Value v;
	v.data = std::move(s);
	v.pos = c.computing.pos();
	v.T = c.computing.T();
	v.mine = true;
	v.born = now;
	Summed out;
	out.gathered = true;
	if (const auto [kept, fresh] = c.values.try_keep(n, std::move(v)); fresh)
		out.push = n;
	return out;
}

// The all-reduce has its sum, kept: the others' partial sums of it go, the step goes on. This node's own stays
// until it has the sum of its next all-reduce: the nodes it went to pull the pieces of it they lost from this
// node (the pieces came from it), and are given those pieces, not the sum whole (PullServing::pull_msg).
void Computing::summed(StepRequest &c, uint32_t allreduce, const ValueName &sum)
{
	const uint64_t now = node.now();
	c.values.made_here(sum, now);	// this node's partial sum of it is computed now
	// to whom that was pushed (late): the sum stands for it
	c.values.carry_pushes(sum, ValueName{ V_PARTIAL, (uint8_t)allreduce, node.shard, c.computing.step() });
	gone_partials(c, allreduce);
}

// The all-reduce has its sum: the others' partial sums of it (or their slices) go, and what was coming of it, the
// step goes on. This node's own stays until it has the sum of its next all-reduce (its slices too); its partial sum
// of the head, on a stage before the last, until trimmed (made of no step of its own).
void Computing::gone_partials(StepRequest &c, uint32_t allreduce)
{
	const int32_t i = c.computing.step();
	c.values.allreduce_done(i, allreduce, node.shard, node.lay.last_stage(node.shard));
	c.computing.allreduce_done((int)allreduce, c.values);
	counts.allreduce_sums++;
	log.transition("MakeSum", c.id, c.attempt, "step=%d allreduce=%u stage=%d", i, allreduce, node.lay.stage(node.shard));
}

// The all-reduce in slices has its sum: each slice of it stands for this node's slice of its partial sum (it is
// given when a node pulls that: to whom that was pushed, to the late, the slice stands for it too), and for the others'
// slices of its rank.
void Computing::summed_slices(StepRequest &c, uint32_t allreduce)
{
	const uint64_t now = node.now();
	const int g = node.lay.stage(node.shard);
	for (int s = 0; s < node.lay.P; s++) {
		const ValueName sum{ V_SUM, (uint8_t)allreduce, g, c.computing.step(), (uint8_t)(s + 1) };
		c.values.made_here(sum, now);
		if (s != node.lay.rank(node.shard))
			c.values.carry_pushes(sum, ValueName{ V_PARTIAL, (uint8_t)allreduce, node.shard, c.computing.step(), (uint8_t)(s + 1) });
	}
	gone_partials(c, allreduce);
}

// The last stage's input to the head of the step being computed (its last position, mixed and normed), before the
// head's all-reduce: kept as what the last stage hands on, to be pushed to the nodes of the stages whose partner this
// shard is, which compute their rows of the head of it (head_made). With one stage no other node takes it.
std::optional<ValueName> Computing::hidden_out(StepRequest &c, int32_t step, std::vector<char> &&hidden)
{
	if (node.lay.G < 2 || !node.lay.last_stage(node.shard))
		return std::nullopt;
	const ValueName n{ V_HIDDEN, 0, node.lay.G - 1, step };
	if (c.values.has(n))
		return std::nullopt;
	c.values.keep(n, c.computing.value_handed_on(hidden, c.shape, node.now()));
	return n;
}

// On a node of a stage before the last, the head's input of a step that came, of which its rows are not computed yet
// (takes_head_input): to the compute side, one at a time, the earliest first. Of no state: whatever this node holds
// of the request
void Computing::head_next(StepRequest &c)
{
	if (!node.ready || node.shard < 0 || node.lay.last_stage(node.shard) || c.head.step() != NO_STATE)
		return;
	while (const ValueName *e = c.values.first_hidden(node.lay.G - 1)) {	// by step, the earliest first
		const ValueName n = *e;
		const Value &v = c.values.at(n);
		const size_t head = 8 + (size_t)std::max(v.T, 0) * 4;
		if (v.data.size() < head) {	// logged once: it goes, to be pulled again
			log.logf("WRONG: request %u step %d: the head's input of %zu bytes, %d tokens", c.id, n.step, v.data.size(), v.T);
			c.values.drop(n);
			continue;
		}
		c.head.begin(n.step);
		cmp.head(c.id, c.head.step(), std::vector<char>(v.data.begin() + (long)head, v.data.end()));
		return;
	}
}

// the compute side's best token of this shard's rows of the head, of the head's input of step `step`: kept as this
// node's partial sum of the head's all-reduce (made here: Keep), to be pushed to its stage's partner, the nodes promised
// told
std::optional<ValueName> Computing::head_made(StepRequest &c, int32_t step, std::vector<char> &&best)
{
	const uint64_t now = node.now();
	c.head.ends();
	const ValueName e{ V_HIDDEN, 0, node.lay.G - 1, step }, n{ V_PARTIAL, HEAD_ALLREDUCE, node.shard, step };
	const Value *in = c.values.of(e);
	if (best.size() == 8 && !c.values.has(n)) {
		Value v;
		v.data = std::move(best);
		if (in) {
			v.pos = in->pos;
			v.T = in->T;
		}
		v.final = true;
		v.mine = true;
		v.born = now;
		counts.head_rows_computed++;
		c.values.keep(n, std::move(v));
		log.transition("MakePart", c.id, c.attempt, "step=%d allreduce=%d shard=%d", step, HEAD_ALLREDUCE, node.shard);
		return n;
	}
	if (best.size() != 8)
		log.logf("WRONG: request %u step %d: the head's best of %zu bytes", c.id, step, best.size());
	return std::nullopt;
}

// the head's input of step `step` used (its rows' best made, or not taken): it goes, and the next is given
void Computing::head_input_used(StepRequest &c, int32_t step)
{
	c.values.drop(ValueName{ V_HIDDEN, 0, node.lay.G - 1, step });
	head_next(c);
}

void Computing::done(StepRequest &c, int32_t step)
{
	c.computing.ends(c.values);
	c.state.step_done(step, c.computing.pos() + c.computing.T());
	log.transition("Finish", c.id, c.attempt, "step=%d", step);
}

// what this stage hands on of step `step`: the same bits on every shard of it
ValueName Computing::handed_on(StepRequest &c, int32_t step, const std::vector<char> &hidden)
{
	const ValueName n{ V_HIDDEN, 0, node.lay.stage(node.shard), step };
	c.values.keep(n, c.computing.value_handed_on(hidden, c.shape, node.now()));
	return n;
}

}	// namespace protocol
