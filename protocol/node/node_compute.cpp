// Computing (node.h; Compute): a node that is ready, holds a request's state after step i - 1 and has step i's input computes step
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
#include "protocol/node/node.h"

#include <algorithm>
#include <cstdio>

using namespace base;

namespace protocol {

// The prompt's steps and the last step are part of the request: the same for every node and for the
// whole request. A node learns them once, from the request or from a node that knows them (in
// a value handed on, in a snapshot). A sender that does not know them takes nothing away, and two
// who know must agree.
void Node::shape_in(NodeRequest &c, int32_t M, int32_t last)
{
	if (c.shape.shape_in(M, last) == RequestShape::Fit::WRONG)
		log.logf("WRONG: request %u: %d steps of prompt and last step %d, had %d and %d", c.id, M, last, c.shape.M(), c.shape.last());
}

void Node::request_in(NodeRequest &c, const Msg &m)
{
	Request r;
	if (!unpack_request(m.data, r) || r.n_gen < 1 || r.prompt.empty())
		return;
	const size_t prompt = r.prompt.size();
	const int n_gen = r.n_gen;
	const RequestShape::Taken t = c.shape.take(std::move(r), set.n_ctx);
	if (!t.fits) {
		if (t.first_too_long)
			log.logf("request %u: %zu prompt tokens and %d to generate do not fit in %d positions: not taken", c.id, prompt,
			     n_gen, set.n_ctx);
		return;
	}
	if (t.fit == RequestShape::Fit::WRONG)
		log.logf("WRONG: request %u: %d steps of prompt and last step %d, had %d and %d", c.id, t.M, t.last, c.shape.M(), c.shape.last());
	for (size_t i = 0; i < t.tokens.size(); i++)
		set_token(c, c.shape.M() - 1 + (int32_t)i, t.tokens[i], 0, false);
	advance(c);
}

// The head's input of step i, on a node of a stage before the last: taken while its rows of it are to be computed, of no
// state (NodeRequest::takes_head_input)
bool Node::takes_head_input(const NodeRequest &c, int32_t i) const
{
	return c.takes_head_input(i, membership_.facts());
}

// the values this request waits for now
std::vector<ValueName> Node::wanted(const NodeRequest &c) const
{
	return c.wanted(membership_.facts());
}

// The compute side's state of the request goes, and the step or the head's rows it computes with it: a new version of
// the state (what the compute side says of an older one is not taken: of_state), which holds nothing
void Node::state_forgotten(NodeRequest &c)
{
	if (c.state.held() || c.computing.on() || c.head.step() != NO_STATE)
		cmp.forget(c.id);
	c.head.ends();
	c.state.forget();
	c.computing.ends(c.kept);
	log.tracef("state req=%u why=forgotten version=%u", c.id, c.state.version());
}

// A whole state, after step `step`, takes the place of the compute side's (state transfer, a checkpoint: take_state): a
// new version, held at that step
void Node::state_taken(NodeRequest &c, int32_t step, int32_t n_past)
{
	state_forgotten(c);
	c.state.taken(step, n_past);
	log.tracef("state req=%u why=taken step=%d n_past=%d", c.id, step, n_past);
}

// how far the last stage is in this attempt: the tokens it made, or its nodes' own records
int32_t Node::top(const NodeRequest &c) const
{
	return c.top();
}

void Node::advance(NodeRequest &c)
{
	if (!membership_.ready() || !c.state.held() || c.state.snapshot_pending())
		return;
	if (c.computing.on()) {
		gather(c);
		return;
	}
	// Get: its own checkpoint farther on, where the hold rule says it catches up to (conclude_recovery), between two
	// steps: read before another step is computed, and taken when read (checkpoint_read_done); unread, the node goes on
	// from the state it has
	if (const StateSource &b = c.recovery.state_source(); b.kind == StateSource::OWN_CHECKPOINT && b.step > c.state.done()) {
		checkpoints_.read_to_start(c.id, membership_.shard(), b.step);
		return;
	}
	const int g = lay.stage(membership_.shard());
	const int32_t i = c.state.done() + 1;
	StepJob j;
	if (g == 0 ? !job_from_tokens(c, i, j) : !job_from_input(c, g, i, j))
		return;
	j.req_id = c.id;
	j.state_version = c.state.version();
	j.step = i;
	c.state.step_begins(i);	// caught up, if it was catching up and its input was not pulled whole
	c.computing.begin(j, c.kept);
	cmp.compute(std::move(j));
}

// Whether this node may work on step i now, by the hold rule (hold_rule.h) on what its evidence says: on the way to a
// step its shard must make, or catching up to its shard's front (StepTowardMustMakeOrFront), and no shard must start
// over first (NoShardMustStartOver). Asked once the step's input is here.
bool Node::step_allowed(const NodeRequest &c, int32_t i) const
{
	const Evidence ev = build_evidence(c);
	const Need need(ev);
	return protocol::step_toward_must_make_or_front(ev, need, i) && no_shard_must_start_over(ev, need);
}

// Step i at the first stage, as its job j: a chunk of the prompt (while the steps in flight allow, and the request is
// admitted to its prompt: prompts_at_once), or the token generated last, when the hold rule lets it (step_allowed).
// False: not now
bool Node::job_from_tokens(NodeRequest &c, int32_t i, StepJob &j)
{
	if (!c.shape.has_request() || i > c.shape.last())
		return false;
	const bool chunk = i < c.shape.M();
	if (i > top(c) + StepComputation::in_flight_at(i, c.shape.M(), set, lay.G))	// the steps in flight
		return false;
	if (i == 0 && set.prompts_at_once > 0 && !admission_.admitted(c))	// prompts_at_once: requests in their prompt at once
		return false;
	if (!chunk && !c.computing.has_input(i, c.shape, c.kept, lay, membership_.shard())) {
		wait_for(c);
		return false;
	}
	if (!step_allowed(c, i))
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
		counts_.chunks_ahead_most = std::max(counts_.chunks_ahead_most, i - top(c));
	} else
		j.tokens = { c.kept.token_of(i - 1) };
	return true;
}

// Step i at stage g after the first, as its job j: from its input, what stage g - 1 handed on (taken: the nodes that
// made it keep it), and the tokens of the prompt's next chunk if its input is here already, when the hold rule lets it
// (step_allowed). False: its input is not here, or not of this state (waited for), or not now
bool Node::job_from_input(NodeRequest &c, int g, int32_t i, StepJob &j)
{
	if (!c.computing.has_input(i, c.shape, c.kept, lay, membership_.shard())) {
		wait_for(c);
		return false;
	}
	if (!step_allowed(c, i))
		return false;
	const Value v = c.kept.take(ValueName{ V_HIDDEN, 0, g - 1, i });	// used: the nodes that made it keep it
	if (v.pos != c.state.n_past() || !hidden_of(v.data, v.T, j.tokens, &j.hidden)) {	// logged once: gone, to be pulled again
		log.logf("WRONG: request %u step %d: input at %d, the state at %d", c.id, i, v.pos, c.state.n_past());
		wait_for(c);
		return false;
	}
	j.pos = v.pos;
	j.T = v.T;
	// at the last stage, a step whose token this node has (computed again: in a recomputation, catching up) runs
	// without the head: its token is the one it has (done), and the head would wait for every shard's rows
	j.final = v.final && !(g == lay.G - 1 && c.kept.token_of(i) != NO_TOKEN);
	j.again = v.again;
	// a prompt's next chunk whose input is here already: its tokens (a stage with the PLE layer reads its rows ahead)
	if (i + 1 < c.shape.M()) {
		const Value *nx = c.kept.of(ValueName{ V_HIDDEN, 0, g - 1, i + 1 });
		if (nx && nx->T > 0)
			hidden_of(nx->data, nx->T, j.next, nullptr);
	}
	return true;
}

// The request the compute side gives back something of, when its state is still the one it was of: of this load,
// and this state of the request (nullptr: a shard left since, a state replaced)
NodeRequest *Node::of_state(uint32_t load_epoch, uint32_t req_id, uint32_t state_version)
{
	auto it = requests_.find(req_id);
	if (load_epoch != membership_.load_epoch() || it == requests_.end() || state_version != it->second.state.version())
		return nullptr;
	return &it->second;
}

// The request whose step the compute side gives back, when that step is the one this node computes now (nullptr:
// one given up besides)
NodeRequest *Node::computing_step(uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step)
{
	NodeRequest *c = of_state(load_epoch, req_id, state_version);
	return c && c->computing.computing(step) ? c : nullptr;
}

void Node::partial_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step,
		       uint32_t allreduce, std::vector<char> &&partial, size_t own)
{
	clock_.event_at(t);
	const uint64_t now = clock_.now();
	NodeRequest *cp = computing_step(load_epoch, req_id, state_version, step);
	if (!cp)
		return;
	NodeRequest &c = *cp;
	auto value = [&](std::vector<char> &&d) { return c.computing.value_made(std::move(d), now); };
	if (allreduce == HEAD_ALLREDUCE && !lay.head_served(membership_.shard()).empty())	// a partner's: its rows' best, its partial sum
		// once the shards' it is the partner of are here (gather)
		c.computing.head_partial_out((int)allreduce, std::move(partial), StepComputation::head_partial_bytes(membership_.shard(), lay), lay,
					     membership_.shard(), membership_.roles(), c.kept);
	else {
		const size_t o = std::min(own, partial.size());
		c.computing.allreduce_out((int)allreduce, partial.size(), o, allreduce_in_slices(lay, link, set, partial.size(), o), lay,
					  membership_.shard(), membership_.roles(), c.kept);
		if (!c.computing.sliced()) {
			const ValueName n{ V_PARTIAL, (uint8_t)allreduce, membership_.shard(), step };
			pushing_.made_value(c, n, c.kept.keep(n, value(std::move(partial))));
		} else {	// its slices of what is added, each a value (its own rank's after this node's own): kept, each
				// but its own rank's pushed to the shard of its rank
			const size_t added = partial.size() - o;
			for (int s = 0; s < lay.P; s++) {
				const ByteRange sl = slice_of(added, s, lay.P);
				std::vector<char> d(partial.begin(), partial.begin() + (long)(s == lay.rank(membership_.shard()) ? o : 0));
				d.insert(d.end(), partial.begin() + (long)(o + sl.at), partial.begin() + (long)(o + sl.at + sl.size));
				c.kept.keep(ValueName{ V_PARTIAL, (uint8_t)allreduce, membership_.shard(), step, (uint8_t)(s + 1) }, value(std::move(d)));
			}
			pushing_.push_slices(c, allreduce, step);
			for (int s = 0; s < lay.P; s++) {	// the nodes promised a slice (promise)
				const ValueName n{ V_PARTIAL, (uint8_t)allreduce, membership_.shard(), step, (uint8_t)(s + 1) };
				const Value &v = c.kept.at(n);
				pushing_.keep_promises(c, n, [&] { return pushing_.value_msg(c, n, v); }, v.data.size() <= (size_t)link.datagram_max,
					      [&](int x) { return pushing_.sent_there(v, x); });
			}
		}
	}
	gather(c);
}

// Segment s's inputs are all here, each of its size. What the compute side adds (partial sums, their slices) is looked
// at once all of it is here: one of another size is not of this all-reduce, and every one but this node's own goes,
// pulled again. What this node puts together (the bests, the slices of the sum), one by one in order: one of another
// size goes alone.
bool Node::gathered(NodeRequest &c, const AllreduceSegment &s)
{
	const uint32_t j = (uint32_t)c.computing.allreduce();
	const int32_t i = c.computing.step();
	if (!s.adds()) {
		for (size_t k = 0; k < s.in.size(); k++) {
			if (!s.kept_in(c.kept, k))
				return false;
			if (const size_t b = s.bytes_in(c.kept, k); b != s.bytes[k]) {
				if (s.how == AllreduceSegment::BESTS)
					log.logf("WRONG: request %u step %d: shard %d's best of the head of %zu bytes", c.id, i, s.in[k].at, b);
				else
					log.logf("WRONG: request %u step %d all-reduce %u: slice %d of the sum is %zu bytes", c.id, i, j, (int)k, b);
				c.kept.drop(s.in[k]);
				return false;
			}
		}
		return true;
	}
	if (!s.all_in(c.kept))
		return false;
	measure();
	for (size_t k = 0; k < s.in.size(); k++)
		if (s.bytes_in(c.kept, k) != s.bytes[k]) {
			log.logf("WRONG: request %u step %d all-reduce %u: %s do not add up", c.id, i, j,
			     s.how == AllreduceSegment::ADD ? "the partial sums" : "the slices of the partial sums");
			for (size_t o = 0; o < s.in.size(); o++)
				if ((int)o != s.mine)
					c.kept.drop(s.in[o]);
			return false;
		}
	return true;
}

// The all-reduce being computed, by its plan (StepComputation::plan), from the first segment not made. What the compute side adds
// is given it once all here (allreduce_in): this node's own kept (others may pull it), the others' given away; the
// compute side gives back what it added (sum_out). What this node puts together it puts together: a partner's partial
// sum of the head (its rows' best, then each of the shards' whose partner it is, in shard order: an 8-byte best each,
// all its own; the compute side takes the best of all), kept and pushed; the slices of the sum, the sum whole (their own
// bytes in rank order, then what they added, one after another). Meanwhile it waits for what is missing (wait_for),
// looked at again each time what came is handled: what was given the compute side, put together or summed is not
// waited for any more (StepComputation::missing), and a wait left as it was would have what came after it from its
// sender (Pulling::made_by_in) pull it.
// The compute side adding the partial sums whole goes on with the sum it makes: nothing is given it then, a sum that
// came meanwhile neither. Adding this node's rank's slice of them, it gives that slice of the sum back and waits for the
// sum: the other slices of the sum are waited for meanwhile. The head's: the step's token, once this node has it (from a
// client, or a node of the last stage that did the step), stands for its sum, the best of every shard's rows; its logit
// is of no use and goes as 0. The nodes of the last stage that have the token run the step without the head (advance):
// their partial sums never come. The sum here, from a node that has it or of the token: the compute side goes on with
// it (summed).
void Node::gather(NodeRequest &c)
{
	if (!c.computing.on() || c.computing.allreduce() < 0)
		return;
	reduce_gathered(c);
	wait_for(c);
}

// gather: the segments of the plan from the first not made, each whose inputs are all here (gathered) in turn
void Node::reduce_gathered(NodeRequest &c)
{
	// (the plan stays as it is until the all-reduce has its sum: summed, reduce_segment's last)
	const AllreducePlan &p = c.computing.plan();
	const uint32_t j = (uint32_t)c.computing.allreduce();
	const int32_t i = c.computing.step();
	const bool adding = c.computing.adding() == (int)j;
	if (adding && p.segments.back().adds())
		return;
	if (const int32_t tok = c.kept.token_of(i); p.token && tok != NO_TOKEN && !p.segments.back().made(c.kept)) {
		Value v;
		v.data = best_bytes(BestToken{ tok, 0.0f });
		v.pos = c.computing.pos();
		v.T = c.computing.T();
		c.kept.keep(*p.segments.back().out, std::move(v));
	}
	size_t at = p.first_not_made(c.kept);
	if (at == p.segments.size()) {
		const ValueName sum = *p.segments.back().out;	// (summed ends the plan)
		summed(c, j, sum);
		cmp.allreduce_in(c.id, c.state.version(), i, j, AllreduceInput::of_sum(std::vector<char>(c.kept.at(sum).data)));
		return;
	}
	for (; at < p.segments.size(); at++) {
		const AllreduceSegment &s = p.segments[at];
		if ((s.adds() && adding) || !gathered(c, s))	// being added: meanwhile what comes after it
			return;
		if (!reduce_segment(c, s))
			return;
	}
}

// Segment s of the all-reduce being computed, its inputs all here (gathered): the bests put together here, kept and
// pushed (true: the next segment follows); the partial sums or their slices given to the compute side to add (the
// segments after it waited for meanwhile: gather); the slices of the sum joined, the sum given to it
bool Node::reduce_segment(NodeRequest &c, const AllreduceSegment &s)
{
	const uint32_t j = (uint32_t)c.computing.allreduce();
	const int32_t i = c.computing.step();
	switch (s.how) {
	case AllreduceSegment::BESTS: {
		std::vector<char> d = c.computing.head_rows();
		for (const ValueName &n : s.in) {
			const std::vector<char> &b = c.kept.at(n).data;
			d.insert(d.end(), b.begin(), b.end());
		}
		pushing_.made_value(c, *s.out, c.kept.keep(*s.out, c.computing.value_made(std::move(d), clock_.now())));
		return true;
	}
	case AllreduceSegment::ADD:
	case AllreduceSegment::ADD_SLICE: {
		std::vector<std::vector<char>> parts;
		for (size_t k = 0; k < s.in.size(); k++)
			if ((int)k == s.mine)
				parts.push_back(c.kept.at(s.in[k]).data);
			else
				parts.push_back(c.kept.take(s.in[k]).data);
		c.computing.adding_begins((int)j);
		cmp.allreduce_in(c.id, c.state.version(), i, j,
				 s.how == AllreduceSegment::ADD ? AllreduceInput::of_partials(std::move(parts))
						      : AllreduceInput::of_slice((uint32_t)lay.rank(membership_.shard()), std::move(parts)));
		return false;
	}
	case AllreduceSegment::SLICES: {
		std::vector<const std::vector<char> *> slices;
		for (const ValueName &n : s.in)
			slices.push_back(&c.kept.at(n).data);
		std::vector<char> whole = join_slices(slices, c.computing.own());
		summed_slices(c, j);
		cmp.allreduce_in(c.id, c.state.version(), i, j, AllreduceInput::of_sum(std::move(whole)));
		return false;
	}
	}
	return true;
}

// What the compute side added of an all-reduce of the step being computed: the output of the segment of its plan it was
// given (StepComputation::plan), of the shape of the all-reduce being computed (it answers before it goes on). The sum of the
// partial sums whole, of an all-reduce at or after the first without its sum, ends the all-reduce, kept in their place
// (summed): the compute side goes on with it itself. This node's rank's slice of the sum, of the all-reduce being
// computed, is kept (given part of it by another node of its shard: made here whole) and pushed to the stage, and the
// gathering goes on.
void Node::sum_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step,
		   uint32_t allreduce, std::vector<char> &&s)
{
	clock_.event_at(t);
	const uint64_t now = clock_.now();
	NodeRequest *cp = computing_step(load_epoch, req_id, state_version, step);
	if (!cp || s.empty())
		return;
	NodeRequest &c = *cp;
	const bool sliced = c.computing.sliced();
	if (sliced ? (int)allreduce != c.computing.allreduce() : (int)allreduce < c.computing.allreduces_done())
		return;
	c.computing.added((int)allreduce);
	const ValueName n{ V_SUM, (uint8_t)allreduce, lay.stage(membership_.shard()), step, (uint8_t)(sliced ? lay.rank(membership_.shard()) + 1 : 0) };
	if (!sliced) {
		Value v;
		v.data = std::move(s);
		v.pos = c.computing.pos();
		v.T = c.computing.T();
		c.kept.try_keep(n, std::move(v));	// one that came meanwhile stays
		summed(c, allreduce, n);
		return;
	}
	c.incoming.drop(n);
	Value v;
	v.data = std::move(s);
	v.pos = c.computing.pos();
	v.T = c.computing.T();
	v.mine = true;
	v.born = now;
	if (const auto [kept, fresh] = c.kept.try_keep(n, std::move(v)); fresh)
		pushing_.push(c, n, kept);
	gather(c);
}

// The all-reduce has its sum, kept: the others' partial sums of it go, the step goes on. This node's own stays
// until it has the sum of its next all-reduce: the nodes it went to pull the pieces of it they lost from this
// node (the pieces came from it), and are given those pieces, not the sum whole (pull_msg).
void Node::summed(NodeRequest &c, uint32_t allreduce, const ValueName &sum)
{
	const uint64_t now = clock_.now();
	c.kept.made_here(sum, now);	// this node's partial sum of it is computed now
	// to whom that was pushed (late): the sum stands for it
	c.kept.carry_pushes(sum, ValueName{ V_PARTIAL, (uint8_t)allreduce, membership_.shard(), c.computing.step() });
	gone_partials(c, allreduce);
}

// The all-reduce has its sum: the others' partial sums of it (or their slices) go, and what was coming of it, the
// step goes on. This node's own stays until it has the sum of its next all-reduce (its slices too); its partial sum
// of the head, on a stage before the last, until the drop rule drops it (settle; made of no step of its own).
void Node::gone_partials(NodeRequest &c, uint32_t allreduce)
{
	const int32_t i = c.computing.step();
	c.kept.allreduce_done(i, allreduce, membership_.shard(), lay.last_stage(membership_.shard()));
	c.incoming.allreduce_done(i, allreduce);
	c.computing.allreduce_done((int)allreduce, c.kept);
	counts_.allreduce_sums++;
}

// The all-reduce in slices has its sum: each slice of it stands for this node's slice of its partial sum (it is
// given when a node pulls that: to whom that was pushed, to the late, the slice stands for it too), and for the others'
// slices of its rank.
void Node::summed_slices(NodeRequest &c, uint32_t allreduce)
{
	const uint64_t now = clock_.now();
	const int g = lay.stage(membership_.shard());
	for (int s = 0; s < lay.P; s++) {
		const ValueName sum{ V_SUM, (uint8_t)allreduce, g, c.computing.step(), (uint8_t)(s + 1) };
		c.kept.made_here(sum, now);
		if (s != lay.rank(membership_.shard()))
			c.kept.carry_pushes(sum, ValueName{ V_PARTIAL, (uint8_t)allreduce, membership_.shard(), c.computing.step(), (uint8_t)(s + 1) });
	}
	gone_partials(c, allreduce);
}

// The last stage's input to the head of the step being computed (its last position, mixed and normed), before the
// head's all-reduce: kept as what the last stage hands on, and pushed to the nodes of the stages whose partner this
// shard is, which compute their rows of the head of it (head_made). With one stage no other node takes it.
void Node::hidden_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step,
		      std::vector<char> &&hidden)
{
	clock_.event_at(t);
	const uint64_t now = clock_.now();
	NodeRequest *cp = computing_step(load_epoch, req_id, state_version, step);
	if (!cp || lay.G < 2 || !lay.last_stage(membership_.shard()))
		return;
	NodeRequest &c = *cp;
	const ValueName n{ V_HIDDEN, 0, lay.G - 1, step };
	if (!c.kept.has(n))
		pushing_.made_value(c, n, c.kept.keep(n, c.computing.value_handed_on(hidden, c.shape, now)));
}

// On a node of a stage before the last, the head's input of a step that came, of which its rows are not computed yet
// (takes_head_input): to the compute side, one at a time, the earliest first. Of no state: whatever this node holds
// of the request
void Node::head_next(NodeRequest &c)
{
	if (!membership_.ready() || membership_.shard() < 0 || lay.last_stage(membership_.shard()) || c.head.step() != NO_STATE)
		return;
	while (const ValueName *e = c.kept.first_hidden(lay.G - 1)) {	// by step, the earliest first
		const ValueName n = *e;
		const Value &v = c.kept.at(n);
		const size_t head = 8 + (size_t)std::max(v.T, 0) * 4;
		if (v.data.size() < head) {	// logged once: it goes, to be pulled again
			log.logf("WRONG: request %u step %d: the head's input of %zu bytes, %d tokens", c.id, n.step, v.data.size(), v.T);
			c.kept.drop(n);
			continue;
		}
		c.head.begin(n.step);
		cmp.head(c.id, c.head.step(), std::vector<char>(v.data.begin() + (long)head, v.data.end()));
		return;
	}
}

// the compute side's best token of this shard's rows of the head, of the head's input of step `step`: kept as this
// node's partial sum of the head's all-reduce (made here: Keep), pushed to its stage's partner, the nodes promised told
void Node::head_made(uint64_t t, uint32_t load_epoch, uint32_t req_id, int32_t step, std::vector<char> &&best)
{
	clock_.event_at(t);
	const uint64_t now = clock_.now();
	auto it = requests_.find(req_id);
	if (load_epoch != membership_.load_epoch() || it == requests_.end() || it->second.head.step() != step)
		return;
	NodeRequest &c = it->second;
	c.head.ends();
	const ValueName e{ V_HIDDEN, 0, lay.G - 1, step }, n{ V_PARTIAL, HEAD_ALLREDUCE, membership_.shard(), step };
	const Value *in = c.kept.of(e);
	if (best.size() == 8 && !c.kept.has(n)) {
		Value v;
		v.data = std::move(best);
		if (in) {
			v.pos = in->pos;
			v.T = in->T;
		}
		v.final = true;
		v.mine = true;
		v.born = now;
		counts_.head_rows_computed++;
		pushing_.made_value(c, n, c.kept.keep(n, std::move(v)));
	} else if (best.size() != 8)
		log.logf("WRONG: request %u step %d: the head's best of %zu bytes", c.id, step, best.size());
	c.kept.drop(e);
	head_next(c);
	wait_for(c);
}

void Node::done(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, StepResult &&d)
{
	clock_.event_at(t);
	const uint64_t now = clock_.now();
	NodeRequest *cp = computing_step(load_epoch, req_id, state_version, step);
	if (!cp)
		return;
	NodeRequest &c = *cp;
	c.computing.ends(c.kept);
	c.state.step_done(step, c.computing.pos() + c.computing.T());
	log.tracef("state req=%u why=step-done step=%d attempt=%llu", c.id, step, (unsigned long long)c.attempt);
	wait_ends(c);
	const int g = lay.stage(membership_.shard());
	if (g < lay.G - 1) {		// what this stage hands on: the same bits on every shard of it
		const ValueName n{ V_HIDDEN, 0, g, step };
		pushing_.made_value(c, n, c.kept.keep(n, c.computing.value_handed_on(d.hidden, c.shape, now)));
	} else		// the last stage: the step's token (a prompt's chunk before its last gives none; a step run without the
			// head, its token known, the one it has)
		set_token(c, step, d.has_token ? d.token : c.kept.token_of(step), c.attempt, true);
	measure();
	drop_unneeded_values(c);
	conclude_recovery(c);
	if (!snapshot_after(c, step))	// a checkpoint, a state asked for while the step ran: after the snapshot
		advance(c);
}

// the compute side could not keep the state (a blob that is not one of its shard, a step that
// failed): as if it had none
void Node::lost(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version)
{
	clock_.event_at(t);
	NodeRequest *c = of_state(load_epoch, req_id, state_version);
	if (!c)
		return;
	log.logf("request %u: the compute side lost its state at step %d", req_id, c->state.done());
	drop_state(*c);
}

std::string Node::describe_wait(const NodeRequest &c) const
{
	std::string w;
	for (const ValueName &b : c.wait.values()) {
		char one[64];
		if (b.slice)	// a slice: its number after the all-reduce's
			snprintf(one, sizeof(one), " %d.%d:%d@%d/%d[", b.kind, b.allreduce, b.slice - 1, b.at, b.step);
		else
			snprintf(one, sizeof(one), " %d.%d@%d/%d[", b.kind, b.allreduce, b.at, b.step);
		w += one;
		if (const MissingValue *no = c.wait.missing(b))
			for (const auto &[x, a] : no->answers)
				w += std::to_string(x) + ":" + std::to_string((int)a) + " ";
		w += "]";
		if (w.size() > 300) {
			w += " ...";
			break;
		}
	}
	char buf[512];
	snprintf(buf, sizeof(buf), "attempt %llu step %d%s (%s%s%s, all-reduce %d, last stage at %d, waits for%s)",
		 (unsigned long long)attempt_count(c.attempt), c.state.done(), c.state.held() ? "" : " (no state)",
		 c.computing.on() ? "computing" : "between steps", c.wait.wide() ? ", pulling from everyone" : "", c.wait.stuck() ? ", at a dead end" : "",
		 c.computing.allreduce(), top(c), w.c_str());
	return buf;
}

// prompts_at_once: a request given back to make room for an earlier one waiting (PromptAdmission::to_give_back). It
// starts again from the empty state, so nothing but the work done goes.
void Node::give_back()
{
	const std::optional<PromptAdmission::GiveBack> g = admission_.to_give_back();
	if (!g)
		return;
	log.logf("gives back request %u for %u (M46)", g->back, g->first);
	NodeRequest &back = requests_.at(g->back);
	drop_state(back);
	back.state.hold_empty();	// the empty state: a prompt is never started from a checkpoint
}

// This node begins to catch up (it took a state): its neighbours are told its record at once, so that another node
// of its shard pushes in its place. Only after a fault: a node that keeps its state never begins to.
void Node::lag_begins(NodeRequest &c)
{
	if (!c.state.catch_up_begins())
		return;
	counts_.catch_ups++;
	own_record_.tell(REC_PERIODIC, directory_.neighbours(membership_.shard()));
}

// What it waits for, looked at whenever that may have changed: the wait counts from when it began (ValueWait::wait_for;
// the nodes asked are as not asked: AskedPeers::wait_changed), and what the evidence in hand shows lost of a wait that
// begins is pulled now (Pulling::pull_lost: a node catching up waits for values their pushers passed long ago). Values
// known to be made of which nothing came are asked about as soon as nothing more comes on the link (ask): waiting for
// their pushes is waiting for nothing.
void Node::wait_for(NodeRequest &c)
{
	const uint64_t now = clock_.now();
	if (c.wait.wait_for(wanted(c), now, set, c.incoming)) {
		c.asked.wait_changed();
		pulling_.pull_lost(c);
	}
	if (!c.wait.values().empty() && !c.wait.asked_made() && pulling_.all_made(c))
		pulling_.ask(c);
}

}	// namespace protocol
