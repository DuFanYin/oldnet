// A step of a lane's run (protocol/serving/run.h): begun once it holds what the step begins with, stopped at each
// all-reduce until its parts or its sum are here, and the compute side's answers.
#include "protocol/serving/run.h"

#include <algorithm>
#include <format>

#include "protocol/base/formats.h"
#include "protocol/base/reduce.h"

namespace protocol {

// ---- a step

bool Lane::has_input(int32_t i, const Recipe &r, StepJob &job) const
{
	const RequestSteps &steps = head()->steps;
	const int g = stage();
	job.run = run->id;
	job.kv_cache_version = run->kv.version;
	job.step = i;
	job.pos = steps.pos(i);
	job.T = steps.T(i);
	job.final = steps.final(i);
	if (g == 0) {
		job.tokens = step_tokens(i);
		if ((int)job.tokens.size() != job.T)
			return false;
	} else {
		const std::vector<char> *h = held(*r.input);
		if (!h)
			return false;
		Handed in;
		if (!decode_handed(*h, in) || (int)in.tokens.size() != job.T)
			return false;
		job.tokens = std::move(in.tokens);
		job.hidden.assign(in.hidden.begin(), in.hidden.end());
	}
	if (r.rows) {
		const std::vector<char> *rows = held(*r.rows);
		if (!rows)
			return false;
		job.rows = *rows;
	}
	// Hints about the next step, for the compute side. again: it has as many tokens, so what is built for this step
	// serves that one too. next: the tokens of the prompt's next chunk, if the node has them (stage 0 has the
	// request; a later stage once it holds the previous stage's output for it), so that the table rows it reads are
	// read ahead.
	if (i + 1 < steps.L()) {
		job.again = steps.T(i + 1) == job.T;
		if (i + 1 < steps.M() && env.layout.reads_tables(g) && !r.rows) {
			if (g == 0)
				job.next = step_tokens(i + 1);
			else if (const std::vector<char> *h = held(handed_name(run->id.request, g - 1, i + 1)))
				if (Handed next; decode_handed(*h, next) && (int)next.tokens.size() == steps.T(i + 1))
					job.next = std::move(next.tokens);
		}
	}
	return true;
}

// Begins its next step once it holds the step's input (spec: TakeInput). rows_lacked: set to the step's rows when the
// step must take them and does not hold them (the compute side reads none itself: its weights were loaded with no
// tables in its storage). Where they come from is not the run's to say: tables that came into the storage since are
// read there.
bool Lane::compute_step(std::optional<Name> &rows_lacked)
{
	KvCache &kv = run->kv;
	if (kv.step || res.loaded != res.shard || res.loading >= 0)
		return false;
	const int32_t i = kv.cache + 1;
	if (i >= head()->steps.L())
		return false;
	StepJob job;
	const Recipe &r = recipe(i);
	if (!has_input(i, r, job)) {
		if (r.rows && !held(*r.rows))
			rows_lacked = r.rows;
		return false;
	}
	// its storage is behind: the step begins once fewer than steps_unwritten_most of the steps before it wait to be
	// written
	if (steps_unwritten(i) >= steps_unwritten_most) {
		if (kv.held_back != i)
			steps_held_back++;
		kv.held_back = i;
		return false;
	}
	kv.held_back = NONE;
	kv.step.emplace();
	kv.step->i = i;
	kv.step->recipe = std::move(run->recipes.extract(i).mapped());
	cmp.compute(std::move(job));
	return true;
}

// Resumes the step at the all-reduce it waits at: with its sum if held, else with every shard's part (at the head's its
// own part is made first: its argmax, then those of the shards it gathers for). In slices: with the sum joined from its
// slices, else slice r of every shard's part (r: its rank), for which the compute side gives back slice r of the sum.
//
// The scan for what it still lacks goes on from the first value it lacked when it last looked (Step::held,
// held_slices). That is sound because what a step takes stays held for as long as the step needs it (Graph::kept); so
// each call costs only what arrived.
bool Lane::resume_step()
{
	KvCache &kv = run->kv;
	if (!kv.step || kv.step->running || kv.step->waiting < 0)
		return false;
	Step &s = *kv.step;
	const uint8_t j = (uint8_t)s.waiting;
	const Recipe &r = s.recipe;
	const auto at = std::find_if(r.rounds.begin(), r.rounds.end(), [&](const Round &x) { return x.round == j; });
	if (at == r.rounds.end())
		return false;
	const Round &a = *at;
	if (const std::vector<char> *b = held(a.sum)) {
		s.running = true;
		s.waiting = -1;
		cmp.allreduce_in(run->id.no, kv.version, s.i, j, AllreduceInput::of_sum(std::vector<char>(*b)));
		return true;
	}
	if (a.sliced)
		return resume_sliced(a);
	if (j == head_round) {
		if (!held(part_name(request, res.shard, j, s.i))) {
			for (; s.held < a.gathered.size(); s.held++)
				if (!held(a.gathered[s.held]))
					return false;
			std::vector<char> mine = s.head_own;
			for (const Name &p : a.gathered)
				mine.insert(mine.end(), held(p)->begin(), held(p)->end());
			run->values.put(part_name(request, res.shard, j, s.i), std::move(mine), Values::Kept::step);
			s.held = 0;
		}
	}
	for (; s.held < a.parts.size(); s.held++)
		if (!held(a.parts[s.held]))
			return false;
	std::vector<std::vector<char>> parts;
	for (const Name &p : a.parts)
		parts.push_back(*held(p));
	s.running = true;
	s.waiting = -1;
	cmp.allreduce_in(run->id.no, kv.version, s.i, j, AllreduceInput::of_partials(std::move(parts)));
	return true;
}

// ---- the compute side's answers

void Lane::partial_out(int32_t step, uint32_t j, std::vector<char> &&partial)
{
	Step &s = *run->kv.step;
	if (j == handoff_round && stage() > 0 && partial.empty()) {	// the step waits for the stage before's handoff
		s.waits_at((int)j);
	} else if (j == handoff_round) {				// its own part of the handoff: the step goes on
		put(part_name(request, res.shard, (uint8_t)j, step), std::move(partial));
	} else if (j == head_round) {
		s.head_own = std::move(partial);
		s.waits_at((int)j);
	} else {
		put(part_name(request, res.shard, (uint8_t)j, step), std::move(partial));
		s.waits_at((int)j);
	}
}

void Lane::sum_out(int32_t step, uint32_t j, std::vector<char> &&sum)
{
	const Name n = sum_name(request, env.graph.added_stage(stage(), (uint8_t)j), (uint8_t)j, step);
	// the sum's slice of its rank
	if (std::optional<Step> &s = run->kv.step; s && s->i == step && s->slicing == (int)j) {
		s->slicing = -1;
		put(slice_name(n, env.layout.rank(res.shard)), std::move(sum));
	} else
		put(n, std::move(sum));
}

void Lane::hidden_out(int32_t step, std::vector<char> &&hidden)
{
	std::vector<int32_t> tokens;
	if (stage() == 0)
		tokens = step_tokens(step);
	else if (const std::vector<char> *h = held(*recipe(step).input))
		if (Handed in; decode_handed(*h, in))
			tokens = std::move(in.tokens);
	put(handed_name(request, stage(), step), encode_handed(tokens, hidden));
}

void Lane::done(int32_t step, StepResult &&result)
{
	run->kv.cache = step;
	run->kv.step.reset();
	if (result.has_token && result.token != no_token)
		put(token_name(request, step), encode_token(result.token));
}

void Lane::kv_cache_lost()
{
	net.log(std::format("node {}: its KV cache of request {} is lost", env.id, request.str()));
	drop_kv_cache();
}


// ---- all-reduces in slices (Round::sliced): a node takes slice r of every shard's part (r: its rank) and makes slice
// r of the sum; the sum is the same as when the parts go whole (reduce.h)

// A slice it holds, or one cut from the whole it holds (Graph::cut).
std::optional<std::vector<char>> Lane::slice_held(const Name &n) const
{
	if (const std::vector<char> *b = held(n))
		return *b;
	const std::vector<char> *w = n.slice >= 0 ? held(unsliced(n)) : nullptr;
	return w ? env.graph.cut(n, *w) : std::nullopt;
}

// The sliced all-reduce the step waits at: once it holds every slice of the sum, it joins them into the sum; else it
// gives the compute side slice r of every shard's part, which gives back slice r of the sum (sum_out).
bool Lane::resume_sliced(const Round &a)
{
	Step &s = *run->kv.step;
	while ((int)s.held_slices < env.layout.P && held(slice_name(a.sum, (int)s.held_slices)))
		s.held_slices++;
	if ((int)s.held_slices == env.layout.P) {
		std::vector<const std::vector<char> *> slices;
		for (int k = 0; k < env.layout.P; k++)
			slices.push_back(held(slice_name(a.sum, k)));
		put(a.sum, join_slices(slices, round_bytes(a.stage, a.round, s.i).own));
		return true;
	}
	const int r = env.layout.rank(res.shard);
	if (s.slicing >= 0 || held(slice_name(a.sum, r)))
		return false;
	for (; s.held < a.parts.size(); s.held++)
		if (!slice_held(slice_name(a.parts[s.held], r)))
			return false;
	std::vector<std::vector<char>> parts;
	for (const Name &p : a.parts)
		parts.push_back(*slice_held(slice_name(p, r)));
	s.slicing = a.round;
	cmp.allreduce_in(run->id.no, run->kv.version, s.i, a.round, AllreduceInput::of_slice((uint32_t)r, std::move(parts)));
	return true;
}

}	// namespace protocol
