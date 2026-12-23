// A request's run on a node, in a lane (Node::Run): the values it holds, its KV cache, a step at a time, and the compute
// side's answers; as if the request were alone.
#include <algorithm>
#include <cstdlib>
#include <format>

#include "protocol/bytes.h"
#include "protocol/node.h"
#include "protocol/reduce.h"

namespace protocol {

// What the record says of its work in the lane: the attempt, its KV cache, the step it computes, and what it made with
// the KV caches it let go of. By these alone a step's value is held by the record (Graph::holds), and by the same it
// is kept (retain)
LaneRecord Node::work_record(const Lane &l) const
{
	LaneRecord r;
	const Work &w = l.run->work;
	r.attempt = w.attempt;
	r.cache = w.kv.cache;
	r.since = w.kv.since;
	for (const Made &m : w.made)
		if (m.upto > kept_after(l.told, l.terms.retention_steps))
			r.made.push_back(m);
	if (w.kv.step) {
		r.step = w.kv.step->i;
		r.round = w.kv.step->round;
		r.handed = w.kv.step->handed;
	}
	return r;
}

LaneRecord Node::make_record(const Lane &l) const
{
	if (!l.run)
		return {};
	LaneRecord r = work_record(l);
	r.tokens = l.run->tokens_to;
	r.prompt = l.run->req.has_value();
	told_stored(l, r);
	r.packed = packed(l);
	return r;
}

// a lane's next action, as if its request were alone; but a node the coordinator would have on another shard begins no
// step, so that the nodes of its shard come as far as it in every lane, and every lane lets it go at once (leave_ok)
bool Node::next_in(Lane &l)
{
	if (take_kv_cache(l))				// TakeStart, CatchUp
		return true;
	if (l.run->work.kv.cache == NONE)
		return false;
	if (give_sums(l))				// the all-reduce a step waits at
		return true;
	if (save(l))					// Save
		return true;
	return wished() == res.shard && compute_step(l);	// MakePart, Finish
}

// What a lane's run needs, in the order it asks for it, by the lane's own state and the process's (Wanted::Key says all
// of it that is read here and in routes)
std::vector<Node::Need> Node::needs(const Lane &l) const
{
	using Of = Need::Of;
	std::vector<Need> out;
	const Run &run = *l.run;
	const Work &work = run.work;
	const Told &told = l.told;
	auto group = [&](Of of) -> Need & {
		out.emplace_back().of = of;
		return out.back();
	};
	auto round = [&](int32_t i, const Round &a, HoldsUp holds_up) {
		Need &g = group(Of::round);
		g.step = i;
		g.round = a;
		g.holds_up = holds_up;
	};
	if (!run.req) {
		group(Of::request);
		return out;
	}
	group(Of::jobs);	// what it was asked to make: what it is made of
	group(Of::copies);	// the checkpoints of other shards it keeps (node_copies.cpp)
	if (!on_shard() || res.loaded != res.shard)
		return out;
	const int g = stage();
	group(Of::kv_cache);	// TakeStart, CatchUp
	if (work.kv.cache == NONE)
		return out;
	// the all-reduces of the step it computes (Graph::recipe), the one it waits at and those ahead of it: each part is
	// given once it is made, and the handoff of the stage before was on its way before the step began. The step is
	// stopped for the one it waits at; the others hold nothing up yet
	const int K = l.terms.retention_steps;
	if (work.kv.step && graph.takes_kept(res.shard, work.kv.step->i, told, K))
		for (const Round &a : work.kv.step->recipe.rounds)
			round(work.kv.step->i, a, work.kv.step->waiting == (int)a.round ? HoldsUp::stopped : HoldsUp::not_yet);
	// what its next steps take of the stage before: what each begins with, the handoff that stage ends it with, its
	// rows. With no step computed, it is stopped for what the next one begins with
	for (int32_t i = work.kv.cache + 1; i <= work.kv.cache + steps_asked_ahead && i < run.steps.L() && i <= told.watermark + l.terms.steps_in_flight; i++) {
		if (!graph.takes_kept(res.shard, i, told, K) || (work.kv.step && work.kv.step->i >= i))
			continue;
		const Recipe r = recipe(l, i);
		const HoldsUp begins = !work.kv.step && i == work.kv.cache + 1 ? HoldsUp::stopped : HoldsUp::not_yet;
		if (r.input) {
			Need &v = group(Of::value);
			v.name = *r.input;
			v.holds_up = begins;
		}
		for (const Round &a : r.rounds)
			if (a.stage != g)
				round(i, a, HoldsUp::not_yet);
		if (r.rows) {
			Need &v = group(Of::value);
			v.name = *r.rows;
			v.holds_up = begins;
		}
	}
	return out;
}

bool Node::follow(Lane &l)
{
	Work &work = l.run->work;
	if (work.attempt >= l.told.attempt)
		return false;
	cmp.drop_kv_cache(l.run->id.no);
	work = Work(l.told.attempt, ++version_counter);
	// each value after the start is made again, and what was coming of one is of it no more: a step's. The request,
	// its tokens and its snapshots are the same bytes in every attempt, and stay, whole or coming
	l.run->values.drop([](const Name &, const Values::Held &h) { return h.kept == Values::Kept::step; });
	l.run->in.comes_no_more([](const auto &kv) { return kv.first.kind != Kind::request && kv.first.kind != Kind::token && kv.first.kind != Kind::snapshot; });
	return true;
}

// Its KV cache goes (it leaves the shard, takes the coordinator's role, follows an attempt, or the compute side lost
// it). What it made with it stays (the spec's Assign leaves a node its values: ValuesFollowing), and from here its
// record tells it apart (LaneRecord::made): the latest first, those wholly out of the retention gone, made_most at most
void Node::drop_kv_cache(Lane &l)
{
	Work &work = l.run->work;
	if (work.kv.cache != NONE && work.kv.cache > work.kv.since) {
		const int32_t lo = kept_after(l.told, l.terms.retention_steps);
		std::erase_if(work.made, [&](const Made &m) { return m.upto <= lo; });
		made_then(work.made, Made{ res.shard, work.kv.since, work.kv.cache });
		if (work.made.size() > made_most)
			work.made.resize(made_most);
	}
	cmp.drop_kv_cache(l.run->id.no);
	work.kv = KvCache(++version_counter);
}

// ---- its values (Values: what it holds whole)

// the name a lane's run holds a value by: the request and a token, by the request and the step alone
Name Node::name_held(const Lane &l, const Name &n) const
{
	switch (n.kind) {
	case Kind::request: return request_name(l.told.request());
	case Kind::token: return token_name(l.told.request(), n.step);
	default: return n;
	}
}

const std::vector<char> *Node::held(const Lane &l, const Name &n) const
{
	return l.run ? l.run->holding(n).get(name_held(l, n)) : nullptr;
}

// ... and its bytes to give, shared with the pieces of it that wait for the link up (Values::share: none copied); of a
// slice it does not hold, cut of the whole it holds (slice_held)
Values::Bytes Node::to_give(const Lane &l, const Name &n) const
{
	if (!l.run)
		return nullptr;
	if (Values::Bytes b = l.run->holding(n).share(name_held(l, n)))
		return b;
	if (std::optional<std::vector<char>> cut = slice_held(l, n))
		return std::make_shared<const std::vector<char>>(std::move(*cut));
	return nullptr;
}

AllreduceBytes Node::round_bytes(const Lane &l, int sg, uint8_t j, int32_t i) const
{
	AllreduceBytes a;
	if (j == handoff_round)
		a = graph.shape(sg).handoff;
	else if (const std::vector<AllreduceBytes> &b = graph.shape(sg).allreduces; j < b.size())
		a = b[j];
	const size_t T = l.run && l.run->req && i < l.run->steps.L() ? (size_t)l.run->steps.T(i) : 0;
	return AllreduceBytes{ a.own * T, a.added * T };
}

Recipe Node::recipe(const Lane &l, int32_t i) const
{
	return graph.recipe(l.told.request(), l.run->steps, res.shard, id, res.as_loaded(), i);
}

// A value of the lane's request comes to be held: made, or taken of another whole. The request and a token are read
// as they come; a snapshot is the run's, kept while it is for something (snapshot_needed: asked for by no one yet); any
// other is a step's
void Node::put(Lane &l, const Name &n, std::vector<char> &&bytes)
{
	Run &run = *l.run;
	switch (n.kind) {
	case Kind::request: {
		Request r;
		if (run.req || !decode_request(bytes, r) || r.id != l.told.request() || !fits((int)r.prompt.size(), r.chunk_len, r.n_gen, terms.n_ctx))
			return;
		run.steps = RequestSteps((int)r.prompt.size(), r.chunk_len, r.n_gen);
		run.req = std::move(r);
		run.values.put(request_name(l.told.request()), std::move(bytes), Values::Kept::run);
		run.tokens_to = run.steps.M() - 1;
		while (run.tokens.count(run.tokens_to))
			run.tokens_to++;
		return;
	}
	case Kind::token:
		if (bytes.size() != sizeof(int32_t))
			return;
		run.tokens[n.step] = int_at(bytes, 0);
		run.values.put(token_name(l.told.request(), n.step), std::move(bytes), Values::Kept::run);
		while (run.req && run.tokens.count(run.tokens_to))
			run.tokens_to++;
		return;
	case Kind::snapshot:
		if (n.at == res.shard) {
			run.snapshot_of = res.shard;
			run.snapshot_bytes = (uint32_t)bytes.size();
		}
		run.snapshots.put(n, std::move(bytes), Values::Kept::asked);
		return;
	case Kind::handed:	// the step's tokens first: how many, then each (they are read wherever it is used)
		if (bytes.size() < 4 || int_at(bytes, 0) < 0 || (size_t)int_at(bytes, 0) > (bytes.size() - 4) / 4)
			return;
		[[fallthrough]];
	default:
		run.values.put(n, std::move(bytes), Values::Kept::step);
		expect_made_with(l, n);
		return;
	}
}

std::vector<int32_t> Node::step_tokens(const Lane &l, int32_t i) const
{
	const Run &run = *l.run;
	std::vector<int32_t> out;
	if (!run.req)
		return out;
	if (i < run.steps.M()) {
		for (int p = run.steps.start[(size_t)i]; p < run.steps.start[(size_t)i + 1]; p++)
			out.push_back(run.req->prompt[(size_t)p]);
		return out;
	}
	if (auto it = run.tokens.find(i - 1); it != run.tokens.end())
		out.push_back(it->second);
	return out;
}

// the tokens step i's rows of the tables of stage g are of: those before the step its rows need (the model's
// shape's rows_history), then the step's. A position past the prompt's is the token of a step (the first: step M - 1's)
bool Node::rows_tokens(const Lane &l, int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const
{
	const Run &run = *l.run;
	if (!run.req)
		return false;
	const int m = (int)run.req->prompt.size();
	const int pos = run.steps.pos(i);
	const int h = std::min(graph.shape(g).rows_history, pos);
	bool ok = true;
	for (int p = pos - h; p < run.steps.end(i); p++) {
		if (p < m) {
			out.push_back(run.req->prompt[(size_t)p]);
			continue;
		}
		const int32_t s = run.steps.M() - 1 + (p - m);
		if (auto it = run.tokens.find(s); it != run.tokens.end())
			out.push_back(it->second);
		else {
			ok = false;
			if (missing)
				missing->push_back(s);
		}
	}
	return ok;
}

// Retains: a step's values go once they are kept no more (Graph::kept, at its own place); a snapshot it holds whole,
// once it is for nothing (snapshot_needed: by its state as it is, so each time)
void Node::retain(Lane &l)
{
	const int32_t lo = kept_after(l.told, l.terms.retention_steps), since = l.run->work.kv.since, cache = l.run->work.kv.cache;
	const auto holds = [&](const Name &n) { return held(l, n) != nullptr; };
	// what its record says it holds, as it is now: the judgment another node makes of that record, not one of its own
	Self self;
	self.shard = res.shard;
	self.role = role();
	const LaneRecord rec = work_record(l);
	const auto says = [&](const Name &n) { return graph.holds(self, rec, l.told, l.terms.retention_steps, n); };
	Values &values = l.run->values;
	// a step's: whether one is kept follows from these and from which values are held, so they are gone through when
	// one of those is other than the last time
	const auto step_goes = [&](const Name &n, const Values::Held &h) {
		return h.kept == Values::Kept::step && !graph.kept(n, lo, res.shard, cache, holds, says);
	};
	if (l.run->retained != Run::Retained{ lo, res.shard, since, cache, values.count() })
		values.drop(step_goes);
	else if (verify && std::any_of(values.that_go().begin(), values.that_go().end(), [&](const auto &kv) { return step_goes(kv.first, kv.second); })) {
		net.log(std::format("node {}: lane {}: a step's value it holds was to go", id, l.k));
		std::abort();
	}
	l.run->retained = Run::Retained{ lo, res.shard, since, cache, values.count() };
	l.run->snapshots.drop([&](const Name &n, const Values::Held &h) { return !snapshot_needed(l, n, h); });
}

// ---- a step

bool Node::has_input(const Lane &l, int32_t i, const Recipe &r, StepJob &job) const
{
	const Run &run = *l.run;
	const int g = stage();
	job.run = run.id;
	job.kv_cache_version = run.work.kv.version;
	job.step = i;
	job.pos = run.steps.pos(i);
	job.T = run.steps.T(i);
	job.final = run.steps.final(i);
	if (g == 0) {
		job.tokens = step_tokens(l, i);
		if ((int)job.tokens.size() != job.T)
			return false;
	} else {
		const std::vector<char> *h = held(l, *r.input);
		if (!h)
			return false;
		const int32_t T = int_at(*h, 0);
		if (T != job.T || h->size() < 4 + 4 * (size_t)T)
			return false;
		for (int32_t k = 0; k < T; k++)
			job.tokens.push_back(int_at(*h, 4 + 4 * (size_t)k));
		job.hidden.assign(h->begin() + 4 + 4 * (long)T, h->end());
	}
	if (r.rows) {
		const std::vector<char> *rows = held(l, *r.rows);
		if (!rows)
			return false;
		job.rows = *rows;
	}
	// the step after, as the compute side may use it: of as many tokens, what it builds for this step serves that one
	// too; and a prompt's next chunk, if the node has its tokens (stage 0 with the request; a later stage once it holds
	// what the stage before hands on of it), so that the rows of the tables it reads are read ahead
	if (i + 1 < run.steps.L()) {
		job.again = run.steps.T(i + 1) == job.T;
		if (i + 1 < run.steps.M() && layout.reads_tables(g) && !r.rows) {
			if (g == 0)
				job.next = step_tokens(l, i + 1);
			else if (const std::vector<char> *h = held(l, handed_name(run.id.request, g - 1, i + 1)); h && h->size() >= 4) {
				const int32_t T = int_at(*h, 0);
				for (int32_t k = 0; T == run.steps.T(i + 1) && k < T && h->size() >= 4 + 4 * (size_t)T; k++)
					job.next.push_back(int_at(*h, 4 + 4 * (size_t)k));
			}
		}
	}
	return true;
}

bool Node::compute_step(Lane &l)
{
	Work &work = l.run->work;
	if (work.kv.step || work.kv.snapshotting || res.loaded != res.shard || res.loading >= 0)
		return false;
	const int32_t i = work.kv.cache + 1;
	if (i >= l.run->steps.L() || i > l.told.watermark + l.terms.steps_in_flight)
		return false;
	StepJob job;
	Recipe r = recipe(l, i);
	if (!has_input(l, i, r, job)) {
		// its rows, which its own storage holds though its weights were loaded with no tables there: read as for any
		// node that asks them (make_for), no node asked
		if (r.rows && !held(l, *r.rows) && makes_on_demand(l, *r.rows) && !l.run->out.jobs.count(*r.rows)) {
			make_for(l, *r.rows, id);
			return true;
		}
		return false;
	}
	work.kv.step.emplace();
	work.kv.step->i = i;
	work.kv.step->recipe = std::move(r);
	cmp.compute(std::move(job));
	return true;
}

// the all-reduce the step waits at: its sum if held, else every shard's part (at the head's, its own made first: its
// best, then those of the stages it gathers); in slices, the sum put together of its slices, else slice r of every
// shard's part (r: its rank), whose sum's slice the compute side gives back
bool Node::give_sums(Lane &l)
{
	Work &work = l.run->work;
	const RequestId &request = l.told.request();
	if (!work.kv.step || work.kv.step->running || work.kv.step->waiting < 0)
		return false;
	Step &s = *work.kv.step;
	const uint8_t j = (uint8_t)s.waiting;
	const Recipe &r = s.recipe;
	const auto at = std::find_if(r.rounds.begin(), r.rounds.end(), [&](const Round &x) { return x.round == j; });
	if (at == r.rounds.end())
		return false;
	const Round &a = *at;
	if (const std::vector<char> *b = held(l, a.sum)) {
		s.running = true;
		s.waiting = -1;
		cmp.allreduce_in(l.run->id.no, work.kv.version, s.i, j, AllreduceInput::of_sum(std::vector<char>(*b)));
		return true;
	}
	if (sliced(l, a.stage, j, s.i))
		return give_slices(l, a);
	if (j == head_round) {
		if (!held(l, part_name(request, res.shard, j, s.i))) {
			std::vector<char> mine = s.head_own;
			for (const Name &p : a.gathered) {
				const std::vector<char> *b = held(l, p);
				if (!b)
					return false;
				mine.insert(mine.end(), b->begin(), b->end());
			}
			l.run->values.put(part_name(request, res.shard, j, s.i), std::move(mine), Values::Kept::step);
		}
		s.round = head_round;	// its part of the head's all-reduce is made: its record says so
	}
	std::vector<std::vector<char>> parts;
	for (const Name &p : a.parts) {
		const std::vector<char> *b = held(l, p);
		if (!b)
			return false;
		parts.push_back(*b);
	}
	s.running = true;
	s.waiting = -1;
	cmp.allreduce_in(l.run->id.no, work.kv.version, s.i, j, AllreduceInput::of_partials(std::move(parts)));
	return true;
}

// ---- the compute side's answers

void Node::partial_out(const Ticket &of, uint32_t j, std::vector<char> &&partial)
{
	Lane *l = lane_of(of, Of::step);
	if (!l)
		return;
	const int32_t step = of.step;
	const RequestId &request = l->told.request();
	Step &s = *l->run->work.kv.step;
	if (j == handoff_round && stage() > 0 && partial.empty()) {	// the step waits for the stage before's handoff
		s.running = false;
		s.waiting = (int)j;
	} else if (j == handoff_round) {				// its own part of the handoff: the step goes on
		put(*l, part_name(request, res.shard, (uint8_t)j, step), std::move(partial));
	} else if (j == head_round) {
		s.head_own = std::move(partial);
		s.running = false;
		s.waiting = (int)j;
	} else {
		put(*l, part_name(request, res.shard, (uint8_t)j, step), std::move(partial));
		s.running = false;
		s.waiting = s.round = (int)j;
	}
	settle();
}

void Node::sum_out(const Ticket &of, uint32_t j, std::vector<char> &&sum)
{
	Lane *l = lane_of(of, Of::kv_cache);
	if (!l)
		return;
	const int32_t step = of.step;
	const Name n = sum_name(l->told.request(), graph.added_stage(stage(), (uint8_t)j), (uint8_t)j, step);
	if (std::optional<Step> &s = l->run->work.kv.step; s && s->i == step && s->slicing == (int)j) {	// the sum's slice of its rank
		s->slicing = -1;
		put(*l, slice_name(n, layout.rank(res.shard)), std::move(sum));
	} else
		put(*l, n, std::move(sum));
	settle();
}

void Node::hidden_out(const Ticket &of, std::vector<char> &&hidden)
{
	Lane *l = lane_of(of, Of::kv_cache);
	if (!l)
		return;
	const int32_t step = of.step;
	const RequestId &request = l->told.request();
	std::vector<int32_t> tokens;
	if (stage() == 0)
		tokens = step_tokens(*l, step);
	else if (const std::vector<char> *h = held(*l, *recipe(*l, step).input))
		for (int32_t k = 0; k < int_at(*h, 0); k++)
			tokens.push_back(int_at(*h, 4 + 4 * (size_t)k));
	std::vector<char> b;
	put_int(b, (int32_t)tokens.size());
	for (int32_t tok : tokens)
		put_int(b, tok);
	b.insert(b.end(), hidden.begin(), hidden.end());
	put(*l, handed_name(request, stage(), step), std::move(b));
	if (std::optional<Step> &s = l->run->work.kv.step; s && s->i == step)
		s->handed = true;
	settle();
}

void Node::done(const Ticket &of, StepResult &&result)
{
	Lane *l = lane_of(of, Of::step);
	if (!l)
		return;
	const int32_t step = of.step;
	l->run->work.kv.cache = step;
	l->run->work.kv.step.reset();
	if (result.has_token && result.token != no_token) {
		std::vector<char> b;
		put_int(b, result.token);
		put(*l, token_name(l->told.request(), step), std::move(b));
	}
	settle();
}

void Node::kv_cache_lost(const Ticket &of)
{
	Lane *l = lane_of(of, Of::kv_cache);
	if (!l)
		return;
	net.log(std::format("node {}: its KV cache of request {} is lost", id, l->told.request().str()));
	drop_kv_cache(*l);
	settle();
}

}	// namespace protocol
