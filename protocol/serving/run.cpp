// A request's run on a node, in a lane (protocol/serving/run.h): the values it holds, its KV cache, a step at a time,
// and the compute side's answers; as if the request were alone.
#include "protocol/serving/run.h"

#include <algorithm>
#include <cstdlib>
#include <format>

#include "protocol/base/bytes.h"
#include "protocol/base/reduce.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// ---- the lane is told, and acts

bool Lane::tell(const Told &t)
{
	const Admission before = told.admission;
	told.join(t);
	if (told.admission == before && run.has_value() == told.live())
		return false;
	if (run) {
		host.cmp.run_over(run->id.no);
		run->cps.drop(host.store);
	}
	run.reset();
	rec = LaneRecord{};
	if (told.live()) {
		terms = host.terms.request;
		const RunId id{ ++host.run_counter, run_turn(told.admission.epoch, k), told.request() };
		run.emplace(id, k, told.admission, told.attempt, ++host.version_counter);
	}
	host.checkpoints_found.told(k, told, run ? &run->cps : nullptr, host.store);
	return true;
}

// a lane's next action, as if its request were alone; but a node the coordinator would have on another shard begins no
// step, so that the nodes of its shard come as far as it in every lane, and every lane lets it go at once
bool Lane::next(const Outside &o, std::optional<Name> &rows_lacked)
{
	if (take_kv_cache(o))				// TakeStart, CatchUp
		return true;
	if (run->work.kv.cache == NONE)
		return false;
	if (resume_step())				// the all-reduce a step waits at
		return true;
	if (save(o))					// Save
		return true;
	return !o.leaving && compute_step(rows_lacked);	// MakePart, Finish
}

bool Lane::goes_on() const
{
	return host.graph.goes_on(host.res.shard, run->work.attempt, run->work.kv.cache, told, terms.retention_steps);
}

LaneRecord Lane::record() const
{
	if (!run)
		return {};
	LaneRecord r = work_record();
	r.tokens = run->tokens_to;
	r.prompt = run->req.has_value();
	told_stored(r);
	r.packed = packed();
	return r;
}

// What the record says of its work in the lane: the attempt, its KV cache, the step it computes, and what it made with
// the KV caches it let go of. By these alone a step's value is held by the record (Graph::holds), and by the same it
// is kept (retain)
LaneRecord Lane::work_record() const
{
	LaneRecord r;
	const Work &w = run->work;
	r.attempt = w.attempt;
	r.cache = w.kv.cache;
	r.since = w.kv.since;
	for (const Made &m : w.made)
		if (m.upto > kept_after(told, terms.retention_steps))
			r.made.push_back(m);
	if (w.kv.step) {
		r.step = w.kv.step->i;
		r.round = w.kv.step->round;
		r.handed = w.kv.step->handed;
	}
	return r;
}

// What a lane's run needs, in the order it asks for it, by the lane's own state and the node's (the node keeps what is
// asked by them, by all of it that is read here: RunExchange::Key)
// node x of its shard, by its record r of the lane, ranks before its node there: in the attempt it follows itself (a
// record of another says nothing of this one), a farther KV cache, then a lower id
bool Lane::ranks_before(int32_t x, const LaneRecord &r) const
{
	return r.attempt == run->work.attempt && (r.cache > run->work.kv.cache || (r.cache == run->work.kv.cache && x < host.id));
}

bool Lane::outranked(const OnShard &on) const
{
	return std::any_of(on.begin(), on.end(), [&](const auto &m) { return ranks_before(m.first, *m.second); });
}

// Its shard keeps a node that ranks before its node there for good, so that the guard (LeaveOK) lets it go, at once or
// a step after it stops. Of the nodes that go on, each but the one of the lowest id, while a lower one keeps up, in its
// attempt and a step behind it at most (one not yet told of the request at its start): that does not turn with each
// step, as which node is farther on does, so the nodes after it in the order and the requester judge it as it does. A
// node that does not go on (left behind, past the retention) computes no more: the rank stands, and any node that
// ranks before it spares it
bool Lane::spared(const OnShard &on) const
{
	const Work &w = run->work;
	const int K = terms.retention_steps;
	const int32_t q = host.res.shard;
	const bool on_going = host.graph.goes_on(q, w.attempt, w.kv.cache, told, K);
	return std::any_of(on.begin(), on.end(), [&](const auto &m) {
		const auto &[x, r] = m;
		if (!on_going)
			return ranks_before(x, *r);
		return x < host.id && host.graph.goes_on(q, r->attempt, r->cache, told, K) && r->attempt == w.attempt && r->cache >= w.kv.cache - 1;
	});
}

std::vector<Need> Lane::needs(const Outside &o) const
{
	using Of = Need::Of;
	std::vector<Need> out;
	const Run &run = *this->run;
	const Work &work = run.work;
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
	group(Of::copies);	// the checkpoints of other shards it keeps
	if (!on_shard(o) || host.res.loaded != host.res.shard)
		return out;
	const int g = stage();
	group(Of::kv_cache);	// TakeStart, CatchUp
	if (work.kv.cache == NONE)
		return out;
	// the all-reduces of the step it computes (Graph::recipe), the one it waits at and those ahead of it: each part is
	// given once it is made, and the handoff of the stage before was on its way before the step began. The step is
	// stopped for the one it waits at; the others hold nothing up yet
	const int K = terms.retention_steps;
	if (work.kv.step && host.graph.takes_kept(host.res.shard, work.kv.step->i, told, K))
		for (const Round &a : work.kv.step->recipe.rounds)
			round(work.kv.step->i, a, work.kv.step->waiting == (int)a.round ? HoldsUp::stopped : HoldsUp::not_yet);
	// what its next steps take of the stage before: what each begins with, the handoff that stage ends it with, its
	// rows. With no step computed, it is stopped for what the next one begins with
	for (int32_t i = work.kv.cache + 1; i <= work.kv.cache + steps_asked_ahead && i < run.steps.L() && i <= told.watermark + terms.steps_in_flight; i++) {
		if (!host.graph.takes_kept(host.res.shard, i, told, K) || (work.kv.step && work.kv.step->i >= i))
			continue;
		const Recipe r = recipe(i);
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

// Follow: told of a later attempt, it works in that one, from nothing. Whether it did: then what was coming of a step's
// value is of the attempt before, which is for who takes the values to see to
bool Lane::follow()
{
	Work &work = run->work;
	if (work.attempt >= told.attempt)
		return false;
	host.cmp.drop_kv_cache(run->id.no);
	work = Work(told.attempt, ++host.version_counter);
	// each value after the start is made again: a step's. The request, its tokens and its snapshots are the same bytes
	// in every attempt, and stay
	run->values.drop([](const Name &, const Values::Held &h) { return h.kept == Values::Kept::step; });
	return true;
}

// Its KV cache goes (it leaves the shard, takes the coordinator's role, follows an attempt, or the compute side lost
// it). What it made with it stays (the spec's Assign leaves a node its values: ValuesFollowing), and from here its
// record tells it apart (LaneRecord::made): the latest first, those wholly out of the retention gone, made_most at most
void Lane::drop_kv_cache()
{
	Work &work = run->work;
	if (work.kv.cache != NONE && work.kv.cache > work.kv.since) {
		const int32_t lo = kept_after(told, terms.retention_steps);
		std::erase_if(work.made, [&](const Made &m) { return m.upto <= lo; });
		made_then(work.made, Made{ host.res.shard, work.kv.since, work.kv.cache });
		if (work.made.size() > made_most)
			work.made.resize(made_most);
	}
	host.cmp.drop_kv_cache(run->id.no);
	work.kv = KvCache(++host.version_counter);
}

// ---- its values (Values: what it holds whole)

// the name a lane's run holds a value by: the request and a token, by the request and the step alone
Name Lane::name_held(const Name &n) const
{
	switch (n.kind) {
	case Kind::request: return request_name(told.request());
	case Kind::token: return token_name(told.request(), n.step);
	default: return n;
	}
}

const std::vector<char> *Lane::held(const Name &n) const
{
	return run ? run->holding(n).get(name_held(n)) : nullptr;
}

AllreduceBytes Lane::round_bytes(int sg, uint8_t j, int32_t i) const
{
	AllreduceBytes a;
	if (j == handoff_round)
		a = host.graph.shape(sg).handoff;
	else if (const std::vector<AllreduceBytes> &b = host.graph.shape(sg).allreduces; j < b.size())
		a = b[j];
	const size_t T = run && run->req && i < run->steps.L() ? (size_t)run->steps.T(i) : 0;
	return AllreduceBytes{ a.own * T, a.added * T };
}

Recipe Lane::recipe(int32_t i) const
{
	return host.graph.recipe(told.request(), run->steps, host.res.shard, host.id, host.res.as_loaded(), i);
}

// A value of the lane's request comes to be held: made, or taken of another whole. The request and a token are read
// as they come; a snapshot is the run's, kept while it is for something (snapshot_needed: asked for by no one yet); any
// other is a step's, and is noted as put (Run::step_values_put)
void Lane::put(const Name &n, std::vector<char> &&bytes)
{
	Run &run = *this->run;
	switch (n.kind) {
	case Kind::request: {
		Request r;
		if (run.req || !decode_request(bytes, r) || r.id != told.request() || !fits((int)r.prompt.size(), r.chunk_len, r.n_gen, host.terms.n_ctx))
			return;
		run.steps = RequestSteps((int)r.prompt.size(), r.chunk_len, r.n_gen);
		run.req = std::move(r);
		run.values.put(request_name(told.request()), std::move(bytes), Values::Kept::run);
		run.tokens_to = run.steps.M() - 1;
		while (run.tokens.count(run.tokens_to))
			run.tokens_to++;
		return;
	}
	case Kind::token:
		if (bytes.size() != sizeof(int32_t))
			return;
		run.tokens[n.step] = int_at(bytes, 0);
		run.values.put(token_name(told.request(), n.step), std::move(bytes), Values::Kept::run);
		while (run.req && run.tokens.count(run.tokens_to))
			run.tokens_to++;
		return;
	case Kind::snapshot:
		if (n.at == host.res.shard) {
			run.snapshot_of = host.res.shard;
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
		run.step_values_put.push_back(n);
		return;
	}
}

std::vector<int32_t> Lane::step_tokens(int32_t i) const
{
	const Run &run = *this->run;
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
bool Lane::rows_tokens(int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const
{
	const Run &run = *this->run;
	if (!run.req)
		return false;
	const int m = (int)run.req->prompt.size();
	const int pos = run.steps.pos(i);
	const int h = std::min(host.graph.shape(g).rows_history, pos);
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
// once it is for nothing (snapshot_needed: by its state as it is, so each time); and of its checkpoints in the storage,
// those before the completed one, but the attempt's start
void Lane::retain(const Outside &o)
{
	const int32_t lo = kept_after(told, terms.retention_steps), since = run->work.kv.since, cache = run->work.kv.cache;
	const auto holds = [&](const Name &n) { return held(n) != nullptr; };
	// what its record says it holds, as it is now: the judgment another node makes of that record, not one of its own
	Self self;
	self.shard = host.res.shard;
	self.role = o.role;
	const LaneRecord rec = work_record();
	const auto says = [&](const Name &n) { return host.graph.holds(self, rec, told, terms.retention_steps, n); };
	Values &values = run->values;
	// a step's: whether one is kept follows from these and from which values are held, so they are gone through when
	// one of those is other than the last time
	const auto step_goes = [&](const Name &n, const Values::Held &h) {
		return h.kept == Values::Kept::step && !host.graph.kept(n, lo, host.res.shard, cache, holds, says);
	};
	if (run->retained != Run::Retained{ lo, host.res.shard, since, cache, values.count() })
		values.drop(step_goes);
	else if (host.verify && std::any_of(values.that_go().begin(), values.that_go().end(), [&](const auto &kv) { return step_goes(kv.first, kv.second); })) {
		host.net.log(std::format("node {}: lane {}: a step's value it holds was to go", host.id, k));
		std::abort();
	}
	run->retained = Run::Retained{ lo, host.res.shard, since, cache, values.count() };
	run->snapshots.drop([&](const Name &n, const Values::Held &h) { return !snapshot_needed(o, n, h); });
	run->cps.keep(told.completed, told.attempt.start, host.store);
}

// (the compute side answers by an input of its own: no stop goes by between two settlings unseen)
void Lane::note_stopped(uint64_t now)
{
	KvCache &kv = run->work.kv;
	if (kv.step && kv.step->running)
		kv.stopped_at = 0;
	else if (kv.stopped_at == 0)
		kv.stopped_at = now;
}

const std::vector<Name> &Lane::take_held_changed()
{
	run->held_changed = run->values.changed();
	for (const Name &n : run->snapshots.changed())
		run->held_changed.push_back(n);
	return run->held_changed;
}

// ---- a step

bool Lane::has_input(int32_t i, const Recipe &r, StepJob &job) const
{
	const Run &run = *this->run;
	const int g = stage();
	job.run = run.id;
	job.kv_cache_version = run.work.kv.version;
	job.step = i;
	job.pos = run.steps.pos(i);
	job.T = run.steps.T(i);
	job.final = run.steps.final(i);
	if (g == 0) {
		job.tokens = step_tokens(i);
		if ((int)job.tokens.size() != job.T)
			return false;
	} else {
		const std::vector<char> *h = held(*r.input);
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
		const std::vector<char> *rows = held(*r.rows);
		if (!rows)
			return false;
		job.rows = *rows;
	}
	// the step after, as the compute side may use it: of as many tokens, what it builds for this step serves that one
	// too; and a prompt's next chunk, if the node has its tokens (stage 0 with the request; a later stage once it holds
	// what the stage before hands on of it), so that the rows of the tables it reads are read ahead
	if (i + 1 < run.steps.L()) {
		job.again = run.steps.T(i + 1) == job.T;
		if (i + 1 < run.steps.M() && host.layout.reads_tables(g) && !r.rows) {
			if (g == 0)
				job.next = step_tokens(i + 1);
			else if (const std::vector<char> *h = held(handed_name(run.id.request, g - 1, i + 1)); h && h->size() >= 4) {
				const int32_t T = int_at(*h, 0);
				for (int32_t k = 0; T == run.steps.T(i + 1) && k < T && h->size() >= 4 + 4 * (size_t)T; k++)
					job.next.push_back(int_at(*h, 4 + 4 * (size_t)k));
			}
		}
	}
	return true;
}

// MakePart: its next step begins, once it holds what the step begins with. rows_lacked: the step's rows, when it is to
// take them and does not hold them (the compute side reads none itself: its weights were loaded with no tables in its
// storage). Where they come from is not the run's to say: tables that came into the storage since are read there
bool Lane::compute_step(std::optional<Name> &rows_lacked)
{
	Work &work = run->work;
	if (work.kv.step || work.kv.snapshotting || host.res.loaded != host.res.shard || host.res.loading >= 0)
		return false;
	const int32_t i = work.kv.cache + 1;
	if (i >= run->steps.L() || i > told.watermark + terms.steps_in_flight)
		return false;
	StepJob job;
	Recipe r = recipe(i);
	if (!has_input(i, r, job)) {
		if (r.rows && !held(*r.rows))
			rows_lacked = r.rows;
		return false;
	}
	work.kv.step.emplace();
	work.kv.step->i = i;
	work.kv.step->recipe = std::move(r);
	host.cmp.compute(std::move(job));
	return true;
}

// the all-reduce the step waits at: its sum if held, else every shard's part (at the head's, its own made first: its
// best, then those of the stages it gathers); in slices, the sum put together of its slices, else slice r of every
// shard's part (r: its rank), whose sum's slice the compute side gives back
bool Lane::resume_step()
{
	Work &work = run->work;
	const RequestId &request = told.request();
	if (!work.kv.step || work.kv.step->running || work.kv.step->waiting < 0)
		return false;
	Step &s = *work.kv.step;
	const uint8_t j = (uint8_t)s.waiting;
	const Recipe &r = s.recipe;
	const auto at = std::find_if(r.rounds.begin(), r.rounds.end(), [&](const Round &x) { return x.round == j; });
	if (at == r.rounds.end())
		return false;
	const Round &a = *at;
	if (const std::vector<char> *b = held(a.sum)) {
		s.running = true;
		s.waiting = -1;
		host.cmp.allreduce_in(run->id.no, work.kv.version, s.i, j, AllreduceInput::of_sum(std::vector<char>(*b)));
		return true;
	}
	if (sliced(a.stage, j, s.i))
		return resume_sliced(a);
	if (j == head_round) {
		if (!held(part_name(request, host.res.shard, j, s.i))) {
			std::vector<char> mine = s.head_own;
			for (const Name &p : a.gathered) {
				const std::vector<char> *b = held(p);
				if (!b)
					return false;
				mine.insert(mine.end(), b->begin(), b->end());
			}
			run->values.put(part_name(request, host.res.shard, j, s.i), std::move(mine), Values::Kept::step);
		}
		s.round = head_round;	// its part of the head's all-reduce is made: its record says so
	}
	std::vector<std::vector<char>> parts;
	for (const Name &p : a.parts) {
		const std::vector<char> *b = held(p);
		if (!b)
			return false;
		parts.push_back(*b);
	}
	s.running = true;
	s.waiting = -1;
	host.cmp.allreduce_in(run->id.no, work.kv.version, s.i, j, AllreduceInput::of_partials(std::move(parts)));
	return true;
}

// ---- the compute side's answers

void Lane::partial_out(int32_t step, uint32_t j, std::vector<char> &&partial)
{
	const RequestId &request = told.request();
	Step &s = *run->work.kv.step;
	if (j == handoff_round && stage() > 0 && partial.empty()) {	// the step waits for the stage before's handoff
		s.running = false;
		s.waiting = (int)j;
	} else if (j == handoff_round) {				// its own part of the handoff: the step goes on
		put(part_name(request, host.res.shard, (uint8_t)j, step), std::move(partial));
	} else if (j == head_round) {
		s.head_own = std::move(partial);
		s.running = false;
		s.waiting = (int)j;
	} else {
		put(part_name(request, host.res.shard, (uint8_t)j, step), std::move(partial));
		s.running = false;
		s.waiting = s.round = (int)j;
	}
}

void Lane::sum_out(int32_t step, uint32_t j, std::vector<char> &&sum)
{
	const Name n = sum_name(told.request(), host.graph.added_stage(stage(), (uint8_t)j), (uint8_t)j, step);
	if (std::optional<Step> &s = run->work.kv.step; s && s->i == step && s->slicing == (int)j) {	// the sum's slice of its rank
		s->slicing = -1;
		put(slice_name(n, host.layout.rank(host.res.shard)), std::move(sum));
	} else
		put(n, std::move(sum));
}

void Lane::hidden_out(int32_t step, std::vector<char> &&hidden)
{
	const RequestId &request = told.request();
	std::vector<int32_t> tokens;
	if (stage() == 0)
		tokens = step_tokens(step);
	else if (const std::vector<char> *h = held(*recipe(step).input))
		for (int32_t k = 0; k < int_at(*h, 0); k++)
			tokens.push_back(int_at(*h, 4 + 4 * (size_t)k));
	std::vector<char> b;
	put_int(b, (int32_t)tokens.size());
	for (int32_t tok : tokens)
		put_int(b, tok);
	b.insert(b.end(), hidden.begin(), hidden.end());
	put(handed_name(request, stage(), step), std::move(b));
	if (std::optional<Step> &s = run->work.kv.step; s && s->i == step)
		s->handed = true;
}

void Lane::done(int32_t step, StepResult &&result)
{
	run->work.kv.cache = step;
	run->work.kv.step.reset();
	if (result.has_token && result.token != no_token) {
		std::vector<char> b;
		put_int(b, result.token);
		put(token_name(told.request(), step), std::move(b));
	}
}

void Lane::kv_cache_lost()
{
	host.net.log(std::format("node {}: its KV cache of request {} is lost", host.id, told.request().str()));
	drop_kv_cache();
}


// ---- all-reduces in slices (Terms::allreduce_slices, the group's): where they end an all-reduce sooner on a node's link
// up than the partial sums whole, a node takes slice r of every shard's part (r: its rank) and makes its slice of the sum;
// the same sum either way (protocol/base/reduce.h)

// An all-reduce goes in slices where they end it sooner than the partial sums whole, by more than the trip they add.
// Only what is added, a word a slice at least; never the head's. Every node judges it alike: of the group's terms, the
// layout and the request
bool Lane::sliced(int sg, uint8_t j, int32_t i) const
{
	if (j == head_round || !host.terms.allreduce_slices)
		return false;
	const AllreduceBytes a = round_bytes(sg, j, i);
	return host.graph.in_slices(host.terms.link, j, a.own + a.added, a.own);
}

// a slice it holds, or cut of the whole it holds: of a part, slice r of what it adds, its own bytes first if it is of
// rank r; of a sum, the own bytes of rank r and slice r of what is added (join_slices)
std::optional<std::vector<char>> Lane::slice_held(const Name &n) const
{
	if (const std::vector<char> *b = held(n))
		return *b;
	if (n.slice < 0 || (n.kind != Kind::part && n.kind != Kind::sum))
		return std::nullopt;
	Name whole = n;
	whole.slice = -1;
	const std::vector<char> *w = held(whole);
	if (!w)
		return std::nullopt;
	const int P = host.layout.P, r = n.slice;
	const AllreduceBytes a = round_bytes(n.kind == Kind::part ? host.layout.stage(n.at) : n.at, n.round, n.step);
	const ByteRange s = slice_of(a.added, r, P);
	const size_t own_all = n.kind == Kind::part ? a.own : (size_t)P * a.own;	// what is not added, before what is
	if (w->size() != own_all + a.added)
		return std::nullopt;
	std::vector<char> out;
	if (n.kind == Kind::sum)
		out.assign(w->begin() + (long)(r * a.own), w->begin() + (long)((r + 1) * a.own));
	else if (host.layout.rank(n.at) == r)
		out.assign(w->begin(), w->begin() + (long)a.own);
	out.insert(out.end(), w->begin() + (long)(own_all + s.at), w->begin() + (long)(own_all + s.at + s.size));
	return out;
}

// the all-reduce in slices the step waits at (resume_step): the sum put together of its slices, once it holds them all;
// else slice r of every shard's part given to the compute side, whose sum's slice it gives back (sum_out)
bool Lane::resume_sliced(const Round &a)
{
	Work &work = run->work;
	Step &s = *work.kv.step;
	std::vector<const std::vector<char> *> slices;
	for (int k = 0; k < host.layout.P; k++)
		if (const std::vector<char> *b = held(slice_name(a.sum, k)))
			slices.push_back(b);
	if ((int)slices.size() == host.layout.P) {
		put(a.sum, join_slices(slices, round_bytes(a.stage, a.round, s.i).own));
		return true;
	}
	const int r = host.layout.rank(host.res.shard);
	if (s.slicing >= 0 || held(slice_name(a.sum, r)))
		return false;
	std::vector<std::vector<char>> parts;
	for (const Name &p : a.parts) {
		std::optional<std::vector<char>> b = slice_held(slice_name(p, r));
		if (!b)
			return false;
		parts.push_back(std::move(*b));
	}
	s.slicing = a.round;
	host.cmp.allreduce_in(run->id.no, work.kv.version, s.i, a.round, AllreduceInput::of_slice((uint32_t)r, std::move(parts)));
	return true;
}

// ---- what the runs hold at most

RequestValues request_values_most(const Layout &layout, const Terms &t, int tokens, const ValueBytes &b)
{
	// the steps whose values it keeps: from the low watermark less retention_steps to steps_in_flight past it (Lane::retain,
	// Lane::compute_step), each a chunk of C tokens at most
	const uint64_t C = (uint64_t)std::max(tokens, 1), steps = (uint64_t)std::max(t.request.retention_steps + t.request.steps_in_flight, 1);
	const uint64_t P = (uint64_t)layout.P, layer = (uint64_t)std::max(b.allreduces, 0);
	const uint64_t handoff = layout.G > 1 && P > 1 ? b.handoff : 0;
	RequestValues v;
	// kept, each step: its all-reduces' sums; its input from the stage before and what it hands on; the stage before's
	// handoff sum and its own partial sum of its handoff, which the next stage sums; the rows it reads; the token
	v.kept_layer = steps * (C * b.sums + layer * value_held);
	v.kept_ple = steps * (C * b.ple_sum + value_held);
	v.kept = steps * (C * (2 * b.hand + 2 * handoff + b.rows) + 4 + 6 * value_held);
	// in flight, the step it computes: its own partial sum of each all-reduce, kept until its KV cache is past the step
	// (each no larger than its sum); of the all-reduce under way, the others' partial sums (or the stage before's P of
	// its handoff) as they come, and in slices those of its slice and the others' slices of the sum; the head's bests.
	// Of each value that comes, a parity kept of it at most, a piece's bytes (Assembly::parity)
	v.flight_layer = C * b.sums + layer * value_held;
	v.flight_ple = C * b.ple_sum + value_held;
	if (P > 1)
		v.flight += std::max((P - 1) * C * b.partial_most, P * C * handoff) + 2 * C * b.partial_most + 3 * P * (value_held + piece_bytes);
	v.flight += 2 * (uint64_t)layout.S * 8 + 2 * (value_held + piece_bytes);
	for (uint64_t *x : { &v.kept_layer, &v.kept_ple, &v.kept, &v.flight_layer, &v.flight_ple, &v.flight })
		*x *= (uint64_t)t.lanes;
	return v;
}

}	// namespace protocol
