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
		// The request's logs are dropped once a lane is told it is over, or a run of it ends holding every token.
		// Neither comes to a node that never holds the last token (a stage before the last) and hears of the lane's
		// next admission before the request's end: the next admission overwrites what the lane was told, its end
		// with it. Such a log stays in the storage until every node keeps the request's tokens and its end itself
		if (over())
			host.logs.over(run->id.request, host.store);
	}
	run.reset();
	rec = LaneRecord{};
	if (told.live()) {
		terms = host.terms.request;
		const RunId id{ ++host.run_counter, run_turn(told.admission.epoch, k), told.request() };
		run.emplace(id, k, told.admission, told.attempt, ++host.version_counter);
	} else if (told.done)
		host.logs.over(told.request(), host.store);
	host.checkpoints_found.told(k, told, run ? &run->cps : nullptr, host.store);
	return true;
}

// (of the run as it ends in tell: told is joined already, so its request is told's while the admission is the same)
bool Lane::over() const
{
	return (told.done && told.request() == run->id.request) || (run->req && run->tokens_to >= run->steps.L());
}

// a lane's next action, as if its request were alone
bool Lane::next(const Outside &o, std::optional<Name> &rows_lacked)
{
	if (take_kv_cache(o))				// TakeStart, CatchUp
		return true;
	if (run->work.kv.cache == NONE)
		return false;
	if (read_log())					// Replay
		return true;
	if (resume_step())				// the all-reduce a step waits at
		return true;
	if (save(o))					// Save
		return true;
	return compute_step(rows_lacked);		// MakePart, Finish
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

// What the record says of its work in the lane: the attempt, its KV cache, the step it computes, how far its stage's log
// is put, and what it made with the KV caches it let go of. By these alone a step's value is held by the record
// (Graph::holds): each is in one of its logs, or is of the step it computes
LaneRecord Lane::work_record() const
{
	LaneRecord r;
	const Work &w = run->work;
	r.attempt = w.attempt;
	r.cache = w.kv.cache;
	r.since = w.kv.since;
	r.log_to = log_to();
	r.made = w.made;
	if (w.kv.step) {
		r.step = w.kv.step->i;
		r.round = w.kv.step->round;
		r.handed = w.kv.step->handed;
	}
	return r;
}

// What a lane's run needs, in the order it asks for it, by the lane's own state and the node's (the node keeps what is
// asked by them, by all of it that is read here: RunExchange::Key)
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
	// last, whatever else it needs or waits for: what its stage's log lacks (FillLog). It holds nothing up
	const auto filling = [&] {
		for (const Name &n : fill(o)) {
			Need &v = group(Of::log);
			v.name = n;
			v.holds_up = HoldsUp::not_yet;
		}
	};
	if (!on_shard(o) || host.res.loaded != host.res.shard) {
		filling();
		return out;
	}
	const int g = stage();
	group(Of::kv_cache);	// TakeStart, CatchUp
	if (work.kv.cache == NONE) {
		filling();
		return out;
	}
	// the all-reduces of the step it computes (Graph::recipe), the one it waits at and those ahead of it: each part is
	// given once it is made, and the handoff of the stage before was on its way before the step began. The step is
	// stopped for the one it waits at; the others hold nothing up yet. However far the others are past the step: what
	// a step takes is in the logs of the nodes that made or took it, and is asked of them
	if (work.kv.step)
		for (const Round &a : work.kv.step->recipe.rounds)
			round(work.kv.step->i, a, work.kv.step->waiting == (int)a.round ? HoldsUp::stopped : HoldsUp::not_yet);
	// what its next steps take of the stage before: what each begins with, the handoff that stage ends it with, its
	// rows. With no step computed, it is stopped for what the next one begins with
	for (int32_t i = work.kv.cache + 1; i <= work.kv.cache + steps_asked_ahead && i < run.steps.L(); i++) {
		if (work.kv.step && work.kv.step->i >= i)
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
	filling();
	return out;
}

// ---- replay: a step of its own log

namespace {

// n is what a step of stage g takes of others that every node of the stage takes alike, and logs: what the stage
// before hands on, a sum (of that stage's handoff, or of an all-reduce of its own)
bool taken_alike(const Name &n, int g) { return n.kind == Kind::sum || (n.kind == Kind::handed && n.at == g - 1); }

}	// namespace

bool Lane::of_log(const Name &n) const
{
	const int32_t q = host.res.shard, c = run->work.kv.cache;
	if (q < 0 || c == NONE || n.step <= c || n.step > c + steps_asked_ahead)
		return false;
	const bool takes = n.kind == Kind::rows || taken_alike(n, stage());
	return takes && logged(host.layout, q, n) && host.logs.holder(n) != nullptr;
}

// ---- what its storage has not written yet

int Lane::steps_unwritten(int32_t before) const
{
	const auto of_a_lane = [&](const RequestId &r) { return std::any_of(host.lanes.begin(), host.lanes.end(), [&](const Lane &l) { return l.run && l.run->id.request == r; }); };
	int out = 0;
	for (const auto &[id, log] : host.logs.all())
		if (id == LogId{ run->id.request, stage() })
			out += log.steps_unwritten(before);
		else if (id.request == run->id.request || !of_a_lane(id.request))
			out += log.steps_unwritten(INT32_MAX);
	return out;
}

// ---- its log filled of its stage's nodes

// (not its rows: no record says a log holds rows, Graph::holds, and they are asked of who reads the tables, step by
// step; nor a token, which no log holds)
std::vector<Name> Lane::log_takes(const Recipe &r) const
{
	std::vector<Name> out;
	const int g = stage();
	if (r.input && taken_alike(*r.input, g))
		out.push_back(*r.input);
	for (const Round &a : r.rounds)
		if (taken_alike(a.sum, g))
			out.push_back(a.sum);
	return out;
}

std::vector<Name> Lane::fill(const Outside &o) const
{
	std::vector<Name> out;
	if (!on_shard(o) || !run->req || o.log_heard < 0)
		return out;
	const int32_t q = host.res.shard, cache = run->work.kv.cache;
	// the steps its own next steps ask for (needs): none while it computes none
	const int32_t asked_to = host.res.loaded == q && cache != NONE ? cache + steps_asked_ahead : EMPTY;
	const int32_t from = run->filled.stage == stage() ? run->filled.from : 0;
	const int at_once = host.terms.link.givers_at_once() - host.res.its_shards_places() - steps_unwritten(0);
	const int32_t to = std::min({ o.log_heard, run->steps.L() - 1, from + at_once - 1 });
	for (int32_t i = std::max(from, asked_to + 1); i <= to; i++)
		for (const Name &n : log_takes(recipe(i)))
			if (!host.logs.holder(n))
				out.push_back(n);
	return out;
}

// (looked at only while a node of the stage says more than its own steps ask for: a node level with its stage fills
// nothing, and moves nothing on)
void Lane::fill_on(const Outside &o)
{
	if (!on_shard(o) || !run->req)
		return;
	Run::Filled &f = run->filled;
	if (f.stage != stage())
		f = Run::Filled{ stage(), 0 };
	const int32_t cache = run->work.kv.cache;
	if (cache != NONE && o.log_heard <= cache + steps_asked_ahead)
		return;
	const auto written = [&](const Name &n) {
		const Log *l = host.logs.holder(n);
		return l && !l->puts(n);
	};
	for (; f.from <= o.log_heard && f.from < run->steps.L(); f.from++) {
		const std::vector<Name> takes = log_takes(recipe(f.from));
		if (!std::all_of(takes.begin(), takes.end(), written))
			break;
	}
}

std::vector<Name> Lane::log_reads() const
{
	std::vector<Name> out;
	const auto read = [&](const Name &n) {
		if (of_log(n) && !held(n) && !host.logs.reads(n))
			out.push_back(n);
	};
	for (int32_t i = run->work.kv.cache + 1; i <= run->work.kv.cache + steps_asked_ahead && i < run->steps.L(); i++) {
		const Recipe r = recipe(i);
		for (const std::optional<Name> &n : { r.input, r.rows })
			if (n)
				read(*n);
		for (const Round &a : r.rounds)
			read(a.sum);
	}
	return out;
}

// Gone through when its KV cache is another, or a step on: what a log holds and its memory does not is of then alone.
// A value comes to both at once (put), one of these steps is not let go of (Graph::kept), and one being read for
// another node comes to the lane too as it is read (Node::input)
bool Lane::read_log()
{
	KvCache &kv = run->work.kv;
	if (kv.log_read == kv.cache) {
		if (host.verify && !log_reads().empty()) {
			host.net.log(std::format("node {}: lane {}: a value of its log was to be read", host.id, k));
			std::abort();
		}
		return false;
	}
	kv.log_read = kv.cache;
	const std::vector<Name> reads = log_reads();
	for (const Name &n : reads)
		host.logs.read(n, true, host.store);
	return !reads.empty();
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
// it). What it made with it stays, in its log of the stage (the spec's Assign leaves a node its values:
// ValuesFollowing), and from here its record tells it apart (LaneRecord::made): the latest first, made_most at most
void Lane::drop_kv_cache()
{
	Work &work = run->work;
	if (work.kv.cache != NONE && work.kv.cache > work.kv.since) {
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
		run.snapshots.put(n, std::move(bytes), Values::Kept::asked);
		return;
	case Kind::handed:	// the step's tokens first: how many, then each (they are read wherever it is used)
		if (bytes.size() < 4 || int_at(bytes, 0) < 0 || (size_t)int_at(bytes, 0) > (bytes.size() - 4) / 4)
			return;
		[[fallthrough]];
	default:
		run.values.put(n, std::move(bytes), Values::Kept::step);
		run.step_values_put.push_back(n);
		log(n);
		return;
	}
}

// Of what its stage's log holds (logged): put to the storage as it is held, its bytes shared with it (Log::put: once)
void Lane::log(const Name &n)
{
	const int32_t q = host.res.shard;
	if (q < 0 || !logged(host.layout, q, n))
		return;
	host.logs.of(LogId{ run->id.request, host.layout.stage(q) }).put(n, run->values.share(n), host.store);
}

LogTo Lane::log_to() const
{
	const int32_t q = host.res.shard;
	if (q < 0 || !run || !run->req)
		return {};
	Log *log = host.logs.find(LogId{ run->id.request, host.layout.stage(q) });
	if (!log)
		return {};
	// (a step's rows by what the storage holds now, not as the weights were loaded: tables that came since are read
	// there, and what the storage has is not logged besides)
	return log->to(q, Cell{ { q, host.res.stored_changes }, [&](int32_t i) -> std::optional<std::vector<Name>> {
				       if (i >= run->steps.L())
					       return std::nullopt;
				       return logged_of(host.layout, q, host.graph.recipe(run->id.request, run->steps, q, host.id, host.res.said(), i));
			       } });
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

// Retains: a step's value goes from its memory once no step to come takes or makes it (memory_goes); a snapshot it
// holds whole, once it is for nothing (snapshot_needed: by its state as it is, so each time); and of its checkpoints in
// the storage, those before the completed one, but the attempt's start
void Lane::retain(const Outside &o)
{
	Values &values = run->values;
	// a step's: whether one goes follows from these and from which values are held, so they are gone through when one
	// of those is other than the last time
	const auto by = [&] { return Run::Retained{ host.res.shard, run->work.kv.cache, values.count(), o.asked_changed }; };
	const auto step_goes = [&](const Name &n, const Values::Held &h) { return memory_goes(o, n, h); };
	if (run->retained != by())
		values.drop(step_goes);
	else if (host.verify && std::any_of(values.that_go().begin(), values.that_go().end(), [&](const auto &kv) { return step_goes(kv.first, kv.second); })) {
		host.net.log(std::format("node {}: lane {}: a step's value it holds was to go", host.id, k));
		std::abort();
	}
	run->retained = by();
	run->snapshots.drop([&](const Name &n, const Values::Held &h) { return !snapshot_needed(o, n, h); });
	run->cps.keep(told.completed, told.attempt.start, host.store);
}

bool Lane::memory_goes(const Outside &o, const Name &n, const Values::Held &h) const
{
	if (h.kept != Values::Kept::step)
		return false;
	// what a part of the head it is to make for one that asked is made of, which it took of that one, until it is made
	if (n.kind == Kind::handed && n.at == host.graph.LAST() && std::find(o.heads_asked.begin(), o.heads_asked.end(), n.step) != o.heads_asked.end())
		return false;
	return !host.graph.kept(n, host.res.shard, run->work.kv.cache, [&](const Name &m) { return held(m) != nullptr; });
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
	if (i >= run->steps.L())
		return false;
	StepJob job;
	Recipe r = recipe(i);
	if (!has_input(i, r, job)) {
		if (r.rows && !held(*r.rows))
			rows_lacked = r.rows;
		return false;
	}
	// its storage is behind: the step begins once what the steps before it gave is written but for the last one's
	if (steps_unwritten(i) >= steps_unwritten_most) {
		if (work.kv.held_back != i)
			host.steps_held_back++;
		work.kv.held_back = i;
		return false;
	}
	work.kv.held_back = NONE;
	work.kv.step.emplace();
	work.kv.step->i = i;
	work.kv.step->recipe = std::move(r);
	host.cmp.compute(std::move(job));
	return true;
}

// the all-reduce the step waits at: its sum if held, else every shard's part (at the head's, its own made first: its
// best, then those of the stages it gathers); in slices, the sum put together of its slices, else slice r of every
// shard's part (r: its rank), whose sum's slice the compute side gives back.
//
// What it lacks of these is looked at on from the first it lacked when it last looked (Step::held, held_slices): what a
// step takes stays held as long as it is for (Graph::kept), so each time is the work of what came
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
			for (; s.held < a.gathered.size(); s.held++)
				if (!held(a.gathered[s.held]))
					return false;
			std::vector<char> mine = s.head_own;
			for (const Name &p : a.gathered)
				mine.insert(mine.end(), held(p)->begin(), held(p)->end());
			run->values.put(part_name(request, host.res.shard, j, s.i), std::move(mine), Values::Kept::step);
			s.held = 0;
		}
		s.round = head_round;	// its part of the head's all-reduce is made: its record says so
	}
	for (; s.held < a.parts.size(); s.held++)
		if (!held(a.parts[s.held]))
			return false;
	std::vector<std::vector<char>> parts;
	for (const Name &p : a.parts)
		parts.push_back(*held(p));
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
		s.waits_at((int)j);
	} else if (j == handoff_round) {				// its own part of the handoff: the step goes on
		put(part_name(request, host.res.shard, (uint8_t)j, step), std::move(partial));
	} else if (j == head_round) {
		s.head_own = std::move(partial);
		s.waits_at((int)j);
	} else {
		put(part_name(request, host.res.shard, (uint8_t)j, step), std::move(partial));
		s.waits_at((int)j);
		s.round = (int)j;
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

// a slice it holds, or cut of the whole it holds (Graph::cut)
std::optional<std::vector<char>> Lane::slice_held(const Name &n) const
{
	if (const std::vector<char> *b = held(n))
		return *b;
	const std::vector<char> *w = n.slice >= 0 ? held(unsliced(n)) : nullptr;
	return w ? host.graph.cut(n, *w) : std::nullopt;
}

// the all-reduce in slices the step waits at (resume_step): the sum put together of its slices, once it holds them all;
// else slice r of every shard's part given to the compute side, whose sum's slice it gives back (sum_out)
bool Lane::resume_sliced(const Round &a)
{
	Work &work = run->work;
	Step &s = *work.kv.step;
	while ((int)s.held_slices < host.layout.P && held(slice_name(a.sum, (int)s.held_slices)))
		s.held_slices++;
	if ((int)s.held_slices == host.layout.P) {
		std::vector<const std::vector<char> *> slices;
		for (int k = 0; k < host.layout.P; k++)
			slices.push_back(held(slice_name(a.sum, k)));
		put(a.sum, join_slices(slices, round_bytes(a.stage, a.round, s.i).own));
		return true;
	}
	const int r = host.layout.rank(host.res.shard);
	if (s.slicing >= 0 || held(slice_name(a.sum, r)))
		return false;
	for (; s.held < a.parts.size(); s.held++)
		if (!slice_held(slice_name(a.parts[s.held], r)))
			return false;
	std::vector<std::vector<char>> parts;
	for (const Name &p : a.parts)
		parts.push_back(*slice_held(slice_name(p, r)));
	s.slicing = a.round;
	host.cmp.allreduce_in(run->id.no, work.kv.version, s.i, a.round, AllreduceInput::of_slice((uint32_t)r, std::move(parts)));
	return true;
}

// ---- what the runs hold at most

RequestValues step_values(const Layout &layout, int tokens, const ValueBytes &b)
{
	const uint64_t C = (uint64_t)std::max(tokens, 1), layer = (uint64_t)std::max(b.allreduces, 0);
	const uint64_t handoff = layout.G > 1 && layout.P > 1 ? b.handoff : 0;
	RequestValues v;
	// its all-reduces' sums; its input from the stage before and what it hands on; the stage before's handoff sum and its
	// own partial sum of its handoff, which the next stage sums; the rows it reads; the token
	v.kept_layer = C * b.sums + layer * value_held;
	v.kept_ple = C * b.ple_sum + value_held;
	v.kept = C * (2 * b.hand + 2 * handoff + b.rows) + 4 + 6 * value_held;
	return v;
}

RequestValues request_values_most(const Layout &layout, const Terms &t, int tokens, const ValueBytes &b)
{
	const uint64_t steps = (uint64_t)steps_held_most(t.link);	// each a chunk of C tokens at most
	const uint64_t C = (uint64_t)std::max(tokens, 1), P = (uint64_t)layout.P, layer = (uint64_t)std::max(b.allreduces, 0);
	const uint64_t handoff = layout.G > 1 && P > 1 ? b.handoff : 0;
	RequestValues v = step_values(layout, tokens, b);
	for (uint64_t *x : { &v.kept_layer, &v.kept_ple, &v.kept })
		*x *= steps;
	// in flight, the step it computes: its own partial sum of each all-reduce, kept until its KV cache is past the step
	// (each no larger than its sum); of the all-reduce under way, the others' partial sums (or the stage before's P of
	// its handoff) as they come, and in slices those of its slice and the others' slices of the sum; the head's bests.
	// Of each value that comes, a parity kept of it at most, a piece's bytes (Assembly::parity)
	v.flight_layer = C * b.sums + layer * value_held;
	v.flight_ple = C * b.ple_sum + value_held;
	if (P > 1)
		v.flight += std::max((P - 1) * C * b.partial_most, P * C * handoff) + 2 * C * b.partial_most + 3 * P * (value_held + piece_bytes);
	v.flight += 2 * (uint64_t)layout.S * 8 + 2 * (value_held + piece_bytes);
	// as long as the run: the request, as it came and read; a token a position, as it came and read
	v.run = (uint64_t)t.n_ctx * (2 * sizeof(int32_t) + sizeof(int32_t) + value_held + token_held) + 2 * value_held;
	for (uint64_t *x : { &v.kept_layer, &v.kept_ple, &v.kept, &v.flight_layer, &v.flight_ple, &v.flight, &v.run })
		*x *= (uint64_t)t.lanes;
	return v;
}

}	// namespace protocol
