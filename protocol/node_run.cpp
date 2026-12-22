// A request's run on a node, in a lane (Node::Run): the values it holds, its KV cache, a step at a time, and the compute
// side's answers; as if the request were alone.
#include <algorithm>
#include <format>

#include "protocol/bytes.h"
#include "protocol/node.h"
#include "protocol/reduce.h"

namespace protocol {

LaneRecord Node::make_record(const Lane &l) const
{
	LaneRecord r;
	if (!l.run)
		return r;
	const Work &w = l.run->work;
	r.attempt = w.attempt;
	r.cache = w.cache;
	r.since = w.since;
	if (w.step) {
		r.step = w.step->i;
		r.round = w.step->round;
	}
	r.tokens = l.run->tokens_to;
	r.prompt = l.run->req.has_value();
	for (const CheckpointId &c : checkpoints)	// the request's, the latest first
		if (c.lane == l.k && c.admission == l.told.admission)
			r.stored.emplace_back(c.shard, c.step);
	std::sort(r.stored.begin(), r.stored.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
	if (r.stored.size() > 8)
		r.stored.resize(8);
	return r;
}

// a lane's next action, as if its request were alone; but a node the coordinator would have on another shard begins no
// step, so that the nodes of its shard come as far as it in every lane, and every lane lets it go at once (leave_ok)
bool Node::next_in(Lane &l)
{
	if (take_kv_cache(l))				// TakeStart, CatchUp
		return true;
	if (l.run->work.cache == NONE)
		return false;
	if (give_sums(l))				// the all-reduce a step waits at
		return true;
	if (save(l))					// Save
		return true;
	return wished() == shard_ && compute_step(l);	// MakePart, Finish
}

bool Node::follow(Lane &l)
{
	Work &work = l.run->work;
	if (work.attempt >= l.told.attempt)
		return false;
	drop_kv_cache(l);
	work.attempt = l.told.attempt;
	l.run->values.drop([](const Name &, const Values::Held &h) { return h.kept == Values::Kept::step; });	// each value after the start is made again
	std::erase_if(l.run->in.coming, [](const auto &kv) { return kv.first.kind != Kind::request && kv.first.kind != Kind::token; });
	return true;
}

void Node::drop_kv_cache(Lane &l)
{
	Work &work = l.run->work;
	cmp.forget(l.run->id.no);
	work.version = ++version_counter;
	work.cache = work.since = NONE;
	work.step.reset();
	work.snapshotting = false;
	work.reading = work.heading = NONE;
}

// ---- its values (Values: what it holds whole)

const std::vector<char> *Node::held(const Lane &l, const Name &n) const
{
	if (!l.run)
		return nullptr;
	const Values &values = l.run->values;
	switch (n.kind) {	// the request and a token: held by the request and the step alone
	case Kind::request: return values.get(request_name(l.told.request()));
	case Kind::token: return values.get(token_name(l.told.request(), n.step));
	default: return values.get(n);
	}
}

AllreduceBytes Node::round_bytes(const Lane &l, int sg, uint8_t j, int32_t i) const
{
	AllreduceBytes a;
	if (j == handoff_round)
		a = cmp.handoff_bytes(sg);
	else if (const std::vector<AllreduceBytes> &b = cmp.allreduce_bytes(sg); j < b.size())
		a = b[j];
	const size_t T = l.run && l.run->req && i < l.run->steps.L() ? (size_t)l.run->steps.T(i) : 0;
	return AllreduceBytes{ a.own * T, a.added * T };
}

Recipe Node::recipe(const Lane &l, int32_t i) const
{
	return graph.recipe(l.told.request(), l.run->steps, shard_, id, i, (int)cmp.allreduce_bytes(stage()).size());
}

std::vector<const std::pair<const Name, Values::Held> *> Node::snapshots_held(const Lane &l, int32_t q) const
	std::vector<const std::pair<const Name, Values::Held> *> out;
	const std::map<Name, Values::Held> &held = l.run->values.all();
		for (auto it = held.lower_bound(name_of(l.told.request(), Kind::snapshot, round, q, 0, 0)); it != held.end(); ++it) {
			out.push_back(&*it);
const std::vector<char> *Node::snapshot_held(const Lane &l, int32_t q, int32_t c) const
{
	const std::map<Name, Served> &served = l.run->out.served;
	for (auto it = served.lower_bound(snapshot_name(l.told.request(), q, c, 0)); it != served.end(); ++it) {
		if (it->first.kind != Kind::snapshot || it->first.at != q || it->first.step != c)
			break;
		if (it->second.made)
			return &it->second.bytes;
	}
	return nullptr;
}

// A value of the lane's request comes to be held: made, or taken of another whole. The request and a token are read
// as they come; a snapshot is kept while it is for something (snapshot_needed); any other is a step's
void Node::put(Lane &l, const Name &n, std::vector<char> &&bytes)
{
	Run &run = *l.run;
	switch (n.kind) {
	case Kind::request: {
		Request r;
		if (run.req || !decode_request(bytes, r) || r.id != l.told.request() || !fits((int)r.prompt.size(), r.n_gen, terms.n_ctx))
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
		run.tokens[n.step] = int_at(bytes, 0);
		run.values.put(token_name(l.told.request(), n.step), std::move(bytes), Values::Kept::run);
		while (run.req && run.tokens.count(run.tokens_to))
			run.tokens_to++;
		return;
	case Kind::snapshot:
		run.values.put(n, std::move(bytes), Values::Kept::asked, now);
		return;
	default: run.work.values[n] = std::move(bytes); return;
		run.values.put(n, std::move(bytes), Values::Kept::step);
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

// the tokens step i's rows of the tables of stage g are of: those before the step its rows need (the compute side's
// rows_history), then the step's. A position past the prompt's is the token of a step (the first: step M - 1's)
bool Node::rows_tokens(const Lane &l, int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const
{
	const Run &run = *l.run;
	if (!run.req)
		return false;
	const int m = (int)run.req->prompt.size();
	const int pos = run.steps.pos(i);
	const int h = std::min(cmp.rows_history(g), pos);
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

// own once it also finished the step (the sum is then what it holds, as its record says); a slice of a sum once it holds
// the sum (it cuts it of the sum)
// Retains: a step's values go once they are kept no more (Graph::kept, at its own place); a snapshot it holds whole,
// once it is for nothing (snapshot_needed)
void Node::retain(Lane &l)
{
			return n.step <= lo || (held(l, sum_name(n.request, layout.stage(n.at), n.round, n.step)) &&
						(n.at != shard_ || l.run->work.cache >= n.step));
	std::erase_if(l.run->in.coming, [&](const auto &kv) { return gone(kv.first); });
	const int32_t lo = kept_after(l.told, l.terms.retention_steps), cache = l.run->work.cache;
	const auto holds = [&](const Name &n) { return held(l, n) != nullptr; };
	Values &values = l.run->values;
	values.drop([&](const Name &n, const Values::Held &h) { return h.kept == Values::Kept::step && !graph.kept(n, lo, shard_, cache, holds); });
	values.drop([&](const Name &n, const Values::Held &h) { return h.kept == Values::Kept::asked && n.kind == Kind::snapshot && !snapshot_needed(l, n, h); });
}

// ---- its KV cache

// CatchUp: a checkpoint of its shard more than a step on, no farther than a node of the shard has come in the attempt
// (each value after it the shard's nodes made in the attempt: one later is the shard's progress, which no other shard's
// values follow)
int32_t Node::catch_up_target(const Lane &l) const
{
	int32_t reach = NONE, best = NONE;
	std::vector<const LaneRecord *> on;	// the shard's other nodes', off it now or not: their storage holds what they saved
	for (int32_t x : graph.nodes_on(shard_, guests))
		if (const Entry *e = x == id ? nullptr : ev.fresh_entry(x, now); e)
			if (const LaneRecord *r = fresh_record(x, l)) {
				on.push_back(r);
				if (e->self.shard == shard_ && !e->self.role && r->attempt == l.told.attempt)
					reach = std::max(reach, r->cache);
			}
	if (reach <= l.run->work.cache + 1)
		return NONE;
	auto consider = [&](int32_t q, int32_t c) {
		if (q == shard_ && c > l.run->work.cache + 1 && c <= reach)
			best = std::max(best, c);
	};
	for (const CheckpointId &c : checkpoints)
		if (c.lane == l.k && c.admission == l.told.admission)
			consider(c.shard, c.step);
	for (const LaneRecord *r : on)
		for (const auto &[q, c] : r->stored)
			consider(q, c);
	return best;
}

bool Node::stores(const Lane &l, int32_t q, int32_t step) const
{
	return checkpoints.count(CheckpointId{ l.k, l.told.admission, q, step }) > 0;
}

	const int32_t lo = kept_after(l.told, l.terms.retention_steps), start = l.told.attempt.start;
// TakeStart, CatchUp: a step under way too (its values may be gone with the steps the low watermark is past); the compute
// side leaves it as it restores (ComputeSide::restore), and its answers are of the KV cache version before
bool Node::take_kv_cache(Lane &l)
{
	Work &work = l.run->work;
	if (work.snapshotting)
		return false;
	int32_t target = NONE;
	if (work.cache == NONE) {
		if (l.told.attempt.start == EMPTY) {	// the empty KV cache: the compute side begins at position 0
			work.cache = work.since = EMPTY;
			return true;
		}
		target = l.told.attempt.start;
	} else if ((target = catch_up_target(l)) == NONE)
		return false;
	const std::vector<char> *blob = snapshot_held(l, shard_, target);
	if (!blob) {
		if (stores(l, shard_, target) && work.reading != target) {
			work.reading = target;
			store.checkpoint_read(CheckpointId{ l.k, l.told.admission, shard_, target }, true);
			return true;
		}
		return false;	// asked of the nodes that store it (wants)
	}
	work.version = ++version_counter;
	cmp.restore(l.run->id, work.version, l.run->steps.end(target), std::vector<char>(*blob));
	net.log(std::format("node {}: takes X({}, {}) {}", id, shard_, target, work.cache == NONE ? "to start" : "to catch up"));
	work.cache = work.since = target;
	work.step.reset();
	work.reading = NONE;
	return true;
}

// Save: a checkpoint step's KV cache, once it is no earlier than the completed one, to its storage: one of a lane at a
// time, so the storage always has room for it
bool Node::save(Lane &l)
{
	Work &work = l.run->work;
	if (work.step || work.snapshotting || work.cache < 0 || std::any_of(putting.begin(), putting.end(), [&](const CheckpointId &c) { return c.lane == l.k; }))
		return false;
	const int32_t c = work.cache;
	if (!checkpoint_step(l.run->steps, set.checkpoint_every, c) || c < l.told.completed || stores(l, shard_, c))
		return false;
	work.snapshotting = true;
	cmp.snapshot(l.run->id, work.version);
	return true;
}

const std::pair<const Name, Values::Held> *Node::packed_held(const Lane &l) const
	if (!l.run->req || !checkpoint_step(l.run->steps, l.terms.checkpoint_every, c) || c < l.told.completed)
bool Node::snapshot_needed(const Lane &l, const Name &n, const Values::Held &s) const
	const bool another_waits = n.round != packed_round && std::any_of(l.run->out.jobs.begin(), l.run->out.jobs.end(), [&](const auto &kv) {
		return kv.first.kind == Kind::snapshot && kv.first.round != packed_round && !kv.second.making;
	return now - s.used <= (another_waits ? times.quiet_after(terms.link) : ev.timeout);
void Node::checkpoint_written(uint64_t t, const CheckpointId &c)
{
	now = std::max(now, t);
	putting.erase(c);
	checkpoints.insert(c);		// of a request over meanwhile, it goes as it settles (retain)
	settle();
}

// ---- a step

bool Node::has_input(const Lane &l, int32_t i, StepJob &job) const
{
	const Run &run = *l.run;
	const int g = stage();
	job.run = run.id;
	job.kv_cache_version = run.work.version;
	job.step = i;
	job.pos = run.steps.pos(i);
	job.T = run.steps.T(i);
	job.final = run.steps.final(i);
	const Recipe r = recipe(l, i);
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
	return true;
}

bool Node::compute_step(Lane &l)
{
	Work &work = l.run->work;
	if (work.step || work.snapshotting || loaded_ != shard_ || loading >= 0)
		return false;
	const int32_t i = work.cache + 1;
	if (i >= l.run->steps.L() || i > l.told.watermark + l.terms.steps_in_flight)
		return false;
	StepJob job;
	if (!has_input(l, i, job))
		return false;
	work.step.emplace();
	work.step->i = i;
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
	if (!work.step || work.step->running || work.step->waiting < 0)
		return false;
	Step &s = *work.step;
	const uint8_t j = (uint8_t)s.waiting;
	const Recipe r = recipe(l, s.i);
	const auto at = std::find_if(r.rounds.begin(), r.rounds.end(), [&](const Round &x) { return x.round == j; });
	if (at == r.rounds.end())
		return false;
	const Round &a = *at;
	if (const std::vector<char> *b = held(l, a.sum)) {
		s.running = true;
		s.waiting = -1;
		cmp.allreduce_in(l.run->id.no, work.version, s.i, j, AllreduceInput::of_sum(std::vector<char>(*b)));
		return true;
	}
	if (sliced(l, a.stage, j, s.i))
		return give_slices(l, a);
	if (j == head_round && !held(l, part_name(request, shard_, j, s.i))) {
		std::vector<char> mine = s.head_own;
		for (int32_t q : layout.head_served(shard_)) {
			const std::vector<char> *b = held(l, part_name(request, q, j, s.i));
			if (!b)
				return false;
			mine.insert(mine.end(), b->begin(), b->end());
			for (const Name &p : a.gathered) {
				const std::vector<char> *b = held(l, p);
			l.run->values.put(part_name(request, shard_, j, s.i), std::move(mine), Values::Kept::step);
		}
		work.values[part_name(request, shard_, j, s.i)] = std::move(mine);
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
	cmp.allreduce_in(l.run->id.no, work.version, s.i, j, AllreduceInput::of_partials(std::move(parts)));
	return true;
}

// ---- the compute side's answers

void Node::partial_out(uint64_t t, uint32_t epoch, uint32_t run_no, uint32_t version, int32_t step, uint32_t j,
		       std::vector<char> &&partial, size_t)
{
	now = std::max(now, t);
	Lane *l = lane_of_run(epoch, run_no);
	if (!l || version != l->run->work.version || !l->run->work.step || l->run->work.step->i != step)
		return;
	const RequestId &request = l->told.request();
	Step &s = *l->run->work.step;
	if (j == handoff_round && stage() > 0 && partial.empty()) {	// the step waits for the stage before's handoff
		s.running = false;
		s.waiting = (int)j;
	} else if (j == handoff_round) {				// its own part of the handoff: the step goes on
		put(*l, part_name(request, shard_, (uint8_t)j, step), std::move(partial));
	} else if (j == head_round) {
		s.head_own = std::move(partial);
		s.running = false;
		s.waiting = (int)j;
	} else {
		put(*l, part_name(request, shard_, (uint8_t)j, step), std::move(partial));
		s.running = false;
		s.waiting = s.round = (int)j;
	}
	settle();
}

void Node::sum_out(uint64_t t, uint32_t epoch, uint32_t run_no, uint32_t version, int32_t step, uint32_t j, std::vector<char> &&sum)
{
	now = std::max(now, t);
	Lane *l = lane_of_run(epoch, run_no);
	if (!l || version != l->run->work.version)
		return;
	const Name n = sum_name(l->told.request(), graph.added_stage(stage(), (uint8_t)j), (uint8_t)j, step);
	if (std::optional<Step> &s = l->run->work.step; s && s->i == step && s->slicing == (int)j) {	// the sum's slice of its rank
		s->slicing = -1;
		put(*l, slice_name(n, layout.rank(shard_)), std::move(sum));
	} else
		put(*l, n, std::move(sum));
	settle();
}

void Node::hidden_out(uint64_t t, uint32_t epoch, uint32_t run_no, uint32_t version, int32_t step, std::vector<char> &&hidden)
{
	now = std::max(now, t);
	Lane *l = lane_of_run(epoch, run_no);
	if (!l || version != l->run->work.version)
		return;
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
	settle();
}

void Node::done(uint64_t t, uint32_t epoch, uint32_t run_no, uint32_t version, int32_t step, StepResult &&result)
{
	now = std::max(now, t);
	Lane *l = lane_of_run(epoch, run_no);
	if (!l || version != l->run->work.version || !l->run->work.step || l->run->work.step->i != step)
		return;
	l->run->work.cache = step;
	l->run->work.step.reset();
	if (result.has_token && result.token != no_token) {
		std::vector<char> b;
		put_int(b, result.token);
		put(*l, token_name(l->told.request(), step), std::move(b));
	}
	settle();
}

void Node::kv_cache_lost(uint64_t t, uint32_t epoch, uint32_t run_no, uint32_t version)
{
	now = std::max(now, t);
	Lane *l = lane_of_run(epoch, run_no);
	if (!l || version != l->run->work.version)
		return;
	net.log(std::format("node {}: its KV cache of request {} is lost", id, l->told.request().str()));
	drop_kv_cache(*l);
	settle();
}

void Node::snapshot_ready(uint64_t t, uint32_t epoch, uint32_t run_no, uint32_t version, int32_t, std::vector<char> &&blob)
{
	now = std::max(now, t);
	Lane *l = lane_of_run(epoch, run_no);
	if (!l || version != l->run->work.version || !l->run->work.snapshotting)
		return;
	Work &work = l->run->work;
	work.snapshotting = false;
	Served &s = l->run->out.served[snapshot_name(l->told.request(), shard_, work.cache, id)];
	s.bytes = blob;
	s.used = now;
	if (const CheckpointId c{ l->k, l->told.admission, shard_, work.cache }; store.checkpoint_put(c, std::move(blob)))
		putting.insert(c);
	l->run->values.put(packed_name(l->told.request(), shard_, work.cache, id), std::move(blob), Values::Kept::asked, asked ? now : 0);	// (0: no one asked for it)
	settle();
}

}	// namespace protocol
