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
	// the request's: the completed one and the attempt's start first (a new attempt starts from them) with the one being
	// completed (the coordinator completes it by what is said of it), then the latest; a step with every shard its
	// storage holds of it, or not at all (LaneRecord::stored), so the steps that fit
	for (const CheckpointId &c : l.run->cps.written())
		r.stored.emplace_back(c.shard, c.step);
	auto first = [&](const std::pair<int32_t, int32_t> &a) {
		return a.second == l.told.completed || a.second == l.told.attempt.start || a.second == l.told.completing;
	};
	std::sort(r.stored.begin(), r.stored.end(), [&](const auto &a, const auto &b) {
		return first(a) != first(b) ? first(a) : a.second != b.second ? a.second > b.second : a.first < b.first;
	});
	const size_t steps_most = (size_t)stored_steps_most(layout, l.terms), most = stored_most(layout, l.terms);
	size_t told = 0, steps = 0;	// of the first `steps` steps
	std::vector<int32_t> shards;	// ... the shards they name
	while (told < r.stored.size() && steps < steps_most) {
		size_t end = told;
		for (; end < r.stored.size() && r.stored[end].second == r.stored[told].second; end++)
			if (std::find(shards.begin(), shards.end(), r.stored[end].first) == shards.end())
				shards.push_back(r.stored[end].first);
		if (end > most || stored_bytes_of(shards.size(), steps + 1) > stored_room)
			break;
		told = end;
		steps++;
	}
	r.stored.resize(told);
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
	cmp.forget(l.run->id.no);
	work = Work(l.told.attempt, ++version_counter);
	l.run->values.drop([](const Name &, const Values::Held &h) { return h.kept == Values::Kept::step; });	// each value after the start is made again
	l.run->in.comes_no_more([](const auto &kv) { return kv.first.kind != Kind::request && kv.first.kind != Kind::token; });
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
	cmp.forget(l.run->id.no);	// (the run's work there goes whole: the head's part it makes for others with it)
	work.kv = KvCache(++version_counter);
	work.heading = NONE;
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
	return l.run ? l.run->values.get(name_held(l, n)) : nullptr;
}

// ... and its bytes to give, shared with the pieces of it that wait for the link up (Values::share: none copied); of a
// slice it does not hold, cut of the whole it holds (slice_held)
Values::Bytes Node::to_give(const Lane &l, const Name &n) const
{
	if (!l.run)
		return nullptr;
	if (Values::Bytes b = l.run->values.share(name_held(l, n)))
		return b;
	if (std::optional<std::vector<char>> cut = slice_held(l, n))
		return std::make_shared<const std::vector<char>>(std::move(*cut));
	return nullptr;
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
	return graph.recipe(l.told.request(), l.run->steps, res.shard, id, i, (int)cmp.allreduce_bytes(stage()).size());
}

// the snapshots of shard q it holds whole: read of its storage, packed of its KV cache, or taken of another node
std::vector<const std::pair<const Name, Values::Held> *> Node::snapshots_held(const Lane &l, int32_t q) const
{
	std::vector<const std::pair<const Name, Values::Held> *> out;
	const std::map<Name, Values::Held> &held = l.run->values.that_go();
	for (uint8_t round : { (uint8_t)0, packed_round })
		for (auto it = held.lower_bound(name_of(l.told.request(), Kind::snapshot, round, q, 0, 0)); it != held.end(); ++it) {
			if (it->first.kind != Kind::snapshot || it->first.round != round || it->first.at != q)
				break;
			out.push_back(&*it);
		}
	return out;
}

const std::vector<char> *Node::snapshot_held(const Lane &l, int32_t q, int32_t c) const
{
	for (const auto *p : snapshots_held(l, q))
		if (p->first.step == c)
			return &p->second.bytes();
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
		run.values.put(n, std::move(bytes), Values::Kept::asked, now);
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

// Retains: a step's values go once they are kept no more (Graph::kept, at its own place); a snapshot it holds whole,
// once it is for nothing (snapshot_needed)
void Node::retain(Lane &l)
{
	const int32_t lo = kept_after(l.told, l.terms.retention_steps), since = l.run->work.kv.since, cache = l.run->work.kv.cache;
	const auto holds = [&](const Name &n) { return held(l, n) != nullptr; };
	// what its record says it holds, as it is now: the judgment another node makes of that record, not one of its own
	Self self;
	self.shard = res.shard;
	self.role = role();
	const LaneRecord rec = work_record(l);
	const auto says = [&](const Name &n) { return graph.holds(id, self, rec, l.told, l.terms.retention_steps, n); };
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
	// a snapshot: held for others, as nothing else is but what was made for who asked
	if (values.held_as(Values::Kept::asked))
		values.drop([&](const Name &n, const Values::Held &h) { return h.kept == Values::Kept::asked && n.kind == Kind::snapshot && !snapshot_needed(l, n, h); });
	l.run->retained = Run::Retained{ lo, res.shard, since, cache, values.count() };	// (a snapshot gone makes no step's value go)
}

// ---- its KV cache

bool Node::stores(const Lane &l, int32_t q, int32_t step) const
{
	return l.run->cps.holds(q, step);
}

// The KV cache it is to take, on its shard: a node that holds the coordinator's role computes no step, so it has no
// place in the attempt and none to take (a checkpoint its storage holds it reads for who asks, and keeps none back as
// its own start). While it goes on by computing (Graph::goes_on: what its next step takes of the others is kept) it
// takes none: with a KV cache it computes from it, and with none it takes the attempt's start (TakeStart). Left behind,
// its shard's KV cache farther on (CatchUp: node_catch_up.cpp); with none to have, the start all the same
Node::KvCacheChoice Node::kv_cache_to_take(const Lane &l) const
{
	if (!on_shard())
		return {};
	const Work &work = l.run->work;
	const int32_t start = l.told.attempt.start;
	if (graph.goes_on(res.shard, work.attempt, work.kv.cache, l.told, l.terms.retention_steps))
		return work.kv.cache != NONE ? KvCacheChoice{} : KvCacheChoice{ start };
	if (const KvCacheChoice t = kv_cache_to_catch_up(l))
		return t;
	return work.kv.cache == NONE ? KvCacheChoice{ start } : KvCacheChoice{};
}

// TakeStart, CatchUp: a step under way too (its values may be gone with the steps the low watermark is past); the compute
// side leaves it as it restores (ComputeSide::restore), and its answers are of the KV cache version before
bool Node::take_kv_cache(Lane &l)
{
	Work &work = l.run->work;
	const KvCacheChoice t = work.kv.snapshotting ? KvCacheChoice{} : kv_cache_to_take(l);
	if (t.step == NONE)
		return false;	// none to take; or its shard's as a node of it has it, asked for (wants)
	if (t.step == EMPTY) {	// the empty KV cache: the compute side begins at position 0
		work.kv.cache = work.kv.since = EMPTY;
		return true;
	}
	const std::vector<char> *blob = snapshot_held(l, res.shard, t.step);
	if (!blob) {
		if (stores(l, res.shard, t.step) && work.kv.reading != t.step) {
			work.kv.reading = t.step;
			store.checkpoint_read(CheckpointId{ l.k, l.told.admission, res.shard, t.step }, true);
			return true;
		}
		return false;	// asked of the nodes that store it (wants)
	}
	const bool starts = work.kv.cache == NONE && t.step == l.told.attempt.start;
	work.kv = KvCache(++version_counter, t.step);
	cmp.restore(l.run->id, work.kv.version, l.run->steps.end(t.step), std::vector<char>(*blob));
	net.log(std::format("node {}: takes X({}, {}) {}", id, res.shard, t.step, starts ? "to start" : "to catch up"));
	return true;
}

// Save: a checkpoint step's KV cache, once it is no earlier than the completed one, packed for its storage
// (store_snapshots), one of a lane's at a time, so that the storage has room for it; and its KV cache as it is, for a
// node of its shard that asked (node_catch_up.cpp). It holds one snapshot it packed at most: while one waits for its
// storage or is given to a node, it packs no other (a checkpoint step that comes meanwhile has no checkpoint of it)
bool Node::save(Lane &l)
{
	Work &work = l.run->work;
	if (work.kv.step || work.kv.snapshotting || work.kv.cache < 0 || packed_held(l))
		return false;
	const int32_t c = work.kv.cache;
	const bool checkpoint = checkpoint_to_store(l, res.shard, c) && !stores(l, res.shard, c) && !snapshot_held(l, res.shard, c) &&
				std::none_of(l.run->cps.putting().begin(), l.run->cps.putting().end(), [&](const CheckpointId &p) { return p.shard == res.shard; });
	if (!checkpoint && !packing_wanted(l))
		return false;
	work.kv.snapshotting = true;
	cmp.snapshot(l.run->id, work.kv.version);
	return true;
}

const std::pair<const Name, Values::Held> *Node::packed_held(const Lane &l) const
{
	for (const auto *p : snapshots_held(l, res.shard))
		if (p->first.round == packed_round && p->first.by == id)
			return p;
	return nullptr;
}

// a snapshot it holds whole is written to its storage if it is of a checkpoint step no earlier than the completed one, of
// its shard, or of a shard it keeps copies of (node_copies.cpp)
bool Node::checkpoint_to_store(const Lane &l, int32_t q, int32_t c) const
{
	if (!l.run->req || !checkpoint_step(l.run->steps, l.terms.checkpoint_every, c) || c < l.told.completed)
		return false;
	if (on_shard() && q == res.shard)
		return true;
	const std::vector<int32_t> cs = keeps_copies_of(q) ? copied_steps(l) : std::vector<int32_t>{};
	return std::find(cs.begin(), cs.end(), c) != cs.end();
}

// The one way a checkpoint comes into its storage: whatever snapshot it holds whole (packed of its own KV cache, taken to
// start or to catch up, or a copy asked for) that is to be stored, once the storage has room for it
void Node::store_snapshots(Lane &l)
{
	// (a snapshot is held for others, as nothing else is but what was made for who asked: Node::put)
	if (!l.run->values.held_as(Values::Kept::asked)) {
		if (verify && std::any_of(l.run->values.that_go().begin(), l.run->values.that_go().end(), [](const auto &kv) { return kv.first.kind == Kind::snapshot; })) {
			net.log(std::format("node {}: lane {}: a snapshot it holds was to be looked at", id, l.k));
			std::abort();
		}
		return;
	}
	std::set<int32_t> qs;
	if (id < (int)layout.stores.size())
		qs.insert(layout.stores[(size_t)id].begin(), layout.stores[(size_t)id].end());
	if (res.shard >= 0)
		qs.insert(res.shard);
	for (int32_t q : qs)
		for (const auto *p : snapshots_held(l, q)) {
			Checkpoints &cps = l.run->cps;
			const int32_t c = p->first.step;
			if (!checkpoint_to_store(l, q, c) || cps.holds(q, c) || cps.puts(q, c) || !store.checkpoint_room(0, p->second.bytes().size()))
				continue;
			cps.put(cps.id(q, c), std::vector<char>(p->second.bytes()), store);
		}
}

// A snapshot it holds whole stays while it is for something, so that it holds one of each kind at most (protocol/memory.h):
// one to be put to its storage, until it is put; the one it is to take (take_kv_cache), until it has; one of its own, which
// others ask it for (packed of its KV cache, or read of its storage), until no one has asked for it for the timeout. Of
// its storage it reads one for others at a time (serve_made): while another waits to be read, the one held goes once
// no one has asked for it for a few times what an answer takes
bool Node::snapshot_needed(const Lane &l, const Name &n, const Values::Held &s) const
{
	if (checkpoint_to_store(l, n.at, n.step) && !l.run->cps.holds(n.at, n.step) && !l.run->cps.puts(n.at, n.step))
		return true;
	if (n.at == res.shard && kv_cache_to_take(l).step == n.step)
		return true;
	if (n.by != id || s.used == 0)
		return false;
	const bool another_waits = n.round != packed_round && std::any_of(l.run->out.jobs.begin(), l.run->out.jobs.end(), [&](const auto &kv) {
		return kv.first.kind == Kind::snapshot && kv.first.round != packed_round && !kv.second.making;
	});
	return now - s.used <= (another_waits ? times.quiet_after(terms.link) : peers.ev.timeout);
}

void Node::checkpoint_written(const CheckpointId &c)
{
	if (Lane *l = lane_of(c))	// (of a run over meanwhile it was dropped with the run, and is no one's)
		l->run->cps.wrote(c);
	settle();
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
		if (i + 1 < run.steps.M() && layout.reads_tables(g) && layout.holds_tables(id, g)) {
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
	if (!has_input(l, i, r, job))
		return false;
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

void Node::snapshot_ready(const Ticket &of, std::vector<char> &&blob)
{
	Lane *l = lane_of(of, Of::kv_cache);
	if (!l || !l->run->work.kv.snapshotting)
		return;
	Work &work = l->run->work;
	work.kv.snapshotting = false;
	const bool asked = l->run->out.awaited.count(packed_name(l->told.request(), res.shard, NONE, id)) > 0;
	l->run->values.put(packed_name(l->told.request(), res.shard, work.kv.cache, id), std::move(blob), Values::Kept::asked, asked ? now : 0);	// (0: no one asked for it)
	settle();
}

}	// namespace protocol
