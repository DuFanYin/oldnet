#include "protocol/node.h"

#include <algorithm>
#include <cstring>
#include <format>

#include "protocol/reduce.h"
#include "protocol/rules.h"

namespace protocol {

namespace {

void put_int(std::vector<char> &b, int32_t v)
{
	const size_t n = b.size();
	b.resize(n + 4);
	memcpy(b.data() + n, &v, 4);
}

int32_t int_at(const std::vector<char> &b, size_t at)
{
	int32_t v = 0;
	if (at + 4 <= b.size())
		memcpy(&v, b.data() + at, 4);
	return v;
}

}	// namespace

Node::Node(const Layout &l, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st)
	: layout(l), set(s), id(id), net(n), cmp(c), store(st), graph(l), ev(ms_ns(s.failure_timeout_ms))
{
}

void Node::start(uint64_t t, Life life, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed)
{
	now = t;
	ev.life = life;
	stored_shards = std::set<int32_t>(stored.begin(), stored.end());
	for (const StoredCheckpoint &c : checkpointed)
		checkpoints.insert({ c.request_id, c.shard, c.step });
	shard_ = layout.home(id);
	period_at = t;
	settle();
}

Record Node::make_record() const
{
	Record r;
	r.request = told_.request;
	r.role = run.role;
	r.coordinator = run.role ? id : coordinator();
	if (const Entry *e = r.coordinator >= 0 && r.coordinator != id ? ev.fresh_entry(r.coordinator, now) : nullptr)
		r.coordinator_age = now - e->echo;
	else if (r.coordinator >= 0 && r.coordinator != id)
		r.coordinator_age = ev.timeout;
	r.shard = shard_;
	r.loaded = loaded_ == shard_ && shard_ >= 0;
	r.attempt = work.attempt;
	r.cache = work.cache;
	r.since = work.since;
	if (work.step) {
		r.step = work.step->i;
		r.round = work.step->round;
	}
	r.spare = spare();
	r.tokens = run.tokens_to;
	r.prompt = run.req.has_value();
	for (const auto &[req, q, c] : checkpoints)	// the request's, the latest first
		if (req == told_.request)
			r.stored.emplace_back(q, c);
	std::sort(r.stored.begin(), r.stored.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
	if (r.stored.size() > 8)
		r.stored.resize(8);
	return r;
}

uint64_t Node::held_bytes() const
{
	uint64_t b = run.req_bytes.size() + 4 * run.tokens.size();
	for (const auto &[n, v] : work.values)
		b += v.size();
	for (const auto &[n, c] : coming)
		b += c.bytes.size();
	for (const auto &[n, s] : served)
		b += s.bytes.size();
	return b;
}


std::vector<int32_t> Node::preds() const
{
	std::vector<int32_t> out;
	const int32_t mine = order(id);
	for (int32_t k = std::max(0, mine - set.order_asked); k < mine; k++)
		out.push_back(at_order(told_.request, k, layout.N));
	return out;
}

int32_t Node::coordinator() const
{
	int32_t c = -1;
	for (const auto &[x, w] : run.coordinators)
		if (x != id && !ev.absent(x, now) && (c < 0 || order(x) < order(c)))
			c = x;
	return c;
}

// ---- what is held, and put

const std::vector<char> *Node::held(const Name &n) const
{
	switch (n.kind) {
	case Kind::request: return run.req ? &run.req_bytes : nullptr;
	case Kind::token: {
		auto it = run.token_bytes.find(n.step);
		return it == run.token_bytes.end() ? nullptr : &it->second;
	}
	default: break;
	}
	if (auto it = served.find(n); it != served.end() && it->second.made)
		return &it->second.bytes;
	if (auto it = work.values.find(n); it != work.values.end())
		return &it->second;
	return nullptr;
}

// a slice it holds, or cut of the whole it holds: of a part, slice r of what it adds, its own bytes first if it is of
// rank r; of a sum, the own bytes of rank r and slice r of what is added (join_slices)
std::optional<std::vector<char>> Node::slice_held(const Name &n) const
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
	const int P = layout.P, r = n.slice;
	const AllreduceBytes a = round_bytes(n.kind == Kind::part ? layout.stage(n.at) : n.at, n.round, n.step);
	const ByteRange s = slice_of(a.added, r, P);
	const size_t own_all = n.kind == Kind::part ? a.own : (size_t)P * a.own;	// what is not added, before what is
	if (w->size() != own_all + a.added)
		return std::nullopt;
	std::vector<char> out;
	if (n.kind == Kind::sum)
		out.assign(w->begin() + (long)(r * a.own), w->begin() + (long)((r + 1) * a.own));
	else if (layout.rank(n.at) == r)
		out.assign(w->begin(), w->begin() + (long)a.own);
	out.insert(out.end(), w->begin() + (long)(own_all + s.at), w->begin() + (long)(own_all + s.at + s.size));
	return out;
}

AllreduceBytes Node::round_bytes(int sg, uint8_t j, int32_t i) const
{
	AllreduceBytes a;
	if (j == handoff_round)
		a = cmp.handoff_bytes(sg);
	else if (const std::vector<AllreduceBytes> &b = cmp.allreduce_bytes(sg); j < b.size())
		a = b[j];
	const size_t T = run.req && i < run.steps.L() ? (size_t)run.steps.T(i) : 0;
	return AllreduceBytes{ a.own * T, a.added * T };
}

// An all-reduce goes in slices where they end it sooner on a node's link up than the partial sums whole, by more than
// the trip they add: whole, a node gives its part to each of the stage's other shards (the handoff's: the next stage's);
// in slices, a slice of it to each, and its slice of the sum, the own bytes first, to each other. Only what is added,
// a word a slice at least; never the head's. Every node judges it alike: of the settings, the layout and the request
bool Node::sliced(int sg, uint8_t j, int32_t i) const
{
	if (j == head_round)
		return false;
	const AllreduceBytes a = round_bytes(sg, j, i);
	return device::allreduce_in_slices(set.up_mbit, trip_ms(set), layout.P, a.own + a.added, a.own, j == handoff_round);
}

const std::vector<char> *Node::snapshot_held(int32_t q, int32_t c) const
{
	for (auto it = served.lower_bound(snapshot_name(q, c, INT32_MIN)); it != served.end(); ++it) {
		if (it->first.kind != Kind::snapshot || it->first.at != q || it->first.step != c)
			break;
		if (it->second.made)
			return &it->second.bytes;
	}
	return nullptr;
}

void Node::put(const Name &n, std::vector<char> &&bytes)
{
	switch (n.kind) {
	case Kind::request: {
		Request r;
		if (run.req || !decode_request(bytes, r) || r.id != told_.request || !fits((int)r.prompt.size(), r.n_gen, set.n_ctx))
			return;
		run.steps = RequestSteps((int)r.prompt.size(), r.chunk_len, r.n_gen);
		run.req = std::move(r);
		run.req_bytes = std::move(bytes);
		run.tokens_to = run.steps.M() - 1;
		while (run.tokens.count(run.tokens_to))
			run.tokens_to++;
		return;
	}
	case Kind::token:
		run.tokens[n.step] = int_at(bytes, 0);
		run.token_bytes[n.step] = std::move(bytes);
		while (run.req && run.tokens.count(run.tokens_to))
			run.tokens_to++;
		return;
	case Kind::weights:
		if (pulled && pulled->q == n.at && !pulled->written.count(n.step) && !pulled->writing.count(n.step)) {
			pulled->writing.insert(n.step);
			store.shard_write(n.at, n.step, (uint64_t)n.step * (uint64_t)set.range_kb * 1024, std::move(bytes));
		}
		return;
	case Kind::snapshot: {
		Served &s = served[n];
		s.bytes = std::move(bytes);
		s.made = true;
		s.used = now;
		return;
	}
	default: work.values[n] = std::move(bytes); return;
	}
}

std::vector<int32_t> Node::step_tokens(int32_t i) const
{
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
bool Node::rows_tokens(int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const
{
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

// ---- what it does now

void Node::settle()
{
	while (next()) {
	}
	retain();
	serve_made();
	rec_ = make_record();
	give_awaited();
	ask();
	drain();
}

// the asks it kept: each answered once it holds what was asked, or dropped a timeout after it came
void Node::give_awaited()
{
	for (auto it = awaited.begin(); it != awaited.end();) {
		const std::vector<char> *b = held(it->first);
		const std::optional<std::vector<char>> cut = b ? std::nullopt : slice_held(it->first);
		if (cut)
			b = &*cut;
		for (auto a = it->second.begin(); a != it->second.end();)
			if (b) {
				give(a->first, Ask{ it->first, a->second.off, a->second.len }, *b, a->second.echo);
				a = it->second.erase(a);
			} else if (now - a->second.at > ev.timeout)
				a = it->second.erase(a);
			else
				++a;
		it = it->second.empty() ? awaited.erase(it) : std::next(it);
	}
}

std::string Node::waits() const
{
	std::string s = std::format("node {}: shard {}{} cache {} attempt {}", id, shard_, loaded_ == shard_ ? "" : " (not loaded)", work.cache,
				    work.attempt.number);
	if (run.role)
		s += " (the coordinator)";
	if (!run.tokens.empty())
		s += std::format(", tokens of steps {} to {} ({})", run.tokens.begin()->first, run.tokens.rbegin()->first, run.tokens.size());
	if (work.step)
		s += std::format(", step {} {}{}", work.step->i, work.step->running ? "running" : "waiting",
				 work.step->waiting >= 0 ? std::format(" at all-reduce {}", work.step->waiting) : "");
	for (const auto &[n, a] : asked)
		s += std::format("; asks {} of {} ({} nodes, {} quiet{})", n.str(), a.to, a.tries, a.quiet, a.len ? std::format(", window {}+{}", a.off, a.len) : "");
	for (const auto &[n, c] : coming)
		if (c.missing)
			s += std::format("; {} {} of {} pieces missing", n.str(), c.missing, c.have.size());
	return s;
}

bool Node::next()
{
	if (told_.request == 0 || !run.req)
		return run.role ? false : load();
	if (told_.done) {				// the request has every token
		if (run.role)				// its polls tell everyone first (decide lets the role go)
			return false;
		if (work.cache != NONE || work.step || !work.values.empty()) {
			request_over();
			return true;
		}
		return load();
	}
	if (run.role) {
		if (work.attempt < told_.attempt) {	// the KV cache it kept as it took the role over: of an attempt over
			follow();
			return true;
		}
		if (work.cache != NONE && leave_ok()) {	// ... once it may leave
			drop_kv_cache();
			return true;
		}
		const int32_t c = coordinator();	// StepDown: a coordinator before it in the order is heard
		if (c >= 0 && order(c) < order(id)) {
			net.log(std::format("node {}: steps down for {}", id, c));
			run.role = false;
			return true;
		}
		return false;
	}
	if (take_over_ok()) {				// TakeOver
		net.log(std::format("node {}: takes the coordinator's role of request {} over", id, told_.request));
		run.role = true;
		run.poll_time = 0;			// its first polls reach every node at once: it is heard before
		run.poll_at = (uint32_t)id;		// another would take the role over
		counts_.take_overs++;
		return true;
	}
	if (const int32_t c = coordinator(); c >= 0) {	// Assign: the wish of the first coordinator in the order
		const int32_t w = run.coordinators.at(c);
		if (w >= 0 && w < layout.S && w != shard_ && leave_ok()) {
			net.log(std::format("node {}: assigned shard {} (was {})", id, w, shard_));
			drop_kv_cache();
			shard_ = w;
			counts_.moves++;
			return true;
		}
	}
	if (work.attempt < told_.attempt) {		// Follow
		follow();
		return true;
	}
	if (loaded_ != shard_)
		return load();
	if (take_kv_cache())				// TakeStart, CatchUp
		return true;
	if (work.cache == NONE)
		return false;
	if (give_sums())				// the all-reduce a step waits at
		return true;
	if (save())					// Save
		return true;
	return compute_step();				// MakePart, Finish
}

void Node::new_request(bool from_requester)
{
	if (run.request)
		cmp.forget(run.request);
	run = Run{};
	run.request = told_.request;
	run.told_at = from_requester ? 0 : std::max<uint64_t>(now, 1);
	work = Work{};
	work.attempt = told_.attempt;
	work.version = ++version_counter;
	coming.clear();
	asked.clear();
	std::erase_if(served, [](const auto &kv) { return kv.first.kind != Kind::weights; });
	std::erase_if(awaited, [](const auto &kv) { return kv.first.kind != Kind::weights; });
}

void Node::drop_kv_cache()
{
	if (run.request)
		cmp.forget(run.request);
	work.version = ++version_counter;
	work.cache = work.since = NONE;
	work.step.reset();
	work.snapshotting = false;
	work.reading = work.heading = NONE;
}

void Node::follow()
{
	drop_kv_cache();
	work.attempt = told_.attempt;
	work.values.clear();	// each value after the start is made again
	std::erase_if(coming, [](const auto &kv) {
		const Kind k = kv.first.kind;
		return k != Kind::request && k != Kind::token && k != Kind::weights;
	});
}

void Node::request_over()
{
	drop_kv_cache();
	work.values.clear();
	coming.clear();
	for (auto it = checkpoints.begin(); it != checkpoints.end();)
		if (std::get<0>(*it) == told_.request) {
			store.checkpoint_drop(std::get<0>(*it), std::get<1>(*it), std::get<2>(*it));
			it = checkpoints.erase(it);
		} else
			++it;
}

bool Node::load()
{
	if (loading >= 0 || shard_ < 0 || loaded_ == shard_)
		return false;
	if (stored_shards.count(shard_)) {
		drop_kv_cache();
		loading = shard_;
		loaded_ = -1;
		cmp.load(shard_, ++load_epoch);
		return true;
	}
	if (!pulled || pulled->q != shard_) {	// its weights pulled into its storage first
		const uint64_t range = (uint64_t)set.range_kb * 1024;
		pulled = Pulled{ shard_, (int32_t)((cmp.shard_bytes(shard_) + range - 1) / range), {}, {} };
		return true;
	}
	return false;
}

// it can be spared: it is on no shard, or a node of its shard with a lower id is in its attempt, a step behind it at
// most (one not yet told of the request at its start). A shard's node of the lowest id is never spared, the others are
// as long as they keep up: it does not turn with each step, as which node is farther on does, so the nodes after it in
// the order and the requester judge it as it does. Taking the role over, it keeps its KV cache until it may leave
// (leave_ok), which such a node soon lets it
bool Node::spare() const
{
	if (shard_ < 0)
		return true;
	for (int32_t x : graph.nodes_on(shard_, guests))
		if (const Entry *e = x < id ? ev.fresh_entry(x, now) : nullptr; e) {
			const Record r = of_request(e->rec, told_.request);
			if (r.request == told_.request && r.shard == shard_ && !r.role && r.attempt == work.attempt && r.cache >= work.cache - 1)
				return true;
		}
	return false;
}

// LeaveOK: it holds no KV cache, or a node of its shard ranks before it (a farther KV cache, then a lower id)
bool Node::leave_ok() const
{
	if (work.cache == NONE)
		return true;
	for (int32_t x : graph.nodes_on(shard_, guests)) {
		const Entry *e = x == id ? nullptr : ev.fresh_entry(x, now);
		if (e && e->rec.request == told_.request && e->rec.shard == shard_ && !e->rec.role &&
		    (e->rec.cache > work.cache || (e->rec.cache == work.cache && x < id)))
			return true;
	}
	return false;
}

// TakeOver: no coordinator believed (none heard, or each taken as absent), by it or by any node it hears (others_hear,
// as it found it at the last poll period), for a timeout since it was told of the request unless the requester told it
// as its coordinator; it can be spared; each of the nodes just before it in the order heard or absent, and unable to
// take the role itself (without the request, or not to be spared)
bool Node::take_over_ok() const
{
	if (run.role || !run.req || told_.done || coordinator() >= 0 || run.heard_by_others ||
	    (run.told_at != 0 && now - run.told_at <= ev.timeout) || !spare())
		return false;
	for (int32_t x : preds()) {
		if (ev.absent(x, now))
			continue;
		const Entry *e = ev.fresh_entry(x, now);
		if (!e)
			return false;
		if (e->rec.request == told_.request && !e->rec.role && e->rec.prompt && e->rec.spare)
			return false;
	}
	return true;
}

// A node it hears believes a coordinator: one cut off from the coordinator, or that has not heard it again since, hears
// those that have (a node it hears heard one later than it took that one as absent, or one it does not know). It walks
// every node heard: once a poll period (tick), a take-over waiting that much more at most
bool Node::others_hear() const
{
	if (!run.req || told_.done)
		return false;
	for (const auto &[x, e] : ev.seen) {
		const int32_t c = e.rec.coordinator;
		if (!layout.is_node(x) || x == id || e.rec.request != told_.request || c < 0 || c == id || !ev.fresh(x, now))
			continue;
		if (!ev.absent(c, now) || now - e.rec.coordinator_age > ev.seen.at(c).asked + ev.timeout)
			return true;
	}
	return false;
}

// CatchUp: a checkpoint of its shard more than a step on, no farther than a node of the shard has come in the attempt
// (each value after it the shard's nodes made in the attempt: one later is the shard's progress, which no other shard's
// values follow)
int32_t Node::catch_up_target() const
{
	int32_t reach = NONE;
	for (int32_t x : graph.nodes_on(shard_, guests))
		if (const Entry *e = x == id ? nullptr : ev.fresh_entry(x, now);
		    e && e->rec.request == told_.request && e->rec.shard == shard_ && !e->rec.role && e->rec.attempt == told_.attempt)
			reach = std::max(reach, e->rec.cache);
	int32_t best = NONE;
	auto consider = [&](int32_t q, int32_t c) {
		if (q == shard_ && c > work.cache + 1 && c <= reach)
			best = std::max(best, c);
	};
	for (const auto &[r, q, c] : checkpoints)
		if (r == told_.request)
			consider(q, c);
	for (int32_t x : graph.nodes_on(shard_, guests))
		if (const Entry *e = x == id ? nullptr : ev.fresh_entry(x, now); e && e->rec.request == told_.request)
			for (const auto &[q, c] : e->rec.stored)
				consider(q, c);
	return best;
}

// TakeStart, CatchUp: a step under way too (its values may be gone with the steps the low watermark is past); the compute
// side leaves it as it restores (ComputeSide::restore), and its answers are of the KV cache version before
bool Node::take_kv_cache()
{
	if (work.snapshotting)
		return false;
	int32_t target = NONE;
	if (work.cache == NONE) {
		if (told_.attempt.start == EMPTY) {	// the empty KV cache: the compute side begins at position 0
			work.cache = work.since = EMPTY;
			return true;
		}
		target = told_.attempt.start;
	} else if ((target = catch_up_target()) == NONE)
		return false;
	const std::vector<char> *blob = snapshot_held(shard_, target);
	if (!blob) {
		if (checkpoints.count({ told_.request, shard_, target }) && work.reading != target) {
			work.reading = target;
			store.checkpoint_read(told_.request, shard_, target, true);
			return true;
		}
		return false;	// asked of the nodes that store it (wants)
	}
	work.version = ++version_counter;
	cmp.restore(told_.request, work.version, run.steps.end(target), std::vector<char>(*blob));
	net.log(std::format("node {}: takes X({}, {}) {}", id, shard_, target, work.cache == NONE ? "to start" : "to catch up"));
	work.cache = work.since = target;
	work.step.reset();
	work.reading = NONE;
	return true;
}

// Save: a checkpoint step's KV cache, once it is no earlier than the completed one, to its storage: one at a time, so
// the storage always has room for it
bool Node::save()
{
	if (work.step || work.snapshotting || work.cache < 0 || !putting.empty())
		return false;
	const int32_t c = work.cache;
	if (!checkpoint_step(run.steps, set.checkpoint_every, c) || c < told_.completed || checkpoints.count({ told_.request, shard_, c }))
		return false;
	work.snapshotting = true;
	cmp.snapshot(told_.request, work.version);
	return true;
}

bool Node::has_input(int32_t i, StepJob &job) const
{
	const int g = stage();
	job.request_id = told_.request;
	job.kv_cache_version = work.version;
	job.step = i;
	job.pos = run.steps.pos(i);
	job.T = run.steps.T(i);
	job.final = run.steps.final(i);
	if (g == 0) {
		job.tokens = step_tokens(i);
		if ((int)job.tokens.size() != job.T)
			return false;
	} else {
		const std::vector<char> *h = held(handed_name(g - 1, i));
		if (!h)
			return false;
		const int32_t T = int_at(*h, 0);
		if (T != job.T || h->size() < 4 + 4 * (size_t)T)
			return false;
		for (int32_t k = 0; k < T; k++)
			job.tokens.push_back(int_at(*h, 4 + 4 * (size_t)k));
		job.hidden.assign(h->begin() + 4 + 4 * (long)T, h->end());
	}
	if (graph.takes_rows(id, g)) {
		const std::vector<char> *r = held(rows_name(g, i));
		if (!r)
			return false;
		job.rows = *r;
	}
	return true;
}

bool Node::compute_step()
{
	if (work.step || work.snapshotting || loaded_ != shard_ || loading >= 0)
		return false;
	const int32_t i = work.cache + 1;
	if (i >= run.steps.L() || i > told_.watermark + set.steps_in_flight)
		return false;
	StepJob job;
	if (!has_input(i, job))
		return false;
	work.step.emplace();
	work.step->i = i;
	cmp.compute(std::move(job));
	return true;
}

// the all-reduce the step waits at: its sum if held, else every shard's part (at the head's, its own made first: its
// best, then those of the stages it gathers); in slices, the sum put together of its slices, else slice r of every
// shard's part (r: its rank), whose sum's slice the compute side gives back
bool Node::give_sums()
{
	if (!work.step || work.step->running || work.step->waiting < 0)
		return false;
	Step &s = *work.step;
	const uint8_t j = (uint8_t)s.waiting;
	const int sg = j == handoff_round ? stage() - 1 : stage();	// the stage whose parts these are
	const Name sum = sum_name(sg, j, s.i);
	if (const std::vector<char> *b = held(sum)) {
		s.running = true;
		s.waiting = -1;
		cmp.allreduce_in(told_.request, work.version, s.i, j, AllreduceInput::of_sum(std::vector<char>(*b)));
		return true;
	}
	if (sliced(sg, j, s.i)) {
		std::vector<const std::vector<char> *> slices;
		for (int k = 0; k < layout.P; k++)
			if (const std::vector<char> *b = held(slice_name(sum, k)))
				slices.push_back(b);
		if ((int)slices.size() == layout.P) {
			put(sum, join_slices(slices, round_bytes(sg, j, s.i).own));
			return true;
		}
		const int r = layout.rank(shard_);
		if (s.slicing >= 0 || held(slice_name(sum, r)))
			return false;
		std::vector<std::vector<char>> parts;
		for (int32_t q : graph.shards_of(sg)) {
			std::optional<std::vector<char>> b = slice_held(slice_name(part_name(q, j, s.i), r));
			if (!b)
				return false;
			parts.push_back(std::move(*b));
		}
		s.slicing = j;
		cmp.allreduce_in(told_.request, work.version, s.i, j, AllreduceInput::of_slice((uint32_t)r, std::move(parts)));
		return true;
	}
	if (j == head_round && !held(part_name(shard_, j, s.i))) {
		std::vector<char> mine = s.head_own;
		for (int32_t q : layout.head_served(shard_)) {
			const std::vector<char> *b = held(part_name(q, j, s.i));
			if (!b)
				return false;
			mine.insert(mine.end(), b->begin(), b->end());
		}
		work.values[part_name(shard_, j, s.i)] = std::move(mine);
	}
	std::vector<std::vector<char>> parts;
	for (int32_t q : graph.shards_of(sg)) {
		const std::vector<char> *b = held(part_name(q, j, s.i));
		if (!b)
			return false;
		parts.push_back(*b);
	}
	s.running = true;
	s.waiting = -1;
	cmp.allreduce_in(told_.request, work.version, s.i, j, AllreduceInput::of_partials(std::move(parts)));
	return true;
}

// Retains: the values of steps the low watermark is K past go; another shard's part once the node holds the sum, its
// own once it also finished the step (the sum is then what it holds, as its record says); a slice of a sum once it holds
// the sum (it cuts it of the sum); the request's checkpoints in
// storage but the completed one and later ones and the attempt's start; what it made for others once no one asked for a
// timeout
void Node::retain()
{
	const int32_t lo = told_.watermark - set.retention_steps;
	auto gone = [&](const Name &n) {
		switch (n.kind) {
		case Kind::handed:
		case Kind::rows: return n.step <= lo;
		case Kind::sum: return n.step <= lo || (n.slice >= 0 && held(sum_name(n.at, n.round, n.step)));
		case Kind::part:
			return n.step <= lo || (held(sum_name(layout.stage(n.at), n.round, n.step)) && (n.at != shard_ || work.cache >= n.step));
		default: return false;
		}
	};
	std::erase_if(work.values, [&](const auto &kv) { return gone(kv.first); });
	std::erase_if(coming, [&](const auto &kv) { return gone(kv.first); });
	std::erase_if(served, [&](const auto &kv) { return !kv.second.making && now - kv.second.used > ev.timeout; });
	if (told_.request == 0)
		return;
	for (auto it = checkpoints.begin(); it != checkpoints.end();) {
		const auto &[r, q, c] = *it;
		if (r == told_.request && !told_.done && (c >= told_.completed || c == told_.attempt.start))
			++it;
		else {
			store.checkpoint_drop(r, q, c);
			it = checkpoints.erase(it);
		}
	}
}

// what it was asked to make for others and can: made, or read of its storage; what it cannot make goes
void Node::serve_made()
{
	for (auto it = served.begin(); it != served.end();) {
		const Name &n = it->first;
		Served &s = it->second;
		bool keep = true;
		if (!s.made && !s.making)
			switch (n.kind) {
			case Kind::part:	// the head's part of its shard, of the last stage's output
				if (n.round != head_round || n.at != shard_ || layout.last_stage(shard_) || !run.req)
					keep = false;
				else if (work.heading == NONE && loaded_ == shard_ && loading < 0)
					if (const std::vector<char> *h = held(handed_name(graph.LAST(), n.step))) {
						const int32_t T = int_at(*h, 0);
						cmp.head(told_.request, n.step, std::vector<char>(h->begin() + 4 + 4 * (long)T, h->end()));
						work.heading = n.step;
					}
				break;
			case Kind::rows: {
				std::vector<int32_t> tokens;
				if (!layout.holds_tables(id, n.at) || !run.req)
					keep = false;
				else if (rows_tokens(n.at, n.step, tokens, nullptr)) {
					store.rows_read(told_.request, n.at, n.step, run.steps.T(n.step), std::move(tokens));
					s.making = true;
				}
				break;
			}
			case Kind::snapshot:
				if (n.by != id || !checkpoints.count({ told_.request, n.at, n.step }))
					keep = false;
				else {
					store.checkpoint_read(told_.request, n.at, n.step, false);
					s.making = true;
				}
				break;
			case Kind::weights:
				if (!stored_shards.count(n.at))
					keep = false;
				else {
					const uint64_t range = (uint64_t)set.range_kb * 1024, off = (uint64_t)n.step * range;
					const uint64_t total = cmp.shard_bytes(n.at);
					if (off >= total)
						keep = false;
					else {
						store.shard_read(n.at, n.step, off, (size_t)std::min(range, total - off));
						s.making = true;
					}
				}
				break;
			default: keep = false;
			}
		it = keep ? std::next(it) : served.erase(it);
	}
}

// ---- the compute side's answers

void Node::partial_out(uint64_t t, uint32_t epoch, uint32_t request_id, uint32_t version, int32_t step, uint32_t j,
		       std::vector<char> &&partial, size_t)
{
	now = std::max(now, t);
	if (epoch != load_epoch || request_id != told_.request || version != work.version || !work.step || work.step->i != step)
		return;
	Step &s = *work.step;
	if (j == handoff_round && stage() > 0 && partial.empty()) {	// the step waits for the stage before's handoff
		s.running = false;
		s.waiting = (int)j;
	} else if (j == handoff_round) {				// its own part of the handoff: the step goes on
		put(part_name(shard_, (uint8_t)j, step), std::move(partial));
	} else if (j == head_round) {
		s.head_own = std::move(partial);
		s.running = false;
		s.waiting = (int)j;
	} else {
		put(part_name(shard_, (uint8_t)j, step), std::move(partial));
		s.running = false;
		s.waiting = s.round = (int)j;
	}
	settle();
}

void Node::sum_out(uint64_t t, uint32_t epoch, uint32_t request_id, uint32_t version, int32_t step, uint32_t j, std::vector<char> &&sum)
{
	now = std::max(now, t);
	if (epoch != load_epoch || request_id != told_.request || version != work.version)
		return;
	const Name n = sum_name(j == handoff_round ? stage() - 1 : stage(), (uint8_t)j, step);
	if (work.step && work.step->i == step && work.step->slicing == (int)j) {	// the sum's slice of its rank
		work.step->slicing = -1;
		put(slice_name(n, layout.rank(shard_)), std::move(sum));
	} else
		put(n, std::move(sum));
	settle();
}

void Node::hidden_out(uint64_t t, uint32_t epoch, uint32_t request_id, uint32_t version, int32_t step, std::vector<char> &&hidden)
{
	now = std::max(now, t);
	if (epoch != load_epoch || request_id != told_.request || version != work.version)
		return;
	std::vector<int32_t> tokens;
	if (stage() == 0)
		tokens = step_tokens(step);
	else if (const std::vector<char> *h = held(handed_name(stage() - 1, step)))
		for (int32_t k = 0; k < int_at(*h, 0); k++)
			tokens.push_back(int_at(*h, 4 + 4 * (size_t)k));
	std::vector<char> b;
	put_int(b, (int32_t)tokens.size());
	for (int32_t tok : tokens)
		put_int(b, tok);
	b.insert(b.end(), hidden.begin(), hidden.end());
	put(handed_name(stage(), step), std::move(b));
	settle();
}

void Node::done(uint64_t t, uint32_t epoch, uint32_t request_id, uint32_t version, int32_t step, StepResult &&result)
{
	now = std::max(now, t);
	if (epoch != load_epoch || request_id != told_.request || version != work.version || !work.step || work.step->i != step)
		return;
	work.cache = step;
	work.step.reset();
	if (result.has_token && result.token != no_token) {
		std::vector<char> b;
		put_int(b, result.token);
		put(token_name(step), std::move(b));
	}
	settle();
}

void Node::head_made(uint64_t t, uint32_t epoch, uint32_t request_id, int32_t step, std::vector<char> &&argmax)
{
	now = std::max(now, t);
	if (epoch != load_epoch || request_id != told_.request)
		return;
	if (work.heading == step)
		work.heading = NONE;
	Served &s = served[part_name(shard_, head_round, step)];
	s.bytes = std::move(argmax);
	s.made = true;
	s.making = false;
	s.used = now;
	settle();
}

void Node::kv_cache_lost(uint64_t t, uint32_t epoch, uint32_t request_id, uint32_t version)
{
	now = std::max(now, t);
	if (epoch != load_epoch || request_id != told_.request || version != work.version)
		return;
	net.log(std::format("node {}: its KV cache is lost", id));
	drop_kv_cache();
	settle();
}

void Node::snapshot_ready(uint64_t t, uint32_t epoch, uint32_t request_id, uint32_t version, int32_t, std::vector<char> &&blob)
{
	now = std::max(now, t);
	if (epoch != load_epoch || request_id != told_.request || version != work.version || !work.snapshotting)
		return;
	work.snapshotting = false;
	Served &s = served[snapshot_name(shard_, work.cache, id)];
	s.bytes = blob;
	s.made = true;
	s.used = now;
	if (store.checkpoint_put(told_.request, shard_, work.cache, std::move(blob)))
		putting.insert({ told_.request, shard_, work.cache });
	settle();
}

void Node::loaded(uint64_t t, uint32_t epoch, bool ok)
{
	now = std::max(now, t);
	if (epoch != load_epoch)
		return;
	if (ok) {
		loaded_ = loading;
		net.log(std::format("node {}: ready on shard {}", id, loaded_));
	} else {
		stored_shards.erase(loading);	// pulled again, into its storage
	}
	loading = -1;
	settle();
}

// ---- the storage's answers

void Node::checkpoint_read_done(uint64_t t, uint32_t request_id, int32_t q, int32_t step, bool ok, std::vector<char> &&data)
{
	now = std::max(now, t);
	if (request_id != told_.request)
		return;
	if (q == shard_ && work.reading == step)
		work.reading = NONE;
	Served &s = served[snapshot_name(q, step, id)];
	s.making = false;
	s.used = now;
	if (ok) {
		s.bytes = std::move(data);
		s.made = true;
	} else
		checkpoints.erase({ request_id, q, step });
	settle();
}

void Node::checkpoint_written(uint64_t t, uint32_t request_id, int32_t q, int32_t step)
{
	now = std::max(now, t);
	putting.erase({ request_id, q, step });
	if (request_id == told_.request && !told_.done)
		checkpoints.insert({ request_id, q, step });
	else
		store.checkpoint_drop(request_id, q, step);
	settle();
}

void Node::shard_read_done(uint64_t t, int q, int r, bool ok, std::vector<char> &&data)
{
	now = std::max(now, t);
	Served &s = served[weights_name(q, r)];
	s.making = false;
	s.used = now;
	if (ok) {
		s.bytes = std::move(data);
		s.made = true;
	}
	settle();
}

void Node::shard_written(uint64_t t, int q, int r)
{
	now = std::max(now, t);
	if (pulled && pulled->q == q) {
		pulled->writing.erase(r);
		pulled->written.insert(r);
		if ((int32_t)pulled->written.size() == pulled->ranges) {
			store.shard_stored(q);
			stored_shards.insert(q);
			pulled.reset();
		}
	}
	settle();
}

void Node::rows_read_done(uint64_t t, uint32_t request_id, int g, int32_t step, bool ok, std::vector<char> &&data)
{
	now = std::max(now, t);
	if (request_id != told_.request)
		return;
	Served &s = served[rows_name(g, step)];
	s.making = false;
	s.used = now;
	if (ok) {
		s.bytes = std::move(data);
		s.made = true;
	}
	settle();
}

}	// namespace protocol
