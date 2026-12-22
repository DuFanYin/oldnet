#include "protocol/node.h"

#include <algorithm>
#include <cstring>
#include <format>

#include "protocol/reduce.h"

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
	: layout(l), set(s), id(id), net(n), cmp(c), store(st), graph(l), ev(ms_ns(s.failure_timeout_ms), l.N, std::max(s.requests_at_once, 1)),
	  lanes_((size_t)ev.lanes)
{
	for (int k = 0; k < ev.lanes; k++)
		lanes_[(size_t)k].k = k;
}

void Node::start(uint64_t t, Life life, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed)
{
	now = born = t;
	ev.life = life;
	stored_shards = std::set<int32_t>(stored.begin(), stored.end());
	for (const StoredCheckpoint &c : checkpointed)
		checkpoints.insert(c.id);
	shard_ = layout.home(id);
	period_at = t;
	settle();
}

Self Node::make_self() const
{
	Self s;
	s.shard = shard_;
	s.loaded = shard_loaded();
	s.role = role();
	s.spare = spare();
	s.coordinator = role_ ? id : coordinator();
	if (s.coordinator >= 0 && s.coordinator != id) {
		const Entry *e = ev.fresh_entry(s.coordinator, now);
		s.coordinator_age = e ? now - e->echo : ev.timeout;
	}
	return s;
}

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

uint64_t Node::Fetch::held_bytes() const
{
	uint64_t b = 0;
	for (const auto &[n, c] : coming)
		b += c.bytes.size();
	return b;
}

uint64_t Node::Give::held_bytes() const
{
	uint64_t b = 0;
	for (const auto &[n, s] : served)
		b += s.bytes.size();
	return b;
}

uint64_t Node::held_bytes() const
{
	uint64_t b = weights_in.held_bytes() + weights_out.held_bytes();
	if (role_ && role_->intake)
		b += role_->intake->fetch.held_bytes() + role_->intake->bytes.size();
	for (const Lane &l : lanes_)
		if (l.run) {
			const Run &r = *l.run;
			b += r.req_bytes.size() + 4 * r.tokens.size() + r.in.held_bytes() + r.out.held_bytes();
			for (const auto &[n, v] : r.work.values)
				b += v.size();
		}
	return b;
}

std::vector<int32_t> Node::preds() const
{
	std::vector<int32_t> out;
	const int32_t mine = order_of(id, layout.N);
	for (int32_t k = std::max(0, mine - set.order_asked); k < mine; k++)
		out.push_back(at_order(k, layout.N));
	return out;
}

int32_t Node::coordinator() const
{
	int32_t c = -1;
	for (const auto &[x, w] : coordinators)
		if (x != id && !ev.absent(x, now) && (c < 0 || order_of(x, layout.N) < order_of(c, layout.N)))
			c = x;
	return c;
}

int32_t Node::wished() const
{
	const int32_t c = role_ ? -1 : coordinator(), w = c >= 0 ? coordinators.at(c) : -1;
	return w >= 0 && w < layout.S ? w : shard_;
}

std::vector<int32_t> Node::mates() const
{
	std::vector<int32_t> out;
	for (int32_t x : graph.nodes_on(shard_, guests))
		if (const Entry *e = x == id ? nullptr : ev.fresh_entry(x, now); e && e->self.shard == shard_ && !e->self.role)
			out.push_back(x);
	return out;
}

const LaneRecord *Node::fresh_record(int32_t x, const Lane &l) const
{
	const Heard *h = ev.fresh_said(x, l.k, now);
	return !h ? nullptr : h->told.admission == l.told.admission ? &h->rec : &at_start;
}

bool Node::stores(const Lane &l, int32_t q, int32_t step) const
{
	return checkpoints.count(CheckpointId{ l.k, l.told.admission, q, step }) > 0;
}

Node::Lane *Node::lane_of_run(uint32_t run_no)
{
	for (Lane &l : lanes_)
		if (l.run && l.run->id.no == run_no)
			return &l;
	return nullptr;
}

Node::Lane *Node::lane_of_run(uint32_t epoch, uint32_t run_no)
{
	return epoch == load_epoch ? lane_of_run(run_no) : nullptr;
}

Node::Lane *Node::lane_of(const CheckpointId &c)
{
	Lane *l = c.lane >= 0 && c.lane < lanes() ? &lanes_[(size_t)c.lane] : nullptr;
	return l && l->run && l->told.admission == c.admission ? l : nullptr;
}

int Node::lane_of(const RequestId &r) const
{
	for (const Lane &l : lanes_)
		if (l.run && l.told.request() == r)
			return l.k;
	return -1;
}

// ---- what is held, and put

const std::vector<char> *Node::held(const Lane &l, const Name &n) const
{
	if (!l.run)
		return nullptr;
	const Run &run = *l.run;
	switch (n.kind) {
	case Kind::request: return run.req ? &run.req_bytes : nullptr;
	case Kind::token: {
		auto it = run.token_bytes.find(n.step);
		return it == run.token_bytes.end() ? nullptr : &it->second;
	}
	default: break;
	}
	if (auto it = run.out.served.find(n); it != run.out.served.end() && it->second.made)
		return &it->second.bytes;
	if (auto it = run.work.values.find(n); it != run.work.values.end())
		return &it->second;
	return nullptr;
}

// a slice it holds, or cut of the whole it holds: of a part, slice r of what it adds, its own bytes first if it is of
// rank r; of a sum, the own bytes of rank r and slice r of what is added (join_slices)
std::optional<std::vector<char>> Node::slice_held(const Lane &l, const Name &n) const
{
	if (const std::vector<char> *b = held(l, n))
		return *b;
	if (n.slice < 0 || (n.kind != Kind::part && n.kind != Kind::sum))
		return std::nullopt;
	Name whole = n;
	whole.slice = -1;
	const std::vector<char> *w = held(l, whole);
	if (!w)
		return std::nullopt;
	const int P = layout.P, r = n.slice;
	const AllreduceBytes a = round_bytes(l, n.kind == Kind::part ? layout.stage(n.at) : n.at, n.round, n.step);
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

// An all-reduce goes in slices where they end it sooner on a node's link up than the partial sums whole, by more than
// the trip they add: whole, a node gives its part to each of the stage's other shards (the handoff's: the next stage's);
// in slices, a slice of it to each, and its slice of the sum, the own bytes first, to each other. Only what is added,
// a word a slice at least; never the head's. Every node judges it alike: of the settings, the layout and the request
bool Node::sliced(const Lane &l, int sg, uint8_t j, int32_t i) const
{
	if (j == head_round)
		return false;
	const AllreduceBytes a = round_bytes(l, sg, j, i);
	return device::allreduce_in_slices(set.up_mbit, trip_ms(set), layout.P, a.own + a.added, a.own, j == handoff_round);
}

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

void Node::put(Lane &l, const Name &n, std::vector<char> &&bytes)
{
	Run &run = *l.run;
	switch (n.kind) {
	case Kind::request: {
		Request r;
		if (run.req || !decode_request(bytes, r) || r.id != l.told.request() || !fits((int)r.prompt.size(), r.n_gen, set.n_ctx))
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
	case Kind::snapshot: {
		Served &s = run.out.served[n];
		s.bytes = std::move(bytes);
		s.made = true;
		s.used = now;
		return;
	}
	default: run.work.values[n] = std::move(bytes); return;
	}
}

// a range of the shard it pulls: written into its storage
void Node::put_weights(const Name &n, std::vector<char> &&bytes)
{
	if (pulled && pulled->q == n.at && !pulled->written.count(n.step) && !pulled->writing.count(n.step)) {
		pulled->writing.insert(n.step);
		store.shard_write(n.at, n.step, (uint64_t)n.step * (uint64_t)set.range_kb * 1024, std::move(bytes));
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

// ---- what it does now

void Node::settle()
{
	while (next()) {
	}
	retain();
	for (Lane &l : lanes_)
		if (l.run)
			serve_made(l);
	serve_weights();
	self_ = make_self();
	for (Lane &l : lanes_)
		l.rec = make_record(l);
	if (role_) {			// what it just decided, told at once
		const std::set<int32_t> now_ = std::move(role_->poll_now);
		role_->poll_now.clear();
		for (int32_t x : now_)
			poll(x);
	}
	for (Lane &l : lanes_)
		if (l.run)
			give_awaited(l.run->out, &l);
	give_awaited(weights_out, nullptr);
	ask();
	drain();
}

// the asks it kept: each answered once it holds what was asked, or dropped a timeout after it came
void Node::give_awaited(Give &g, const Lane *l)
{
	for (auto it = g.awaited.begin(); it != g.awaited.end();) {
		const std::vector<char> *b = nullptr;
		std::optional<std::vector<char>> cut;
		if (l) {
			b = held(*l, it->first);
			if (!b && (cut = slice_held(*l, it->first)))
				b = &*cut;
		} else if (auto s = g.served.find(it->first); s != g.served.end() && s->second.made)
			b = &s->second.bytes;
		for (auto a = it->second.begin(); a != it->second.end();)
			if (b) {
				give(a->first, Ask{ it->first, a->second.off, a->second.len }, *b, a->second.echo);
				a = it->second.erase(a);
			} else if (now - a->second.at > ev.timeout)
				a = it->second.erase(a);
			else
				++a;
		it = it->second.empty() ? g.awaited.erase(it) : std::next(it);
	}
}

std::string Node::waits() const
{
	std::string s = std::format("node {}: shard {}{}", id, shard_, loaded_ == shard_ ? "" : " (not loaded)");
	if (role_)
		s += " (the coordinator)";
	auto fetching = [&](const Fetch &f) {
		for (const auto &[n, a] : f.asked)
			s += std::format("; asks {} of {} ({} nodes, {} quiet{})", n.str(), a.to, a.tries, a.quiet, a.len ? std::format(", window {}+{}", a.off, a.len) : "");
		for (const auto &[n, c] : f.coming)
			if (c.missing)
				s += std::format("; {} {} of {} pieces missing", n.str(), c.missing, c.have.size());
	};
	fetching(weights_in);
	if (role_ && role_->intake) {
		s += std::format("; takes request {} in", role_->intake->request.str());
		fetching(role_->intake->fetch);
	}
	for (const Lane &l : lanes_) {
		if (!l.run)
			continue;
		const Run &r = *l.run;
		s += std::format("; request {} (lane {}): cache {} attempt {}", r.id.request.str(), l.k, r.work.cache, r.work.attempt.number);
		if (!r.tokens.empty())
			s += std::format(", tokens of steps {} to {} ({})", r.tokens.begin()->first, r.tokens.rbegin()->first, r.tokens.size());
		if (r.work.step)
			s += std::format(", step {} {}{}", r.work.step->i, r.work.step->running ? "running" : "waiting",
					 r.work.step->waiting >= 0 ? std::format(" at all-reduce {}", r.work.step->waiting) : "");
		fetching(r.in);
	}
	return s;
}

bool Node::next()
{
	for (Lane &l : lanes_)					// Follow: a coordinator's too, of the KV cache it keeps
		if (l.run && follow(l))
			return true;
	if (role_) {
		const int32_t c = coordinator();		// StepDown: a coordinator before it in the order is heard
		if (c >= 0 && order_of(c, layout.N) < order_of(id, layout.N)) {
			net.log(std::format("node {}: steps down for {}", id, c));
			role_.reset();
			return true;
		}
		if (keeps_kv_cache() && leave_ok()) {		// LeaveKept
			drop_kv_caches();
			return true;
		}
		return admit();
	}
	if (take_over_ok()) {					// TakeOver
		net.log(std::format("node {}: takes the coordinator's role over", id));
		role_.emplace();
		role_->poll_at = (uint32_t)id;			// every node told at once: it is heard before another would take
		role_->poll_time = now;				// the role over
		for (int32_t x = 0; x < layout.N; x++)
			if (x != id)
				role_->poll_now.insert(x);
		counts_.take_overs++;
		return true;
	}
	if (const int32_t w = wished(); w != shard_ && leave_ok()) {	// Assign
		net.log(std::format("node {}: assigned shard {} (was {})", id, w, shard_));
		drop_kv_caches();
		shard_ = w;
		counts_.moves++;
		return true;
	}
	if (loaded_ != shard_)
		return load();
	for (Lane &l : lanes_)
		if (l.run && l.run->req && next_in(l))
			return true;
	return false;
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

// A lane is told of: what is of an admission before, or of a request done, goes whole (its run); a request in it has a run.
// The one place where a run begins and ends
void Node::tell(Lane &l, const Told &t)
{
	const Admission before = l.told.admission;
	l.told.join(t);
	if (l.told.admission == before && l.run.has_value() == l.told.live())
		return;
	if (l.run)
		cmp.forget(l.run->id.no);
	l.run.reset();
	l.rec = LaneRecord{};
	if (!l.told.live())
		return;
	Run &r = l.run.emplace();
	r.id = RunId{ ++run_counter, run_turn(l.told.admission.epoch, l.k), l.told.request() };
	r.work.attempt = l.told.attempt;
	r.work.version = ++version_counter;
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

void Node::drop_kv_caches()
{
	for (Lane &l : lanes_)
		if (l.run)
			drop_kv_cache(l);
}

bool Node::keeps_kv_cache() const
{
	return std::any_of(lanes_.begin(), lanes_.end(), [](const Lane &l) { return l.run && l.run->work.cache != NONE; });
}

bool Node::follow(Lane &l)
{
	Work &work = l.run->work;
	if (work.attempt >= l.told.attempt)
		return false;
	drop_kv_cache(l);
	work.attempt = l.told.attempt;
	work.values.clear();	// each value after the start is made again
	std::erase_if(l.run->in.coming, [](const auto &kv) { return kv.first.kind != Kind::request && kv.first.kind != Kind::token; });
	return true;
}

bool Node::load()
{
	if (loading >= 0 || shard_ < 0 || loaded_ == shard_)
		return false;
	if (stored_shards.count(shard_)) {
		drop_kv_caches();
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

// node x of its shard, by its record r of a lane, ranks before it there: a farther KV cache, then a lower id
bool Node::ranks_before(int32_t x, const LaneRecord &r, const Lane &l) const
{
	return r.cache > l.run->work.cache || (r.cache == l.run->work.cache && x < id);
}

// Spare: it can be spared. It is on no shard; or every lane's request lets it: its shard keeps a node that ranks
// before it there for good, so that the guard (leave_ok) lets it go, at once or a step after it stops. Of the nodes that
// go on, each but the one of the lowest id, while a lower one keeps up, in its attempt and a step behind it at most
// (one not yet told of the request at its start): that does not turn with each step, as which node is farther on does,
// so the nodes after it in the order and the requester judge it as it does. A node that does not go on (left behind,
// past the retention) computes no more: the rank stands, and any node that ranks before it spares it. With no request,
// its shard keeps a node of a lower id. Taking the role over, it keeps its KV caches until it may leave
bool Node::spare() const
{
	if (shard_ < 0)
		return true;
	const std::vector<int32_t> on = mates();
	if (std::none_of(lanes_.begin(), lanes_.end(), [](const Lane &l) { return l.run.has_value(); }))
		return std::any_of(on.begin(), on.end(), [&](int32_t x) { return x < id; });
	const int K = set.retention_steps;
	return std::all_of(lanes_.begin(), lanes_.end(), [&](const Lane &l) {
		if (!l.run)
			return true;
		const Work &w = l.run->work;
		const bool on_going = goes_on(w.attempt, w.cache, l.told, K);
		return std::any_of(on.begin(), on.end(), [&](int32_t x) {
			const LaneRecord *r = fresh_record(x, l);
			if (!r)
				return false;
			if (!on_going)
				return ranks_before(x, *r, l);
			return x < id && goes_on(r->attempt, r->cache, l.told, K) && r->attempt == w.attempt && r->cache >= w.cache - 1;
		});
	});
}

// LeaveOK, of every lane: it holds no KV cache of it, or a node of its shard ranks before it in it
bool Node::leave_ok() const
{
	if (!keeps_kv_cache())
		return true;
	const std::vector<int32_t> on = mates();
	return std::all_of(lanes_.begin(), lanes_.end(), [&](const Lane &l) {
		return !l.run || l.run->work.cache == NONE || std::any_of(on.begin(), on.end(), [&](int32_t x) {
			const LaneRecord *r = fresh_record(x, l);
			return r && ranks_before(x, *r, l);
		});
	});
}

// TakeOver: no coordinator believed (none heard, or each taken as absent), by it or by any node it hears (others_hear,
// as it found it at the last poll period), and it has listened; it can be spared; each of the nodes just before it in the
// order heard or absent, and unable to take the role itself. Whatever the requests: a coordinator is there between them
// too
bool Node::take_over_ok() const
{
	if (role_ || !listened || heard_by_others || coordinator() >= 0 || !spare())
		return false;
	for (int32_t x : preds()) {
		if (ev.absent(x, now))
			continue;
		const Entry *e = ev.fresh_entry(x, now);
		if (!e || (!e->self.role && e->self.spare))
			return false;
	}
	return true;
}

// A node it hears believes a coordinator: one cut off from the coordinator, or that has not heard it again since, hears
// those that have. It walks every node heard: once a poll period (tick), a take-over waiting that much more at most
bool Node::others_hear() const
{
	return std::any_of(ev.seen.begin(), ev.seen.end(), [&](const auto &s) {
		const auto &[x, e] = s;
		return layout.is_node(x) && x != id && e.self.coordinator != id && ev.fresh(x, now) && ev.follows_one_there(e, now);
	});
}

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
	if (g == 0) {
		job.tokens = step_tokens(l, i);
		if ((int)job.tokens.size() != job.T)
			return false;
	} else {
		const std::vector<char> *h = held(l, handed_name(l.told.request(), g - 1, i));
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
		const std::vector<char> *r = held(l, rows_name(l.told.request(), g, i));
		if (!r)
			return false;
		job.rows = *r;
	}
	return true;
}

bool Node::compute_step(Lane &l)
{
	Work &work = l.run->work;
	if (work.step || work.snapshotting || loaded_ != shard_ || loading >= 0)
		return false;
	const int32_t i = work.cache + 1;
	if (i >= l.run->steps.L() || i > l.told.watermark + set.steps_in_flight)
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
	const int sg = j == handoff_round ? stage() - 1 : stage();	// the stage whose parts these are
	const Name sum = sum_name(request, sg, j, s.i);
	if (const std::vector<char> *b = held(l, sum)) {
		s.running = true;
		s.waiting = -1;
		cmp.allreduce_in(l.run->id.no, work.version, s.i, j, AllreduceInput::of_sum(std::vector<char>(*b)));
		return true;
	}
	if (sliced(l, sg, j, s.i)) {
		std::vector<const std::vector<char> *> slices;
		for (int k = 0; k < layout.P; k++)
			if (const std::vector<char> *b = held(l, slice_name(sum, k)))
				slices.push_back(b);
		if ((int)slices.size() == layout.P) {
			put(l, sum, join_slices(slices, round_bytes(l, sg, j, s.i).own));
			return true;
		}
		const int r = layout.rank(shard_);
		if (s.slicing >= 0 || held(l, slice_name(sum, r)))
			return false;
		std::vector<std::vector<char>> parts;
		for (int32_t q : graph.shards_of(sg)) {
			std::optional<std::vector<char>> b = slice_held(l, slice_name(part_name(request, q, j, s.i), r));
			if (!b)
				return false;
			parts.push_back(std::move(*b));
		}
		s.slicing = j;
		cmp.allreduce_in(l.run->id.no, work.version, s.i, j, AllreduceInput::of_slice((uint32_t)r, std::move(parts)));
		return true;
	}
	if (j == head_round && !held(l, part_name(request, shard_, j, s.i))) {
		std::vector<char> mine = s.head_own;
		for (int32_t q : layout.head_served(shard_)) {
			const std::vector<char> *b = held(l, part_name(request, q, j, s.i));
			if (!b)
				return false;
			mine.insert(mine.end(), b->begin(), b->end());
		}
		work.values[part_name(request, shard_, j, s.i)] = std::move(mine);
	}
	std::vector<std::vector<char>> parts;
	for (int32_t q : graph.shards_of(sg)) {
		const std::vector<char> *b = held(l, part_name(request, q, j, s.i));
		if (!b)
			return false;
		parts.push_back(*b);
	}
	s.running = true;
	s.waiting = -1;
	cmp.allreduce_in(l.run->id.no, work.version, s.i, j, AllreduceInput::of_partials(std::move(parts)));
	return true;
}

// Retains: the values of steps the low watermark is K past go; another shard's part once the node holds the sum, its
// own once it also finished the step (the sum is then what it holds, as its record says); a slice of a sum once it holds
// the sum (it cuts it of the sum)
void Node::retain(Lane &l)
{
	const int32_t lo = l.told.watermark - set.retention_steps;
	auto gone = [&](const Name &n) {
		switch (n.kind) {
		case Kind::handed:
		case Kind::rows: return n.step <= lo;
		case Kind::sum: return n.step <= lo || (n.slice >= 0 && held(l, sum_name(n.request, n.at, n.round, n.step)));
		case Kind::part:
			return n.step <= lo || (held(l, sum_name(n.request, layout.stage(n.at), n.round, n.step)) &&
						(n.at != shard_ || l.run->work.cache >= n.step));
		default: return false;
		}
	};
	std::erase_if(l.run->work.values, [&](const auto &kv) { return gone(kv.first); });
	std::erase_if(l.run->in.coming, [&](const auto &kv) { return gone(kv.first); });
}

// what it made for others goes once no one asked for a timeout
void Node::expire(Give &g) const
{
	std::erase_if(g.served, [&](const auto &kv) { return !kv.second.making && now - kv.second.used > ev.timeout; });
}

// ... and of the checkpoints in its storage: of each lane's request, the completed one and later ones and the attempt's
// start; none of an admission before (a request over). One of a later admission than it is told of is of before this
// process: it stays until the lane is told of
void Node::retain()
{
	for (Lane &l : lanes_)
		if (l.run) {
			retain(l);
			expire(l.run->out);
		}
	expire(weights_out);
	for (auto it = checkpoints.begin(); it != checkpoints.end();) {
		const Told *t = it->lane >= 0 && it->lane < lanes() ? &lanes_[(size_t)it->lane].told : nullptr;
		if (t && (it->admission > t->admission ||
			  (it->admission == t->admission && !t->done && (it->step >= t->completed || it->step == t->attempt.start))))
			++it;
		else {
			store.checkpoint_drop(*it);
			it = checkpoints.erase(it);
		}
	}
}

// what it was asked to make for others and can: made, or read of its storage; what it cannot make goes
void Node::serve_made(Lane &l)
{
	Run &run = *l.run;
	const RequestId &request = l.told.request();
	for (auto it = run.out.served.begin(); it != run.out.served.end();) {
		const Name &n = it->first;
		Served &s = it->second;
		bool keep = true;
		if (!s.made && !s.making)
			switch (n.kind) {
			case Kind::part:	// the head's part of its shard, of the last stage's output
				if (n.round != head_round || n.at != shard_ || layout.last_stage(shard_) || !run.req)
					keep = false;
				else if (run.work.heading == NONE && loaded_ == shard_ && loading < 0)
					if (const std::vector<char> *h = held(l, handed_name(request, graph.LAST(), n.step))) {
						const int32_t T = int_at(*h, 0);
						cmp.head(run.id, n.step, std::vector<char>(h->begin() + 4 + 4 * (long)T, h->end()));
						run.work.heading = n.step;
					}
				break;
			case Kind::rows: {
				std::vector<int32_t> tokens;
				if (!layout.holds_tables(id, n.at) || !run.req)
					keep = false;
				else if (rows_tokens(l, n.at, n.step, tokens, nullptr)) {
					store.rows_read(run.id.no, n.at, n.step, run.steps.T(n.step), std::move(tokens));
					s.making = true;
				}
				break;
			}
			case Kind::snapshot:
				if (n.by != id || !stores(l, n.at, n.step))
					keep = false;
				else {
					store.checkpoint_read(CheckpointId{ l.k, l.told.admission, n.at, n.step }, false);
					s.making = true;
				}
				break;
			default: keep = false;
			}
		it = keep ? std::next(it) : run.out.served.erase(it);
	}
}

void Node::serve_weights()
{
	for (auto it = weights_out.served.begin(); it != weights_out.served.end();) {
		const Name &n = it->first;
		Served &s = it->second;
		bool keep = true;
		if (!s.made && !s.making) {
			const uint64_t range = (uint64_t)set.range_kb * 1024, off = (uint64_t)n.step * range, total = cmp.shard_bytes(n.at);
			keep = stored_shards.count(n.at) && off < total;
			if (keep) {
				store.shard_read(n.at, n.step, off, (size_t)std::min(range, total - off));
				s.making = true;
			}
		}
		it = keep ? std::next(it) : weights_out.served.erase(it);
	}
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
	const Name n = sum_name(l->told.request(), j == handoff_round ? stage() - 1 : stage(), (uint8_t)j, step);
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
	else if (const std::vector<char> *h = held(*l, handed_name(request, stage() - 1, step)))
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

void Node::head_made(uint64_t t, uint32_t epoch, uint32_t run_no, int32_t step, std::vector<char> &&argmax)
{
	now = std::max(now, t);
	Lane *l = lane_of_run(epoch, run_no);
	if (!l)
		return;
	if (l->run->work.heading == step)
		l->run->work.heading = NONE;
	Served &s = l->run->out.served[part_name(l->told.request(), shard_, head_round, step)];
	s.bytes = std::move(argmax);
	s.made = true;
	s.making = false;
	s.used = now;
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
	s.made = true;
	s.used = now;
	if (const CheckpointId c{ l->k, l->told.admission, shard_, work.cache }; store.checkpoint_put(c, std::move(blob)))
		putting.insert(c);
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

void Node::checkpoint_read_done(uint64_t t, const CheckpointId &c, bool ok, std::vector<char> &&data)
{
	now = std::max(now, t);
	Lane *l = lane_of(c);
	if (!l)
		return;
	if (c.shard == shard_ && l->run->work.reading == c.step)
		l->run->work.reading = NONE;
	Served &s = l->run->out.served[snapshot_name(l->told.request(), c.shard, c.step, id)];
	s.making = false;
	s.used = now;
	if (ok) {
		s.bytes = std::move(data);
		s.made = true;
	} else
		checkpoints.erase(c);
	settle();
}

void Node::checkpoint_written(uint64_t t, const CheckpointId &c)
{
	now = std::max(now, t);
	putting.erase(c);
	checkpoints.insert(c);		// of a request over meanwhile, it goes as it settles (retain)
	settle();
}

void Node::shard_read_done(uint64_t t, int q, int r, bool ok, std::vector<char> &&data)
{
	now = std::max(now, t);
	Served &s = weights_out.served[weights_name(q, r)];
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

void Node::rows_read_done(uint64_t t, uint32_t run_no, int g, int32_t step, bool ok, std::vector<char> &&data)
{
	now = std::max(now, t);
	Lane *l = lane_of_run(run_no);
	if (!l)
		return;
	Served &s = l->run->out.served[rows_name(l->told.request(), g, step)];
	s.making = false;
	s.used = now;
	if (ok) {
		s.bytes = std::move(data);
		s.made = true;
	}
	settle();
}

}	// namespace protocol
