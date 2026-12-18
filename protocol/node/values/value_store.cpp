// A request's values at this node (value_store.h).
#include "protocol/node/values/value_store.h"

#include <algorithm>

namespace protocol {

// ---- what is here whole

ValueStore::TokenIn ValueStore::set_token(int32_t step, int32_t token, uint64_t made, bool mine, uint64_t attempt, uint64_t now)
{
	TokenIn in;
	auto [it, fresh] = ys.try_emplace(step);
	HeldToken &t = it->second;
	in.fresh = fresh;
	if (fresh) {
		t.token = token;
		t.mine = mine;
		t.born = now;
	} else if (t.token != token) {
		in.wrong = true;
		in.had = t.token;
	}
	in.news = made && made == attempt && t.made != made;
	if (made > t.made)
		t.made = made;
	if (in.news) {
		t.mine = mine;
		t.born = now;
	}
	return in;
}

void ValueStore::came(const ValueName &n, Msg &&m, uint64_t now, const ValueRoles &r, int32_t shard)
{
	Dropping d(*this);
	for (const ValueName &p : r.stands_for(n))	// a sum stands for its partial sums
		if (p.at != shard)
			drop(p);
	const ValueStep s = value_header(m.h).step;
	Value v;
	v.data = std::move(m.data);
	v.pos = s.pos;
	v.T = s.T;
	v.final = s.final;
	v.again = s.again;
	v.born = now;
	put(n, std::move(v));
}

void ValueStore::made_here(const ValueName &n, uint64_t now)
{
	Value &v = held(n);
	if (!v.mine) {
		v.mine = true;
		v.born = now;
	}
}

void ValueStore::push_went(const ValueName &n, Destination d, uint64_t until)
{
	ValueDestinations &v = held(n).destinations;
	v.sent[d] = until;
	v.pushed.insert(d);
}

void ValueStore::carry_pushes(const ValueName &n, const ValueName &p)
{
	const Value *own = of(p);
	if (!own)
		return;
	Value &sum = held(n);
	if (sum.destinations.pushed.empty()) {
		sum.destinations.pushed = own->destinations.pushed;
		sum.destinations.out_ = own->destinations.out_;
	}
}

// Retain: a value stays until every shard's progress is retention_steps steps (a prompt's chunks: retention_chunks) past
// it, on every node, on a shard or not, whichever shard it was made or taken on: a value is the request's, of no shard,
// attempt or KV cache. Of what this node made: each all-reduce's sum, what its stage hands on, and its own latest partial
// sum (allreduce_done drops it at the next all-reduce's sum: the nodes it went to may still pull pieces of it after this
// node's step is done). What it took goes sooner, once the step it works from is past it (its KV cache's, or with none the
// start's it takes): the nodes that made it keep it.
// The head's values of no KV cache go by the last stage's steps alone (drop_head_values).
namespace {

// the last step a value of which can go when what is kept is kept `least` steps at least after `after`, and what is
// taken goes up to `done` (int64: top - keep is never out of range here)
int32_t last_step(int64_t after, int64_t least, int64_t done)
{
	return (int32_t)std::clamp<int64_t>(std::max(done, after - least), INT32_MIN, INT32_MAX);
}

} // namespace

// (only the steps a value of which can go are walked: up to the later of done and lowest_progress - the least a value is
// kept). A sum is made by every node of its stage (it adds the partial sums): kept as made, whoever added it.
void ValueStore::drop_outside_retention(int32_t low_watermark, int32_t done, int32_t M, const ValueRoles &r, const Settings &set)
{
	Dropping d(*this);
	erase_where(
		[&](const ValueName &n, const Value &v) {
			const bool made = v.mine || n.kind == v_sum;
			return r.goes_with_kv_cache(n) && (n.step <= low_watermark - set.retention_of(n.step, v.T, M) || (!made && n.step <= done));
		},
		last_step(low_watermark, std::min(set.retention_chunks, set.retention_steps), done));
	clear_where([&](const ValueName &n, ValueExchange &e) {
		if (e.incoming && n.kind != v_checkpoint && r.goes_with_kv_cache(n) && n.step <= done)
			e.incoming.reset();
	});
}

// The head's values of no KV cache, on a node of a stage before the last, whatever its KV cache: the last stage's input to
// the head goes once the last stage has done its step (it has the token then); this node's partial sum of the head
// stays as long as what it made (Retain)
void ValueStore::drop_head_values(int32_t top, int32_t M, const ValueRoles &r, const Settings &set)
{
	Dropping d(*this);
	erase_where(
		[&](const ValueName &n, const Value &v) {
			return !r.goes_with_kv_cache(n) && n.step <= (r.head_input(n) ? top : top - set.retention_of(n.step, v.T, M));
		},
		last_step(top, std::min({ set.retention_chunks, set.retention_steps, 0 }), top));
	clear_where([&](const ValueName &n, ValueExchange &e) {
		if (e.incoming && r.head_input(n) && n.step <= top)
			e.incoming.reset();
		if (!r.goes_with_kv_cache(n) && n.step <= top)
			e.promised.clear();
	});
}
void ValueStore::drop_values()
{
	erase_where([](const ValueName &, const Value &) { return true; });
	clear_where([](const ValueName &n, ValueExchange &e) {
		if (n.kind != v_checkpoint)
			e.incoming.reset();
	});
}

// Only partial sums go, and a step's names order by kind first: of each step, they are one range, walked alone (not
// every value kept, at every all-reduce)
void ValueStore::allreduce_done(int32_t step, uint32_t allreduce, int32_t shard, bool last_stage)
{
	Dropping d(*this);
	auto of = [&](const ValueName &n) { return n.allreduce == allreduce && n.step == step; };
	auto own_head = [&](const ValueName &n) { return ValueRoles::head_partial(n) && !last_stage; };
	for (auto s = steps_.begin(); s != steps_.end();) {
		Step &t = s->second;
		ValueName least;
		least.kind = v_partial;
		least.at = INT32_MIN;
		least.step = s->first;
		const size_t lo = (size_t)(std::lower_bound(t.names.begin(), t.names.end(), least) - t.names.begin());
		size_t k = lo, w = lo;
		for (; k < t.names.size() && t.names[k].kind == v_partial; k++) {
			const ValueName &n = t.names[k];
			if (!own_head(n) && (n.at == shard ? !of(n) : of(n))) {
				counted_out(n, *t.values[k]);
				continue;
			}
			if (w != k) {
				t.names[w] = t.names[k];
				t.values[w] = std::move(t.values[k]);
			}
			w++;
		}
		if (w != k) {
			for (; k < t.names.size(); k++, w++) {
				t.names[w] = t.names[k];
				t.values[w] = std::move(t.values[k]);
			}
			t.names.resize(w);
			t.values.resize(w);
		}
		s = t.names.empty() ? steps_.erase(s) : std::next(s);
	}
	clear_where([&](const ValueName &n, ValueExchange &e) {
		if (ValueRoles::of_allreduce(n) && n.allreduce == allreduce && n.step == step)
			e.incoming.reset();
	});
}
// ---- what it holds, counted

void ValueStore::counted_in(const ValueName &n, const Value &v)
{
	bytes_ += v.data.size();
	count_++;
	if ((v.mine || n.kind == v_sum) && n.allreduce != head_allreduce)
		made_of_[{ n.kind, n.at }]++;
	if (n.kind == v_hidden)
		hidden_.insert(std::lower_bound(hidden_.begin(), hidden_.end(), n), n);
	if (!watched_.empty() && n.step == watched_[0].n.step && n.allreduce == watched_[0].n.allreduce)
		for (Watched &w : watched_)
			if (w.n == n) {
				w.held = true;
				w.bytes = v.data.size();
			}
}

void ValueStore::counted_out(const ValueName &n, const Value &v, bool gone)
{
	if (gone && changes_ && tell_drops_)
		dropping_.push_back(n);
	bytes_ -= v.data.size();
	count_--;
	if ((v.mine || n.kind == v_sum) && n.allreduce != head_allreduce) {
		auto it = made_of_.find({ n.kind, n.at });
		if (--it->second == 0)
			made_of_.erase(it);
	}
	if (n.kind == v_hidden)
		hidden_.erase(std::lower_bound(hidden_.begin(), hidden_.end(), n));
	if (!watched_.empty() && n.step == watched_[0].n.step && n.allreduce == watched_[0].n.allreduce)
		for (Watched &w : watched_)
			if (w.n == n) {
				w.held = false;
				w.bytes = 0;
			}
}

void ValueStore::watch(std::vector<ValueName> &&names)
{
	watched_.clear();
	watched_.reserve(names.size());
	for (const ValueName &n : names) {
		const Value *v = of(n);
		watched_.push_back(Watched{ n, v != nullptr, v ? v->data.size() : 0 });
	}
}

const Value &ValueStore::put(const ValueName &n, Value &&v)
{
	Step &t = steps_[n.step];
	auto it = std::lower_bound(t.names.begin(), t.names.end(), n);
	const size_t k = (size_t)(it - t.names.begin());
	if (it != t.names.end() && *it == n) {	// in place of the one it had (where that one was)
		counted_out(n, *t.values[k], false);
		*t.values[k] = std::move(v);
	} else {
		t.names.insert(it, n);
		t.values.insert(t.values.begin() + (std::ptrdiff_t)k, std::make_unique<Value>(std::move(v)));
	}
	counted_in(n, *t.values[k]);
	return *t.values[k];
}

Value ValueStore::take(const ValueName &n)
{
	Dropping d(*this);
	auto s = steps_.find(n.step);
	Step &t = s->second;
	const size_t k = (size_t)(std::lower_bound(t.names.begin(), t.names.end(), n) - t.names.begin());
	Value v = std::move(*t.values[k]);
	counted_out(n, v);
	t.names.erase(t.names.begin() + (std::ptrdiff_t)k);
	t.values.erase(t.values.begin() + (std::ptrdiff_t)k);
	if (t.names.empty())
		steps_.erase(s);
	return v;
}

void ValueStore::drop(const ValueName &n)
{
	Dropping d(*this);
	if (has(n))
		take(n);
	drop_incoming(n);
}

// ---- what comes in pieces

ValueStore::PieceCame ValueStore::piece(const ValueName &n, Msg &m, const ReturnPath &from, uint64_t now,
						const Link &link)
{
	const bool bulk = ValueRoles::bulk(n);
	ValueExchange &e = ex(n);
	const bool fresh = !e.incoming;
	if (fresh)
		e.incoming.emplace();
	IncomingValue *k = &*e.incoming;
	if (bulk && !k->from.empty() && !k->came_from(m.h.src))
		return { PieceCame::Outcome::other_copy };
	if (bulk && !k->asked.rounds)	// its first: the burst its giver sends unasked
		k->burst((int)(m.h.part >> 16), link.burst_pieces(), now);
	if (bulk)	// the rest is asked the way it comes
		k->asked.via = from.via;
	const int passed = k->passed();
	auto newly_missing = [&] {
		if ((m.h.part & 0xffff) == parity_index && k->n_missing())
			return true;
		for (int i = std::max(passed, 0), p = k->passed(); i < p; i++)
			if (!k->has(i))
				return true;
		return false;
	};
	// In flight: what its first piece said of when all of it will have left its sender's link up (in turn)
	auto said_until = [&] {
		if (const int64_t ms = value_header(m.h).in_turn_ms; ms >= 0)
			k->until = std::max(k->until, now + (uint64_t)ms * 1000000);
	};
	switch (k->add(now, m.h.src, m, (size_t)link.datagram_max)) {
	case IncomingValue::PieceOutcome::wrong:
		if (fresh)
			drop_incoming(n);
		return { PieceCame::Outcome::wrong };
	case IncomingValue::PieceOutcome::again:
		said_until();
		return { PieceCame::Outcome::again, !bulk && newly_missing() };
	case IncomingValue::PieceOutcome::added: {
		said_until();
		if (bulk)
			return { PieceCame::Outcome::added, false, k->came((int)(m.h.part & 0xffff), now) };
		return { PieceCame::Outcome::added, newly_missing() };
	}
	case IncomingValue::PieceOutcome::whole:
		break;
	}
	m.data = k->whole();
	m.h.part = 0;
	drop_incoming(n);
	return { PieceCame::Outcome::whole };
}

void ValueStore::drop_incoming(const ValueName &n)
{
	auto it = exchanged_.find(n);
	if (it == exchanged_.end())
		return;
	it->second.incoming.reset();
	if (it->second.empty())
		exchanged_.erase(it);
}

void ValueStore::source_told(const ValueName &n, int src, uint64_t t)
{
	if (const ValueExchange *e = exchange(n); e && e->incoming && !e->incoming->from.empty() && e->incoming->from.begin()->first == src) {
		IncomingValue &k = *ex(n).incoming;
		k.asked.told = std::max(k.asked.told, t);
	}
}

void ValueStore::drop_checkpoints(const CheckpointRetention &kept)
{
	clear_where([&](const ValueName &n, ValueExchange &e) {
		if (e.incoming && n.kind == v_checkpoint && !kept.retains(n.step))
			e.incoming.reset();
	});
}

// ---- the promises

void ValueStore::promise(const ValueName &n, int x, bool ask, int32_t done, const ValueRoles &r)
{
	clear_where([&](const ValueName &p, ValueExchange &e) {
		if (r.goes_with_kv_cache(p) && p.step <= done)
			e.promised.clear();
	});
	bool &a = ex(n).promised[x];
	a = a || ask;
}

std::map<int, bool> ValueStore::take_promises(const ValueName &n)
{
	auto it = exchanged_.find(n);
	if (it == exchanged_.end())
		return {};
	std::map<int, bool> askers = std::move(it->second.promised);
	it->second.promised.clear();
	if (it->second.empty())
		exchanged_.erase(it);
	return askers;
}

void ValueStore::kv_cache_dropped(bool all, const ValueRoles &r)
{
	clear_where([&](const ValueName &p, ValueExchange &e) {
		if (all || r.goes_with_kv_cache(p))
			e.promised.clear();
	});
}

// ---- what the wait learned of each value

PullReply ValueStore::reply(const ValueName &n, int x) const
{
	const MissingValue *m = missing(n);
	if (!m)
		return (PullReply)0;
	auto a = m->answers.find(x);
	return a != m->answers.end() ? a->second : (PullReply)0;
}

bool ValueStore::answers_ask(const ValueName &grp, int x, const ValueRoles &r) const
{
	if (asked_of(grp) == x)
		return true;
	return std::any_of(exchanged_.begin(), exchanged_.end(),
			   [&](const auto &e) { return e.second.pull && e.second.pull->node == x && r.group(e.first) == grp; });
}

bool ValueStore::answer(const ValueName &n, int x, PullReply a, bool straight, uint64_t until)
{
	ValueExchange &e = ex(n);
	if (!e.answers)
		e.answers.emplace();
	MissingValue &m = *e.answers;
	if (a == PullReply::in_flight)
		m.in_flight_until = std::max(m.in_flight_until, until);
	else if (a == PullReply::has && straight)
		m.said_has.insert(x);
	auto [w, fresh] = m.answers.try_emplace(x, a);
	if (fresh || w->second != a) {	// a checkpoint's location that has not: the next asked at once (BulkPulling::checkpoint_asked)
		w->second = a;
		return true;
	}
	return false;
}

bool ValueStore::last_pull_over(const ValueName &t, int missing, bool came_from_it)
{
	PiecePull &f = *ex(t).pull;
	if (missing >= f.missing) {
		const bool same = missing == INT32_MAX && !f.again;
		if (!same)
			f.tried.insert(f.node);
		return same;
	}
	f.round = false;
	return came_from_it;
}

void ValueStore::round_done(const ValueName &t)
{
	PiecePull &f = pull_of(t);
	f.tried.clear();
	f.node = -1;
	f.again = false;
	f.round = true;
}

void ValueStore::pulling_from(const ValueName &t, int x, bool again, int missing, uint64_t now)
{
	PiecePull &f = pull_of(t);
	f.again = again;
	f.node = x;
	f.t = now;
	f.missing = missing;
}

void ValueStore::pieces_dropped(const ValueName &t)
{
	auto it = exchanged_.find(t);
	if (it == exchanged_.end())
		return;
	it->second.pull.reset();
	if (it->second.empty())
		exchanged_.erase(it);
}

void ValueStore::wait_changed(uint64_t now, const Settings &set)
{
	clear_where([&](const ValueName &, ValueExchange &e) {
		e.answers.reset();
		e.asked_of = -1;
		if (!e.incoming)	// pulled, still coming: its pull stays
			e.pull.reset();
		if (e.last_in && now - *e.last_in >= ms_ns(set.missing_timeout_ms))
			e.last_in.reset();
	});
}

// ---- The tokens

int32_t ValueStore::tokens_held(int32_t M) const
{
	if (M < 1)
		return 0;
	int32_t k = 0;
	for (auto it = ys.lower_bound(M - 1); it != ys.end() && it->first == M - 1 + k; ++it)
		k++;
	return k;
}

std::vector<int32_t> ValueStore::tokens_in_order(int32_t M) const
{
	std::vector<int32_t> out;
	for (int32_t k = 0, n = tokens_held(M); k < n; k++)
		out.push_back(token_of(M - 1 + k));
	return out;
}

}	// namespace protocol
