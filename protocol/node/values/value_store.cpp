// A request's values at this node (value_store.h).
#include "protocol/node/values/value_store.h"

#include <algorithm>

namespace protocol {

// ---- what is here whole

ValueStore::TokenIn ValueStore::set_token(int32_t step, int32_t token, uint64_t made, bool mine, uint64_t attempt, uint64_t now)
{
	TokenIn in;
	auto [it, fresh] = ys.try_emplace(step);
	KeptToken &t = it->second;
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
	Value &v = kept(n);
	if (!v.mine) {
		v.mine = true;
		v.born = now;
	}
}

void ValueStore::push_went(const ValueName &n, Dest d, uint64_t until)
{
	ValueDestinations &v = kept(n).dest;
	v.sent[d] = until;
	v.pushed.insert(d);
}

void ValueStore::carry_pushes(const ValueName &n, const ValueName &p)
{
	const Value *own = of(p);
	if (!own)
		return;
	Value &sum = kept(n);
	if (sum.dest.pushed.empty()) {
		sum.dest.pushed = own->dest.pushed;
		sum.dest.out_ = own->dest.out_;
	}
}

// Keep (the window): a value stays until every shard's front is steps_kept steps (a prompt's chunks: chunks_kept) past
// it, on every node, on a shard or not, whichever shard it was made or taken on: a value is the request's, of no shard,
// attempt or state. Of what this node made: each all-reduce's sum, what its stage hands on, and its own latest partial
// sum (allreduce_done drops it at the next all-reduce's sum: the nodes it went to may still pull pieces of it after this
// node's step is done). What it took goes sooner, once the step it works from is past it (its state's, or with none the
// start's it takes): the nodes that made it keep it.
// The head's values of no state go by the last stage's steps alone (trim_heads).
namespace {

// the last step a value of which can go when what is kept is kept `least` steps at least after `after`, and what is
// taken goes up to `done` (int64: top - keep is never out of range here)
int32_t last_step(int64_t after, int64_t least, int64_t done)
{
	return (int32_t)std::clamp<int64_t>(std::max(done, after - least), INT32_MIN, INT32_MAX);
}

} // namespace

// (only the steps a value of which can go are walked: up to the later of done and least_front - the least a value is
// kept). A sum is made by every node of its stage (it adds the partial sums): kept as made, whoever added it.
void ValueStore::trim(int32_t least_front, int32_t done, int32_t M, const ValueRoles &r, const Settings &set)
{
	Dropping d(*this);
	erase_where(
		[&](const ValueName &n, const Value &v) {
			const bool made = v.mine || n.kind == V_SUM;
			return r.of_state(n) && (n.step <= least_front - set.kept_of(n.step, v.T, M) || (!made && n.step <= done));
		},
		last_step(least_front, std::min(set.chunks_kept, set.steps_kept), done));
	clear_where([&](const ValueName &n, ValueExchange &e) {
		if (e.coming && n.kind != V_CHECKPOINT && r.of_state(n) && n.step <= done)
			e.coming.reset();
	});
}

// The head's values of no state, on a node of a stage before the last, whatever its state: the last stage's input to
// the head goes once the last stage has done its step (it has the token then); this node's partial sum of the head
// stays as long as what it made (Keep)
void ValueStore::trim_heads(int32_t top, int32_t M, const ValueRoles &r, const Settings &set)
{
	Dropping d(*this);
	erase_where(
		[&](const ValueName &n, const Value &v) {
			return !r.of_state(n) && n.step <= (r.head_input(n) ? top : top - set.kept_of(n.step, v.T, M));
		},
		last_step(top, std::min({ set.chunks_kept, set.steps_kept, 0 }), top));
	clear_where([&](const ValueName &n, ValueExchange &e) {
		if (e.coming && r.head_input(n) && n.step <= top)
			e.coming.reset();
		if (!r.of_state(n) && n.step <= top)
			e.promised.clear();
	});
}
void ValueStore::drop_values()
{
	erase_where([](const ValueName &, const Value &) { return true; });
	clear_where([](const ValueName &n, ValueExchange &e) {
		if (n.kind != V_CHECKPOINT)
			e.coming.reset();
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
		least.kind = V_PARTIAL;
		least.at = INT32_MIN;
		least.step = s->first;
		const size_t lo = (size_t)(std::lower_bound(t.names.begin(), t.names.end(), least) - t.names.begin());
		size_t k = lo, w = lo;
		for (; k < t.names.size() && t.names[k].kind == V_PARTIAL; k++) {
			const ValueName &n = t.names[k];
			if (!own_head(n) && (n.at == shard ? !of(n) : of(n))) {
				counted_out(n, *t.vals[k]);
				continue;
			}
			if (w != k) {
				t.names[w] = t.names[k];
				t.vals[w] = std::move(t.vals[k]);
			}
			w++;
		}
		if (w != k) {
			for (; k < t.names.size(); k++, w++) {
				t.names[w] = t.names[k];
				t.vals[w] = std::move(t.vals[k]);
			}
			t.names.resize(w);
			t.vals.resize(w);
		}
		s = t.names.empty() ? steps_.erase(s) : std::next(s);
	}
	clear_where([&](const ValueName &n, ValueExchange &e) {
		if (ValueRoles::of_allreduce(n) && n.allreduce == allreduce && n.step == step)
			e.coming.reset();
	});
}
// ---- what it holds, counted

void ValueStore::counted_in(const ValueName &n, const Value &v)
{
	bytes_ += v.data.size();
	count_++;
	if ((v.mine || n.kind == V_SUM) && n.allreduce != HEAD_ALLREDUCE)
		made_of_[{ n.kind, n.at }]++;
	if (n.kind == V_HIDDEN)
		hidden_.insert(std::lower_bound(hidden_.begin(), hidden_.end(), n), n);
	if (!watched_.empty() && n.step == watched_[0].n.step && n.allreduce == watched_[0].n.allreduce)
		for (Watched &w : watched_)
			if (w.n == n) {
				w.kept = true;
				w.bytes = v.data.size();
			}
}

void ValueStore::counted_out(const ValueName &n, const Value &v, bool gone)
{
	if (gone && changes_ && tell_drops_)
		dropping_.push_back(n);
	bytes_ -= v.data.size();
	count_--;
	if ((v.mine || n.kind == V_SUM) && n.allreduce != HEAD_ALLREDUCE) {
		auto it = made_of_.find({ n.kind, n.at });
		if (--it->second == 0)
			made_of_.erase(it);
	}
	if (n.kind == V_HIDDEN)
		hidden_.erase(std::lower_bound(hidden_.begin(), hidden_.end(), n));
	if (!watched_.empty() && n.step == watched_[0].n.step && n.allreduce == watched_[0].n.allreduce)
		for (Watched &w : watched_)
			if (w.n == n) {
				w.kept = false;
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
		counted_out(n, *t.vals[k], false);
		*t.vals[k] = std::move(v);
	} else {
		t.names.insert(it, n);
		t.vals.insert(t.vals.begin() + (std::ptrdiff_t)k, std::make_unique<Value>(std::move(v)));
	}
	counted_in(n, *t.vals[k]);
	return *t.vals[k];
}

Value ValueStore::take(const ValueName &n)
{
	Dropping d(*this);
	auto s = steps_.find(n.step);
	Step &t = s->second;
	const size_t k = (size_t)(std::lower_bound(t.names.begin(), t.names.end(), n) - t.names.begin());
	Value v = std::move(*t.vals[k]);
	counted_out(n, v);
	t.names.erase(t.names.begin() + (std::ptrdiff_t)k);
	t.vals.erase(t.vals.begin() + (std::ptrdiff_t)k);
	if (t.names.empty())
		steps_.erase(s);
	return v;
}

void ValueStore::drop(const ValueName &n)
{
	Dropping d(*this);
	if (has(n))
		take(n);
	drop_coming(n);
}

// ---- what comes in pieces

ValueStore::PieceCame ValueStore::piece(const ValueName &n, Msg &m, const ReturnPath &from, uint64_t now,
						const Link &link)
{
	const bool bulk = ValueRoles::bulk(n);
	ValueExchange &e = ex(n);
	const bool fresh = !e.coming;
	if (fresh)
		e.coming.emplace();
	IncomingValue *k = &*e.coming;
	if (bulk && !k->from.empty() && !k->came_from(m.h.src))
		return { PieceCame::OTHER_COPY };
	if (bulk && !k->asked.rounds)	// its first: the burst its giver sends unasked
		k->burst((int)(m.h.part >> 16), link.burst_pieces(), now);
	if (bulk)	// the rest is asked the way it comes
		k->asked.via = from.via;
	const int passed = k->passed();
	auto newly_lost = [&] {
		if ((m.h.part & 0xffff) == PARITY && k->lost())
			return true;
		for (int i = std::max(passed, 0), p = k->passed(); i < p; i++)
			if (!k->has(i))
				return true;
		return false;
	};
	// On its way: what its first piece said of when all of it will have left its sender's link up (in turn)
	auto said_until = [&] {
		if (const int64_t ms = value_header(m.h).in_turn_ms; ms >= 0)
			k->until = std::max(k->until, now + (uint64_t)ms * 1000000);
	};
	switch (k->add(now, m.h.src, m, (size_t)link.datagram_max)) {
	case IncomingValue::WRONG:
		if (fresh)
			drop_coming(n);
		return { PieceCame::WRONG };
	case IncomingValue::AGAIN:
		said_until();
		return { PieceCame::AGAIN, !bulk && newly_lost() };
	case IncomingValue::NEW: {
		said_until();
		if (bulk)
			return { PieceCame::NEW, false, k->came((int)(m.h.part & 0xffff), now) };
		return { PieceCame::NEW, newly_lost() };
	}
	case IncomingValue::WHOLE:
		break;
	}
	m.data = k->whole();
	m.h.part = 0;
	drop_coming(n);
	return { PieceCame::WHOLE };
}

void ValueStore::drop_coming(const ValueName &n)
{
	auto it = exchanged_.find(n);
	if (it == exchanged_.end())
		return;
	it->second.coming.reset();
	if (it->second.empty())
		exchanged_.erase(it);
}

void ValueStore::giver_told(const ValueName &n, int src, uint64_t t)
{
	if (const ValueExchange *e = exchange(n); e && e->coming && !e->coming->from.empty() && e->coming->from.begin()->first == src) {
		IncomingValue &k = *ex(n).coming;
		k.asked.told = std::max(k.asked.told, t);
	}
}

void ValueStore::drop_checkpoints(const CheckpointsKept &kept)
{
	clear_where([&](const ValueName &n, ValueExchange &e) {
		if (e.coming && n.kind == V_CHECKPOINT && !kept.keeps(n.step))
			e.coming.reset();
	});
}

// ---- the promises

void ValueStore::promise(const ValueName &n, int x, bool ask, int32_t done, const ValueRoles &r)
{
	clear_where([&](const ValueName &p, ValueExchange &e) {
		if (r.of_state(p) && p.step <= done)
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

void ValueStore::state_dropped(bool all, const ValueRoles &r)
{
	clear_where([&](const ValueName &p, ValueExchange &e) {
		if (all || r.of_state(p))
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
	if (a == COMING)
		m.coming_until = std::max(m.coming_until, until);
	else if (a == HAS && straight)
		m.said_has.insert(x);
	auto [w, fresh] = m.answers.try_emplace(x, a);
	if (fresh || w->second != a) {	// a checkpoint's holder that has not: the next asked at once (BulkPulling::checkpoint_asked)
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
		if (!e.coming)	// pulled, still coming: its pull stays
			e.pull.reset();
		if (e.last_in && now - *e.last_in >= ms_ns(set.quiet_ms))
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
