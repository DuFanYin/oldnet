// A request's values at this node as their giver (kept_values.h).
#include "protocol/node/kept_values.h"

#include <algorithm>

namespace protocol {

// ---- KeptValues

KeptValues::TokenIn KeptValues::set_token(int32_t step, int32_t token, uint64_t made, bool mine, uint64_t attempt, uint64_t now)
{
	TokenIn in;
	auto [it, fresh] = ys.try_emplace(step);
	KeptToken &t = it->second;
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

std::vector<ValueName> KeptValues::came(const ValueName &n, Msg &&m, uint64_t now, const ValueRoles &r, int32_t shard)
{
	std::vector<ValueName> stood;
	if (n.kind == V_SUM)
		for (const ValueName &p : r.stands_for(n))
			if (p.at != shard) {
				drop(p);
				stood.push_back(p);
			}
	const ValueStep s = value_step(m.h);
	Value v;
	v.data = std::move(m.data);
	v.pos = s.pos;
	v.T = s.T;
	v.final = s.final;
	v.again = s.again;
	v.born = now;
	put(n, std::move(v));
	return stood;
}

void KeptValues::made_here(const ValueName &n, uint64_t now)
{
	Value &v = kept(n);
	if (!v.mine) {
		v.mine = true;
		v.born = now;
	}
}

void KeptValues::push_went(const ValueName &n, Dest d, uint64_t until)
{
	ValueDestinations &v = kept(n).dest;
	v.sent[d] = until;
	v.pushed.insert(d);
}

void KeptValues::carry_pushes(const ValueName &n, const ValueName &p)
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
void KeptValues::trim(int32_t least_front, int32_t done, int32_t M, const ValueRoles &r, const Settings &set)
{
	erase_where(
		[&](const ValueName &n, const Value &v) {
			const bool made = v.mine || n.kind == V_SUM;
			return r.of_state(n) && (n.step <= least_front - set.kept_of(n.step, v.T, M) || (!made && n.step <= done));
		},
		last_step(least_front, std::min(set.chunks_kept, set.steps_kept), done));
}

// The head's values of no state, on a node of a stage before the last, whatever its state: the last stage's input to
// the head goes once the last stage has done its step (it has the token then); this node's partial sum of the head
// stays as long as what it made (Keep)
void KeptValues::trim_heads(int32_t top, int32_t M, const ValueRoles &r, const Settings &set)
{
	erase_where(
		[&](const ValueName &n, const Value &v) {
			return !r.of_state(n) && n.step <= (r.head_input(n) ? top : top - set.kept_of(n.step, v.T, M));
		},
		last_step(top, std::min({ set.chunks_kept, set.steps_kept, 0 }), top));
}

void KeptValues::drop_values()
{
	erase_where([](const ValueName &, const Value &) { return true; });
}

// Only partial sums go, and a step's names order by kind first: of each step, they are one range, walked alone (not
// every value kept, at every all-reduce)
void KeptValues::allreduce_done(int32_t step, uint32_t allreduce, int32_t shard, bool last_stage)
{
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
}

// ---- what it holds, counted

void KeptValues::counted_in(const ValueName &n, const Value &v)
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

void KeptValues::counted_out(const ValueName &n, const Value &v)
{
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

void KeptValues::watch(std::vector<ValueName> &&names)
{
	watched_.clear();
	watched_.reserve(names.size());
	for (const ValueName &n : names) {
		const Value *v = of(n);
		watched_.push_back(Watched{ n, v != nullptr, v ? v->data.size() : 0 });
	}
}

const Value &KeptValues::put(const ValueName &n, Value &&v)
{
	Step &t = steps_[n.step];
	auto it = std::lower_bound(t.names.begin(), t.names.end(), n);
	const size_t k = (size_t)(it - t.names.begin());
	if (it != t.names.end() && *it == n) {	// in place of the one it had (where that one was)
		counted_out(n, *t.vals[k]);
		*t.vals[k] = std::move(v);
	} else {
		t.names.insert(it, n);
		t.vals.insert(t.vals.begin() + (std::ptrdiff_t)k, std::make_unique<Value>(std::move(v)));
	}
	counted_in(n, *t.vals[k]);
	return *t.vals[k];
}

Value KeptValues::take(const ValueName &n)
{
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

void KeptValues::drop(const ValueName &n)
{
	if (has(n))
		take(n);
}

// ---- Promises

void Promises::promise(const ValueName &n, int x, bool ask, int32_t done, const ValueRoles &r)
{
	std::erase_if(promised, [&](const auto &p) { return r.of_state(p.first) && p.first.step <= done; });
	bool &a = promised[n][x];
	a = a || ask;
}

std::map<int, bool> Promises::take(const ValueName &n)
{
	auto p = promised.find(n);
	if (p == promised.end())
		return {};
	std::map<int, bool> askers = std::move(p->second);
	promised.erase(p);
	return askers;
}

void Promises::state_dropped(bool all, const ValueRoles &r)
{
	std::erase_if(promised, [&](const auto &p) { return all || r.of_state(p.first); });
}

void Promises::trim_heads(int32_t top, const ValueRoles &r)
{
	std::erase_if(promised, [&](const auto &p) { return !r.of_state(p.first) && p.first.step <= top; });
}

// ---- LateReceivers

std::vector<int> LateReceivers::pushed_to(const std::vector<int> &takers, uint64_t now) const
{
	std::vector<int> shown;
	for (const auto &[x, u] : push_to)
		if (now < u && std::find(takers.begin(), takers.end(), x) != takers.end())
			shown.push_back(x);
	return shown;
}

bool LateReceivers::late(int x, uint64_t now, uint64_t until)
{
	uint64_t &u = push_to[x];
	const bool fresh = now >= u;
	u = until;
	return fresh;
}

}	// namespace protocol
