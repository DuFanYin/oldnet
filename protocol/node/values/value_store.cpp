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
	if (fresh) {	// the run it ends, begins or joins
		auto after = runs.upper_bound(step);
		int32_t first = step, end = step + 1;
		if (after != runs.end() && after->first == end) {
			end = after->second;
			after = runs.erase(after);
		}
		if (after != runs.begin() && std::prev(after)->second == step)
			std::prev(after)->second = end;
		else
			runs.emplace_hint(after, first, end);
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
	v.data = bytes_of(std::move(m.data));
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

// Retain: a value stays until every shard's progress is retention_steps steps (a prompt's chunks: retention_chunks) past
// it, on every node, on a shard or not, whichever shard it was made or taken on: a value is the request's, of no shard,
// attempt or KV cache. Of what this node made: each all-reduce's sum, what its stage hands on, its partial sums of the
// handoff (the next stage adds them, and this node never holds their sum), and its own latest other partial sum
// (allreduce_done drops it at the next all-reduce's sum: the nodes it went to may still pull pieces of it after this
// node's step is done). What it took goes sooner, once the step it works from is past it (its KV cache's, or with none the
// start's it takes): the nodes that made it keep it.
// The head's values of no KV cache go by the last stage's steps alone (drop_head_values).
namespace {

// the last step a value of which can go when what is kept is kept `least` steps at least after `after`, and what is
// taken goes up to `done` (int64: last_stage_progress - keep is never out of range here)
int32_t last_droppable_step(int64_t after, int64_t least, int64_t done)
{
	return (int32_t)std::clamp<int64_t>(std::max(done, after - least), INT32_MIN, INT32_MAX);
}

} // namespace

// (only the steps a value of which can go are walked: up to the later of done and low_watermark - the least a value is
// kept). A sum is made by every node of its stage (it adds the partial sums): kept as made, whoever added it.
void ValueStore::drop_outside_retention(int32_t low_watermark, int32_t done, int32_t M, const ValueRoles &r, const Settings &set)
{
	const int32_t last = last_droppable_step(low_watermark, std::min(set.retention_chunks, set.retention_steps), done);
	const RetentionWalk now{ low_watermark, done, M, r.shard() };
	if (walked == now && least_kept_since > last)
		return;
	walked = now;
	least_kept_since = INT32_MAX;
	Dropping d(*this);
	erase_where(
		[&](const ValueName &n, const Value &v) {
			const bool made = v.mine || n.kind == v_sum;
			return r.behind_kv_cache(n, low_watermark - set.retention_of(n.step, v.T, M)) || (!made && r.behind_kv_cache(n, done));
		},
		last);
}

// The head's values of no KV cache, on a node of a stage before the last, whatever its KV cache: the last stage's input to
// the head goes once the last stage has done its step (it has the token then); this node's partial sum of the head
// stays as long as what it made (Retain)
void ValueStore::drop_head_values(int32_t last_stage_progress, int32_t M, const ValueRoles &r, const Settings &set)
{
	Dropping d(*this);
	erase_where(
		[&](const ValueName &n, const Value &v) {
			return r.head_past(n, r.head_input(n) ? last_stage_progress : last_stage_progress - set.retention_of(n.step, v.T, M));
		},
		last_droppable_step(last_stage_progress, std::min({ set.retention_chunks, set.retention_steps, 0 }), last_stage_progress));
}
void ValueStore::drop_values()
{
	erase_where([](const ValueName &, const Value &) { return true; });
}

// Only partial sums go, and a step's names order by kind first: of each step, they are one range, walked alone (not
// every value kept, at every all-reduce)
void ValueStore::allreduce_done(int32_t step, uint32_t allreduce, int32_t shard, bool last_stage)
{
	Dropping d(*this);
	auto of = [&](const ValueName &n) { return n.allreduce == allreduce && n.step == step; };
	// of no all-reduce of its stage's: its partial sums of the head on a stage before the last, its own of the handoff
	auto own_head = [&](const ValueName &n) { return (ValueRoles::head_partial(n) && !last_stage) || (ValueRoles::handoff_partial(n) && n.at == shard); };
	for (auto s = steps.begin(); s != steps.end();) {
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
		s = t.names.empty() ? steps.erase(s) : std::next(s);
	}
}
// ---- what it holds, counted

void ValueStore::counted_in(const ValueName &n, const Value &v)
{
	bytes_ += v.data->size();
	count++;
	if ((v.mine || n.kind == v_sum) && n.allreduce != head_allreduce)
		made_of_[made_on(n)]++;
	if (n.kind == v_hidden)
		hidden.insert(std::lower_bound(hidden.begin(), hidden.end(), n), n);
	if (!watched.empty() && n.step == watched[0].n.step && n.allreduce == watched[0].n.allreduce)
		for (Watched &w : watched)
			if (w.n == n) {
				w.held = true;
				w.bytes = v.data->size();
			}
}

void ValueStore::counted_out(const ValueName &n, const Value &v, bool gone)
{
	outs_++;
	if (gone && changes && tell_drops_)
		dropping.push_back(n);
	bytes_ -= v.data->size();
	count--;
	if ((v.mine || n.kind == v_sum) && n.allreduce != head_allreduce) {
		auto it = made_of_.find(made_on(n));
		if (--it->second == 0)
			made_of_.erase(it);
	}
	if (n.kind == v_hidden)
		hidden.erase(std::lower_bound(hidden.begin(), hidden.end(), n));
	if (!watched.empty() && n.step == watched[0].n.step && n.allreduce == watched[0].n.allreduce)
		for (Watched &w : watched)
			if (w.n == n) {
				w.held = false;
				w.bytes = 0;
			}
}

void ValueStore::watch(std::vector<ValueName> &&names)
{
	watched.clear();
	watched.reserve(names.size());
	for (const ValueName &n : names) {
		const Value *v = of(n);
		watched.push_back(Watched{ n, v != nullptr, v ? v->data->size() : 0 });
	}
}

const Value &ValueStore::put(const ValueName &n, Value &&v)
{
	v.instance = ++instances;
	least_kept_since = std::min(least_kept_since, n.step);
	Step &t = steps[n.step];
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
	auto s = steps.find(n.step);
	Step &t = s->second;
	const size_t k = (size_t)(std::lower_bound(t.names.begin(), t.names.end(), n) - t.names.begin());
	Value v = std::move(*t.values[k]);
	counted_out(n, v);
	t.names.erase(t.names.begin() + (std::ptrdiff_t)k);
	t.values.erase(t.values.begin() + (std::ptrdiff_t)k);
	if (t.names.empty())
		steps.erase(s);
	return v;
}

void ValueStore::drop(const ValueName &n)
{
	Dropping d(*this);
	if (has(n))
		take(n);
}

// ---- The tokens

int32_t ValueStore::tokens_held(int32_t M) const
{
	if (M < 1)
		return 0;
	auto it = runs.upper_bound(M - 1);
	if (it == runs.begin())
		return 0;
	--it;
	return it->second > M - 1 ? it->second - (M - 1) : 0;
}

std::vector<int32_t> ValueStore::tokens_in_order(int32_t M) const
{
	std::vector<int32_t> out;
	for (int32_t k = 0, n = tokens_held(M); k < n; k++)
		out.push_back(token_of(M - 1 + k));
	return out;
}

}	// namespace protocol
