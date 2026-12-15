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
	Value v;
	v.data = std::move(m.data);
	v.pos = m.h.pos;
	v.T = m.h.T;
	v.final = (m.h.flags & FINAL) != 0;
	v.again = (m.h.flags & AGAIN) != 0;
	v.born = now;
	put(n, std::move(v));
	return stood;
}

void KeptValues::values_given(int32_t step, std::vector<SnapshotValue> &&given, uint64_t now)
{
	for (SnapshotValue &x : given) {
		if (x.n.step > step || vals.count(x.n))
			continue;
		Value v;
		v.data = std::move(x.data);
		v.pos = x.pos;
		v.T = x.T;
		v.final = x.final;
		v.again = x.again;
		v.mine = true;
		v.born = now;
		put(x.n, std::move(v));
	}
}

void KeptValues::made_here(const ValueName &n, uint64_t now)
{
	Value &v = vals.at(n);
	if (!v.mine) {
		v.mine = true;
		v.born = now;
	}
}

void KeptValues::push_went(const ValueName &n, Dest d, uint64_t until)
{
	Value &v = vals.at(n);
	v.sent[d] = until;
	v.pushed.insert(d);
}

void KeptValues::carry_pushes(const ValueName &n, const ValueName &p)
{
	auto own = vals.find(p);
	if (own == vals.end())
		return;
	Value &sum = vals.at(n);
	if (sum.pushed.empty()) {
		sum.pushed = own->second.pushed;
		sum.out_ = own->second.out_;
	}
}

// Keep: what this node made stays for steps_kept steps (a prompt's chunks: chunks_kept) after the last stage's: each
// all-reduce's sum, what its stage hands on, and its own latest partial sum (allreduce_done drops it at the next
// all-reduce's sum: the nodes it went to may still pull pieces of it after this node's step is done). What it took of a
// step done goes: the nodes that made it keep it. The head's values of no state go by the last stage's steps alone
// (trim_heads).
void KeptValues::trim(int32_t top, int32_t done, int32_t M, int g, int32_t shard, const ValueRoles &r, const Settings &set)
{
	trimmed_ = top;
	for (auto it = vals.begin(); it != vals.end();) {
		const ValueName &n = it->first;
		const bool made = n.kind == V_SUM || (n.kind == V_HIDDEN && n.at == g) || (n.kind == V_PARTIAL && n.at == shard);
		if (r.of_state(n) && (made ? n.step <= top - keep_of(n.step, it->second.T, M, set) : n.step <= done))
			it = erase(it);
		else
			++it;
	}
}

// The head's values of no state, on a node of a stage before the last, whatever its state: the last stage's input to
// the head goes once the last stage has done its step (it has the token then); this node's partial sum of the head
// stays as long as what it made (Keep)
void KeptValues::trim_heads(int32_t top, int32_t M, const ValueRoles &r, const Settings &set)
{
	erase_where([&](const auto &kv) {
		const ValueName &n = kv.first;
		return !r.of_state(n) && n.step <= (r.head_input(n) ? top : top - keep_of(n.step, kv.second.T, M, set));
	});
}

void KeptValues::state_dropped(bool all, const ValueRoles &r)
{
	erase_where([&](const auto &kv) { return all || r.of_state(kv.first); });
	trimmed_ = NO_STATE;
}

// Only partial sums go, and the names order by kind first: they are one range of the map, walked alone (not every value
// kept, at every all-reduce)
void KeptValues::allreduce_done(int32_t step, uint32_t allreduce, int32_t shard, bool last_stage)
{
	auto of = [&](const ValueName &n) { return n.allreduce == allreduce && n.step == step; };
	auto own_head = [&](const ValueName &n) { return ValueRoles::head_partial(n) && !last_stage; };
	ValueName least;
	least.kind = V_PARTIAL;
	least.at = least.step = INT32_MIN;
	for (auto it = vals.lower_bound(least); it != vals.end() && it->first.kind == V_PARTIAL;) {
		const ValueName &n = it->first;
		it = !own_head(n) && (n.at == shard ? !of(n) : of(n)) ? erase(it) : std::next(it);
	}
}

// ---- what it holds, counted

void KeptValues::counted_in(const ValueName &n, const Value &v)
{
	bytes_ += v.data.size();
	steps_[n.step]++;
}

void KeptValues::counted_out(const ValueName &n, const Value &v)
{
	bytes_ -= v.data.size();
	auto s = steps_.find(n.step);
	if (--s->second == 0)
		steps_.erase(s);
}

const Value &KeptValues::put(const ValueName &n, Value &&v)
{
	auto [it, fresh] = vals.try_emplace(n);
	if (!fresh)
		counted_out(n, it->second);
	it->second = std::move(v);
	counted_in(n, it->second);
	return it->second;
}

KeptValues::Values::iterator KeptValues::erase(Values::iterator it)
{
	counted_out(it->first, it->second);
	return vals.erase(it);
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
