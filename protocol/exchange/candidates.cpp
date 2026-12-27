#include "protocol/exchange/candidates.h"

#include <algorithm>
#include <optional>

namespace protocol {

// Whether endpoint x holds a value by what it says: a node by its record; a requester its request, and the tokens it
// has. Those that do are asked alike, by the asker's place (Evidence::classified), whatever their records say of how
// far each is
bool holds(const Env &env, const Evidence &ev, uint64_t now, int32_t x, const Entry &e, const Name &n, const RequestId *request)
{
	if (env.layout.is_requester(x))
		return e.said.request == n.request && (n.kind == Kind::request || (n.kind == Kind::token && n.step < e.said.rec.tokens));
	const LaneRecord *r = held_by(ev, e, now, request);
	return r && env.graph.holds(e.self, *r, n);
}

// node x makes a value, by its record (Graph::makes; soon: Graph::makes_soon)
// (one that does not compute the lane's request yet works from the request's start: the ask tells it)
bool makes(const Env &env, const Evidence &ev, uint64_t now, int32_t x, const Entry &e, const Name &n, const RequestId *request, bool soon)
{
	if (!env.layout.is_node(x))
		return false;
	auto by = [&](const LaneRecord &r) { return soon ? env.graph.makes_soon(x, e.self, r, n) : env.graph.makes(x, e.self, r, n); };
	if (n.kind == Kind::rows)	// made by the layout alone
		return by(at_start);
	const LaneRecord *r = made_by(ev, x, now, request);	// (of no lane: as one at a request's start)
	return r && by(*r);
}

// what node x is to a value it does not hold, by its record
Maker maker(const Env &env, const Evidence &ev, uint64_t now, int32_t x, const Entry &e, const Name &n, const RequestId *request)
{
	return holds(env, ev, now, x, e, n, request) ? Maker::no : makes(env, ev, now, x, e, n, request, true) ? Maker::soon : makes(env, ev, now, x, e, n, request) ? Maker::later : Maker::no;
}

void log_says(const Env &env, const Evidence &ev, uint64_t now, Far &far, int32_t x, const RequestId *request)
{
	if (!env.layout.is_node(x) || x == env.id)
		return;
	const Entry *e = ev.answering_entry(x, now);
	const LaneRecord *r = e ? held_by(ev, *e, now, request) : nullptr;
	const int g = r ? env.graph.logs_stage(e->self) : -1;
	far.says(x, g, g >= 0 ? r->log_to.shared : NONE);
}

Candidates candidates_of(const Env &env, int32_t shard, const Want &w)
{
	const Name &n = w.name;
	if (w.peer)
		return shard >= 0 ? env.graph.asked_of_stage(env.layout.stage(shard)) : Candidates{};
	Candidates c = env.graph.candidates(n);
	if (n.kind == Kind::request)	// every node: each that heard of the request has it
		c.made = { 0, env.layout.S, false };
	return c;
}

std::vector<int32_t> candidates(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, const Want &w)
{
	std::vector<int32_t> out;
	for (int32_t x : placement.list(candidates_of(env, shard, w)))
		if (candidate(env, ev, x))
			out.push_back(x);
	if (candidate(env, ev, w.hint) && std::find(out.begin(), out.end(), w.hint) == out.end())
		out.push_back(w.hint);
	return out;
}

std::vector<int32_t> near(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, const Want &w, uint32_t turn)
{
	const Candidates c = candidates_of(env, shard, w);
	const uint64_t begin = placement.spread(c, turn);
	uint64_t places[near_most];
	int n = 0;
	bool round = false;
	for (uint64_t at = begin; n < near_most;) {
		std::optional<uint64_t> p = placement.from(c, at);
		if (!p && !round) {
			round = true;
			p = placement.from(c, 0);
		}
		if (!p || (round && *p >= begin))
			break;
		places[n++] = *p;
		at = *p + 1;
	}
	// (their order, whoever asks: of those alike each asker takes the one at its turn)
	std::sort(places, places + n);
	std::vector<int32_t> out;
	for (int k = 0; k < n; k++)
		if (const int32_t x = Placement::at(places[k]); candidate(env, ev, x))
			out.push_back(x);
	for (int32_t x : { c.also, w.hint })
		if (candidate(env, ev, x) && std::find(out.begin(), out.end(), x) == out.end())
			out.push_back(x);
	return out;
}

int storing(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now, const Name &unit)
{
	int out = 0;
	for (int32_t x : near(env, ev, placement, shard, Want{ unit }, 0))
		if (const Entry *e = ev.answering_entry(x, now))
			out += maker(env, ev, now, x, *e, unit, nullptr) != Maker::no;
	return out;
}

// its place among the nodes of its stage as Placement::nodes_of_stage lists them: its shard's rank, then its place on
// the shard (by its own tables: at its home, wherever it is; of another stage's shard, past them all); off a shard, its
// id. The askers whose counterpart does not give (it is gone, or makes the value no more) are spread by it over the
// nodes that do (by their ids they would not be: a shard's nodes' ids are alike modulo the shards)
uint32_t place(const Env &env, const Placement &placement, int32_t shard)
{
	if (shard < 0)
		return (uint32_t)env.id;
	const int g = env.layout.stage(shard);
	const int32_t home = env.layout.home(env.id);
	return env.layout.stage(home) == g ? placement.listed_before(g, home) + (uint32_t)(env.id / env.layout.S) : placement.listed_before(g, (g + 1) * env.layout.P);
}

}	// namespace protocol
