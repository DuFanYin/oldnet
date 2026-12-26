#include "protocol/base/graph.h"

#include "protocol/base/reduce.h"

#include <algorithm>
#include <bit>
#include <format>
#include <set>
#include <stdexcept>

namespace protocol {

bool logged(const Layout &layout, int32_t q, const Name &n)
{
	const int32_t g = layout.stage(q);
	switch (n.kind) {
	case Kind::handed: return n.at == g || n.at == g - 1;
	case Kind::rows: return n.at == g;
	case Kind::sum: return n.slice < 0 && (n.round == handoff_round ? n.at == g - 1 : n.at == g);
	case Kind::part: return n.slice < 0 && n.round == handoff_round && n.at == q;
	default: return false;
	}
}

std::vector<Name> logged_of(const Layout &layout, int32_t q, const Recipe &r)
{
	std::vector<Name> all, out;
	for (const std::optional<Name> &n : { r.input, r.rows })
		if (n)
			all.push_back(*n);
	for (const Round &a : r.rounds)
		all.push_back(a.sum);
	all.insert(all.end(), r.gives.begin(), r.gives.end());
	for (const Name &n : all)
		if (logged(layout, q, n))
			out.push_back(n);
	return out;
}

Graph::Graph(const Layout &l, const Terms &t)
	: layout(l), terms(t), guest_on_((size_t)l.N, -1), left_of_((size_t)l.N), stored_of_((size_t)l.N), on_((size_t)l.S), with_weights_((size_t)l.S),
	  asked_snapshot_((size_t)l.S), of_stage_((size_t)l.G), with_tables_((size_t)l.G), asked_on_((size_t)l.S), asked_of_stage_((size_t)l.G), asked_handed_((size_t)l.G)
{
	if ((int)terms.model.stages.size() != layout.G)
		throw std::invalid_argument(std::format("the model's shape is of {} stages, the layout has {}", terms.model.stages.size(), layout.G));
	for (int32_t q = 0; q < layout.S; q++)
		list(q);
	// the nodes that hold a stage's tables: those storing a shard of it (Layout::holds_tables)
	for (int g = 0; g < layout.G; g++) {
		std::vector<int32_t> &out = with_tables_[(size_t)g];
		if (layout.reads_tables(g))
			for (int32_t q : shards_of(g))
				if (q < (int32_t)layout.storers.size())
					out.insert(out.end(), layout.storers[(size_t)q].begin(), layout.storers[(size_t)q].end());
		std::sort(out.begin(), out.end());
		out.erase(std::unique(out.begin(), out.end()), out.end());
	}
}

void Graph::list(int32_t q)
{
	std::vector<int32_t> &on = on_[(size_t)q];
	on.clear();
	for (int32_t n = q; n < layout.N; n += layout.S)
		on.push_back(n);
	if (auto it = guests_.find(q); it != guests_.end())
		on.insert(on.end(), it->second.begin(), it->second.end());
	std::vector<int32_t> &w = with_weights_[(size_t)q];
	w.clear();
	if (q < (int32_t)layout.storers.size())
		w.assign(layout.storers[(size_t)q].begin(), layout.storers[(size_t)q].end());
	// (each list a shard's replicas, and the few that said otherwise: a node is looked for among them as it is added)
	const auto with = [](std::vector<int32_t> &out, const auto &xs) {
		for (int32_t n : xs)
			if (std::find(out.begin(), out.end(), n) == out.end())
				out.push_back(n);
	};
	with(w, on);
	if (auto it = stored_.find(q); it != stored_.end())
		with(w, it->second);
	std::vector<int32_t> &asked = asked_on_[(size_t)q];
	asked = on;
	if (auto it = left_.find(q); it != left_.end())
		with(asked, it->second);
	std::vector<int32_t> &snapshot = asked_snapshot_[(size_t)q];
	snapshot = on;
	with(snapshot, w);
	with(snapshot, asked);
	// A list a candidates' table is made of has each node once, where it first comes: a guest of a shard, or a holder of
	// what was made on it, is on its home's list too, which may be of the same stage (a stage's nodes, nodes_of_stage,
	// keep it twice: a node's place among them is by where it first comes)
	std::set<int32_t> listed;
	auto add = [&](std::vector<int32_t> &out, const std::vector<int32_t> &xs) {
		for (int32_t n : xs)
			if (listed.insert(n).second)
				out.push_back(n);
	};
	const int g = layout.stage(q);
	std::vector<int32_t> &stage = of_stage_[(size_t)g], &asked_stage = asked_of_stage_[(size_t)g];
	stage.clear();
	asked_stage.clear();
	for (int32_t p : shards_of(g)) {
		stage.insert(stage.end(), on_[(size_t)p].begin(), on_[(size_t)p].end());
		add(asked_stage, asked_on_[(size_t)p]);
	}
	// those that make a value, then those that take it: the tokens' (of the last stage, taken by stage 0), and what
	// each stage hands on (taken by the next). Those the stage's lists are part of, and no other
	auto then = [&](const std::vector<int32_t> &made, const std::vector<int32_t> &taken) {
		listed.clear();
		std::vector<int32_t> out;
		add(out, made);
		add(out, taken);
		return out;
	};
	if (g == 0 || g == LAST())
		asked_token_ = then(asked_of_stage_[(size_t)LAST()], of_stage_[0]);
	asked_handed_[(size_t)g] = then(asked_stage, g < LAST() ? of_stage_[(size_t)g + 1] : none_);
	if (g > 0)
		asked_handed_[(size_t)g - 1] = then(asked_of_stage_[(size_t)g - 1], stage);
}

bool Graph::said(int32_t x, int32_t shard, const std::vector<int32_t> &left, const std::vector<int32_t> &stored)
{
	if (!layout.is_node(x))
		return false;
	std::set<int32_t> other;	// the shards whose lists are other for it
	const int32_t to = shard >= 0 && shard < layout.S && shard != layout.home(x) ? shard : -1, was = guest_on_[(size_t)x];
	// x is among the nodes `by` has of shard q, or is no more
	const auto put = [&](std::map<int32_t, std::set<int32_t>> &by, int32_t q, bool in) {
		if (in)
			by[q].insert(x);
		else if (auto it = by.find(q); it != by.end() && it->second.erase(x) && it->second.empty())
			by.erase(it);
		other.insert(q);
	};
	if (to != was) {
		if (was >= 0)
			put(guests_, was, false);
		if (to >= 0)
			put(guests_, to, true);
		guest_on_[(size_t)x] = to;
	}
	// the shards it says now in place of those it said (`of`): of the layout's, each once, ascending
	const auto follow = [&](std::map<int32_t, std::set<int32_t>> &by, std::vector<int32_t> &of, const std::vector<int32_t> &says) {
		std::vector<int32_t> now;
		for (int32_t q : says)
			if (q >= 0 && q < layout.S)
				now.push_back(q);
		std::sort(now.begin(), now.end());
		now.erase(std::unique(now.begin(), now.end()), now.end());
		for (int32_t q : of)
			if (!std::binary_search(now.begin(), now.end(), q))
				put(by, q, false);
		for (int32_t q : now)
			if (!std::binary_search(of.begin(), of.end(), q))
				put(by, q, true);
		of = std::move(now);
	};
	follow(left_, left_of_[(size_t)x], left);
	follow(stored_, stored_of_[(size_t)x], stored);
	for (int32_t q : other)
		list(q);
	return !other.empty();
}

std::optional<std::vector<char>> Graph::cut(const Name &n, const std::vector<char> &whole) const
{
	if (n.slice < 0 || (n.kind != Kind::part && n.kind != Kind::sum))
		return std::nullopt;
	const int sg = n.kind == Kind::part ? layout.stage(n.at) : n.at, P = layout.P, r = n.slice;
	AllreduceBytes a;
	if (n.round == handoff_round)
		a = shape(sg).handoff;
	else if (n.round < shape(sg).allreduces.size())
		a = shape(sg).allreduces[n.round];
	// a token's bytes: what is not added (a part's own; a sum's, every shard's), then what is added
	const size_t own_token = n.kind == Kind::part ? a.own : (size_t)P * a.own, token = own_token + a.added;
	if (token == 0 ? !whole.empty() : whole.size() % token != 0)
		return std::nullopt;
	const size_t T = token ? whole.size() / token : 0, own = a.own * T, own_all = own_token * T;
	const ByteRange s = slice_of(a.added * T, r, P);
	std::vector<char> out;
	if (n.kind == Kind::sum)
		out.assign(whole.begin() + (long)(r * own), whole.begin() + (long)((r + 1) * own));
	else if (layout.rank(n.at) == r)
		out.assign(whole.begin(), whole.begin() + (long)own);
	out.insert(out.end(), whole.begin() + (long)(own_all + s.at), whole.begin() + (long)(own_all + s.at + s.size));
	return out;
}

Recipe Graph::recipe(const RequestId &request, const RequestSteps &steps, int32_t q, int32_t node, const OffLayout &storage, int32_t i) const
{
	Recipe r;
	const int g = layout.stage(q), own_rounds = (int)shape(g).allreduces.size();
	auto round = [&](int sg, uint8_t j) {
		Round a{ sg, j, sum_name(request, sg, j, i), {}, {} };
		for (int32_t p : shards_of(sg))
			a.parts.push_back(part_name(request, p, j, i));
		return a;
	};
	if (g > 0)
		r.input = handed_name(request, g - 1, i);
	else if (i >= steps.M())
		r.input = token_name(request, i - 1);
	if (takes_rows(node, storage, g))
		r.rows = rows_name(request, g, i);
	if (g > 0 && hands_off(g - 1))
		r.rounds.push_back(round(g - 1, handoff_round));
	for (int j = 0; j < own_rounds; j++)
		r.rounds.push_back(round(g, (uint8_t)j));
	if (g == LAST() && steps.final(i) && layout.S > 1) {
		Round a = round(g, head_round);
		for (int32_t p : layout.head_served(q))
			a.gathered.push_back(part_name(request, p, head_round, i));
		r.rounds.push_back(std::move(a));
	}
	if (g < LAST() || steps.final(i))	// the last stage's is the head's input, of a step that gives a token
		r.gives.push_back(handed_name(request, g, i));
	if (hands_off(g))
		r.gives.push_back(part_name(request, q, handoff_round, i));
	if (g == LAST() && steps.final(i))
		r.gives.push_back(token_name(request, i));
	return r;
}

bool Graph::made_together(const Name &a, const Name &b) const
{
	if (a.request != b.request || a.step != b.step)
		return false;
	if (a.kind == Kind::sum || b.kind == Kind::sum)
		return a.kind == b.kind && a.slice >= 0 && b.slice >= 0 && a.at == b.at && a.round == b.round;
	// the stage and the all-reduce a part is of; what a stage hands on: with its parts of the handoff
	auto of = [&](const Name &n) {
		if (n.kind == Kind::part)
			return std::pair<int, int>{ layout.stage(n.at), n.round };
		return n.kind == Kind::handed && hands_off(n.at) ? std::pair<int, int>{ n.at, handoff_round } : std::pair<int, int>{ -1, 0 };
	};
	const std::pair<int, int> x = of(a);
	return x.first >= 0 && x == of(b);
}

MadeOn Graph::made_on(const Name &n) const
{
	switch (n.kind) {
	case Kind::token: return { LAST(), -1, -1 };
	case Kind::handed: return { n.at, -1, -1 };
	case Kind::part: return { layout.stage(n.at), n.at, -1 };
	case Kind::sum: return { adding_stage(n.at, n.round), -1, n.slice };
	default: return {};
	}
}

int32_t Graph::counterpart(const Name &n, int32_t shard, int32_t asker) const
{
	if (in_storage(n)) {	// range by range, the nodes its candidates are, from the asker's own place among all
		const Candidates xs = candidates(n);
		for (size_t k = 0; k < xs.size(); k++)
			if (const int32_t x = xs[((size_t)asker + (size_t)n.step + k) % xs.size()]; x != asker)
				return x;
		return -1;
	}
	const MadeOn m = made_on(n);
	if (m.stage < 0 || (n.kind == Kind::sum && n.slice < 0))	// a sum whole: of any node of the stage that holds it
		return -1;
	// the shard whose nodes make it for this asker
	const int32_t q = m.shard >= 0 ? m.shard : m.stage * layout.P + (m.rank >= 0 ? m.rank : layout.rank(shard));
	if (q == shard)
		return -1;
	const std::vector<int32_t> &askers = nodes_on(shard), &makers = nodes_on(q);
	const int32_t x = makers.empty() ? -1 : makers[(size_t)(std::find(askers.begin(), askers.end(), asker) - askers.begin()) % makers.size()];
	return x == asker ? -1 : x;	// (its home's list has it while it is on another shard)
}

bool Graph::of_layout(const Name &n) const
{
	const bool whole = n.slice == -1, plain = whole && n.round == 0;
	const bool stage = n.at >= 0 && n.at < layout.G, shard = n.at >= 0 && n.at < layout.S, slice = n.slice >= -1 && n.slice < layout.P;
	// the all-reduce is one stage g has: one its steps wait at, as the model on the layout has them; its handoff's;
	// the head's, whose sum is the last stage's and whose parts every shard's nodes make (RunExchange::head_made)
	const auto round = [&](int g, bool part) {
		return n.round == handoff_round ? hands_off(g) : n.round == head_round ? layout.S > 1 && (part || g == LAST()) : n.round < shape(g).allreduces.size();
	};
	switch (n.kind) {
	case Kind::request: return plain && n.at == 0 && n.step == 0;
	case Kind::token: return plain && n.at == 0 && n.step >= 0;
	case Kind::handed:
	case Kind::rows: return plain && stage && n.step >= 0;
	case Kind::part: return shard && slice && n.step >= 0 && round(layout.stage(n.at), true);
	case Kind::sum: return stage && slice && n.step >= 0 && round(n.at, false);
	case Kind::snapshot: return plain && shard && n.step >= 0;
	case Kind::weights: return plain && shard && n.step >= 0 && n.step < ranges(n) && !n.request;
	case Kind::tables: return plain && stage && layout.reads_tables(n.at) && n.step >= 0 && n.step < ranges(n) && !n.request;
	}
	return false;
}

Candidates Graph::candidates(const Name &n) const
{
	switch (n.kind) {
	case Kind::request: return { &none_, n.request.requester };
	case Kind::token: return { &asked_token_, n.request.requester };
	case Kind::handed: return { n.at >= 0 && n.at < layout.G ? &asked_handed_[(size_t)n.at] : &none_, -1 };
	case Kind::part:
	case Kind::sum: {	// the nodes where it is made (a sum's slice: every node of the stage, which cuts it of the sum)
		const MadeOn m = made_on(n);
		const std::vector<int32_t> *xs = &none_;
		if (m.shard >= 0 && m.shard < layout.S)
			xs = &asked_on_[(size_t)m.shard];
		else if (m.shard < 0 && m.stage >= 0 && m.stage < layout.G)
			xs = &asked_of_stage_[(size_t)m.stage];
		return { xs, -1 };
	}
	case Kind::snapshot: return { n.at >= 0 && n.at < layout.S ? &asked_snapshot_[(size_t)n.at] : &none_, -1 };
	case Kind::weights: return { n.at >= 0 && n.at < layout.S ? &with_weights_[(size_t)n.at] : &none_, -1 };
	case Kind::rows:
	case Kind::tables: return { n.at >= 0 && n.at < layout.G ? &with_tables_[(size_t)n.at] : &none_, -1 };
	}
	return { &none_, -1 };
}

bool Graph::made(const Self &s, const LaneRecord &r, const Told &told, int K, int g, int32_t i, int32_t q) const
{
	if (r.attempt != told.attempt || i <= kept_after(told, K))
		return false;
	const auto on = [&](int32_t p) { return p >= 0 && p < layout.S && layout.stage(p) == g && (q < 0 || p == q); };
	const bool again = r.cache != NONE && i > r.since && i <= r.cache;	// made with the KV cache it has
	if (again)	// ... and what it made of the step before, on a shard of another stage, it keeps no more (kept)
		return !s.role && on(s.shard);
	const Made *m = made_with(r.made, i);
	return m && on(m->shard);
}

bool Graph::of_step(const Name &n, int32_t q) const
{
	if (n.kind == Kind::handed && n.at == LAST())
		return true;
	if (q < 0 || q >= layout.S)
		return false;
	const int g = layout.stage(q);
	switch (n.kind) {
	case Kind::handed: return n.at == g || n.at == g - 1;
	case Kind::rows: return n.at == g;
	case Kind::sum: return adding_stage(n.at, n.round) == g;
	case Kind::part: {
		const int of = n.at >= 0 && n.at < layout.S ? layout.stage(n.at) : -1;
		if (n.round == head_round)	// the last stage's, and those of the shards its shard gathers the head's parts of
			return g == LAST();
		return n.round == handoff_round ? of == g - 1 || n.at == q : of == g;
	}
	default: return false;
	}
}

bool Graph::given_by_step(const Name &n, int32_t q) const
{
	if (q < 0 || q >= layout.S)
		return false;
	const int g = layout.stage(q);
	switch (n.kind) {
	case Kind::handed: return n.at == g;
	case Kind::sum: return adding_stage(n.at, n.round) == g;
	case Kind::part: return n.round == handoff_round && n.at == q;
	default: return false;
	}
}

bool Graph::under_way(const LaneRecord &r, const Told &told, int K, int32_t i) const
{
	return r.attempt == told.attempt && r.step == i && i > kept_after(told, K);
}

bool Graph::makes(int32_t from, const Self &s, const LaneRecord &r, const Told &told, int K, const Name &n) const
{
	switch (n.kind) {
	case Kind::rows:
	case Kind::tables: return layout.holds_tables(from, s.storage, n.at);
	case Kind::weights:	// its storage holds them, as it says (the layout's is what a storage held at the start)
		return layout.stores_weights(from, s.storage, n.at);
	case Kind::part:	// the head's part of a stage before the last: of the head's input, with no KV cache
		if (n.round == head_round && layout.stage(n.at) != LAST())
			return !s.role && s.shard == n.at && s.loaded;
		break;
	default: break;
	}
	if (!can_progress(s, r, told, K))
		return false;
	// its shard's KV cache as it has it next between two steps, where it packs it for a node of its shard that asks:
	// after the step it computes, or the one it has with no step begun (with the next one begun, that one is to be
	// had no more; a step farther on it says nothing of: who asks is told where it stands, and asks for that). While
	// it holds a snapshot of another step whole it packs none for who asks (it holds one such at a time:
	// checkpoints_held_most); a checkpoint's it packs all the same, which this does not tell (it has not the request's
	// steps): asked for that one a little later, it gives it
	if (n.kind == Kind::snapshot)
		return s.shard == n.at && r.attempt == told.attempt && r.cache != NONE && (r.step != NONE ? r.step : r.cache) == n.step &&
		       (r.packed == NONE || r.packed == n.step);
	return makes_on(made_on(n), s.shard) && n.step > works_from(r, told);
}

bool Graph::to_make(int32_t from, const Self &s, const LaneRecord &r, const Told &told, const Name &n) const
{
	switch (n.kind) {
	case Kind::rows:
	case Kind::tables: return layout.holds_tables(from, s.storage, n.at);
	case Kind::weights: return layout.stores_weights(from, s.storage, n.at);
	case Kind::part:
		if (n.round == head_round && layout.stage(n.at) != LAST())
			return !s.role && s.shard == n.at;
		break;
	case Kind::snapshot: return !s.role && s.shard == n.at && r.attempt == told.attempt && r.cache != NONE && (r.step != NONE ? r.step : r.cache) == n.step;
	default: break;
	}
	const bool stuck = r.stuck && r.attempt == told.attempt;
	const bool starts = r.attempt != told.attempt || r.cache == NONE;
	return !s.role && !stuck && makes_on(made_on(n), s.shard) && (n.step > works_from(r, told) || (starts && after_start(n, told)));
}

bool Graph::makes_soon(int32_t from, const Self &s, const LaneRecord &r, const Told &told, int K, const Name &n) const
{
	if (!makes(from, s, r, told, K, n))
		return false;
	return made_when_asked(n) || n.step <= works_from(r, told) + steps_asked_ahead;
}

Steps Graph::steps_other(const LaneRecord &a, const LaneRecord &b, const Told &told, int K) const
{
	const int32_t wa = works_from(a, told), wb = works_from(b, told), lo = kept_after(told, K);
	if (a.attempt != b.attempt || (a.cache == NONE) != (b.cache == NONE) || (wa >= lo) != (wb >= lo) || a.made != b.made || a.packed != b.packed)
		return Steps::all();
	Steps s;
	const auto moved = [&](int32_t x, int32_t y) { s.add(std::min(x, y) + 1, std::max(x, y)); };	// (none where they are the same)
	moved(a.log_to.shared, b.log_to.shared);	// its log
	moved(a.log_to.parts, b.log_to.parts);
	moved(a.cache, b.cache);			// made
	moved(a.since, b.since);
	if (wa != wb)			// makes, makes_soon
		s.add(std::min(wa, wb) + 1, std::max(wa, wb) + steps_asked_ahead);
	if (a.step != b.step || a.round != b.round || a.handed != b.handed) {	// under_way, and how far
		if (a.step != NONE)
			s.add(a.step, a.step);
		if (b.step != NONE)
			s.add(b.step, b.step);
	}
	return s;
}

bool Graph::holds(const Self &s, const LaneRecord &r, const Told &told, int K, const Name &n) const
{
	if (s.shard >= 0 && s.shard < layout.S && n.kind != Kind::rows && n.step <= (n.kind == Kind::part ? r.log_to.parts : r.log_to.shared) &&
	    logged(layout, s.shard, unsliced(n)))
		return true;
	switch (n.kind) {
	case Kind::request: return r.prompt;
	case Kind::token: return n.step < r.tokens || made(s, r, told, K, made_on(n).stage, n.step);
	case Kind::handed:	// once the step is made; of the step it computes, once it is (the head waits for it while it goes on)
		return made(s, r, told, K, made_on(n).stage, n.step) || (s.shard >= 0 && layout.stage(s.shard) == n.at && under_way(r, told, K, n.step) && r.handed);
	case Kind::part:	// the handoff's once the step is made; an all-reduce's while its step goes on (the head's: of a shard
				// of the last stage; one of another stage is made when asked for, and no record says it)
		if (n.round == handoff_round)
			return made(s, r, told, K, made_on(n).stage, n.step, n.at);
		return s.shard == n.at && under_way(r, told, K, n.step) && r.round >= n.round;
	case Kind::sum:		// once the step is made; an all-reduce's of its own stage once its step is past it (past them all,
				// once what the stage hands on is made)
		return made(s, r, told, K, made_on(n).stage, n.step) ||
		       (n.round < handoff_round && s.shard >= 0 && layout.stage(s.shard) == n.at && under_way(r, told, K, n.step) && (r.round > n.round || r.handed));
	case Kind::snapshot:	// in its storage, a checkpoint; or whole in its memory, its shard's
		return std::find(r.stored.begin(), r.stored.end(), std::pair<int32_t, int32_t>{ n.at, n.step }) != r.stored.end() ||
		       (s.shard == n.at && r.packed == n.step);
	case Kind::weights:	// read of a storage when asked for (makes): no node holds a range in its memory for others to count on
	case Kind::tables:
	case Kind::rows: return false;
	}
	return false;
}

}	// namespace protocol
