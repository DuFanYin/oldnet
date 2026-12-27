#include "protocol/exchange/holders.h"

#include <algorithm>
#include <format>
#include <map>

namespace protocol {

// ---- of the request the lane computes

void Holders::of(const RequestId *request)
{
	request_ = request ? *request : RequestId{};
	far_ = Far(env_.layout.G, request ? env_.layout.N : 0);
	request_said_ = -1;
	begun_ = false;
}

const Entry *Holders::said(int32_t x) const
{
	const auto e = ev_.seen.find(x);
	return e != ev_.seen.end() && e->second.said.request == request_ ? &e->second : nullptr;
}

// It reads the same record as holds, for the same stage (Graph::logs_stage), so that the nodes that hold a step's values
// by the order are those that hold them by their record.
void Holders::says(Far &far, int32_t x, uint64_t now) const
{
	if (!env_.layout.is_node(x) || x == env_.id)
		return;
	const Entry *e = ev_.answering_entry(x, now);
	const LaneRecord *r = e ? record(*e, request_, now) : nullptr;
	const int g = r ? env_.graph.logs_stage(e->self) : -1;
	far.says(x, g, g >= 0 ? r->log_to.shared : NONE);
}

std::vector<int32_t> Holders::hear(const std::vector<int32_t> &heard, uint64_t now)
{
	std::vector<int32_t> of = heard;
	if (!std::exchange(begun_, true)) {
		of.clear();
		for (const auto &[x, e] : ev_.seen)
			of.push_back(x);
	}
	for (int32_t x : of) {
		says(far_, x, now);
		if (const Entry *e = said(x); e && e->said.rec.prompt && env_.layout.is_node(x) && x != env_.id)
			request_said_ = x;
	}
	verify_.check(
		[&] {
			Far anew(env_.layout.G, env_.layout.N);
			for (const auto &[x, e] : ev_.seen)
				says(anew, x, now);
			return anew == far_;
		},
		"how far it has it that the nodes' logs are is other than what they say");
	return of;
}

// ---- what a node is to a value

bool Holders::holds(int32_t x, const Name &n, uint64_t now) const
{
	const Entry *e = can_ask(x) ? ev_.answering_entry(x, now) : nullptr;
	return e && holds(x, *e, n, now);
}

// (a value of no request, a shard's weights or a stage's tables: by what the node says of itself alone)
bool Holders::holds(int32_t x, const Entry &e, const Name &n, uint64_t now) const
{
	if (env_.layout.is_requester(x))
		return e.said.request == n.request && in_header(n) && (n.kind == Kind::request || n.step < e.said.rec.tokens);
	const LaneRecord *r = n.request ? record(e, n.request, now) : &at_start;
	return r && env_.graph.holds(x, e.self, *r, n);
}

Maker Holders::makes(int32_t x, const Name &n, uint64_t now) const
{
	const Entry *e = env_.layout.is_node(x) ? ev_.answering_entry(x, now) : nullptr;
	if (!e || holds(x, *e, n, now))
		return Maker::no;
	const LaneRecord *r = n.kind == Kind::rows ? &at_start : made_by(x, n, now);	// (rows: by the layout alone)
	return !r ? Maker::no : env_.graph.makes_soon(x, e->self, *r, n) ? Maker::soon : env_.graph.makes(x, e->self, *r, n) ? Maker::later : Maker::no;
}

// ---- whom it may ask

Candidates Holders::candidates(const Want &w) const
{
	if (w.peer)
		return res_.shard() >= 0 ? env_.graph.asked_of_stage(env_.layout.stage(res_.shard())) : Candidates{};
	return env_.graph.candidates(w.name);
}

// As Placement::nodes_of_stage lists them: its shard's rank, then its place on the shard (by its own tables: at its home,
// wherever it is; of another stage's shard, past them all); off a shard, its id. The askers whose counterpart does not
// give are spread by it over the nodes that do. By their ids they would not be: a shard's nodes' ids are alike modulo
// the shards.
uint32_t Holders::place() const
{
	const Layout &l = env_.layout;
	if (res_.shard() < 0)
		return (uint32_t)env_.id;
	const int g = l.stage(res_.shard());
	const int32_t home = l.home(env_.id);
	return l.stage(home) == g ? placement_.listed_before(g, home) + (uint32_t)(env_.id / l.S) : placement_.listed_before(g, (g + 1) * l.P);
}

uint32_t Holders::turn(const Want &w) const { return place() + (w.peer || in_storage(w.name) ? (uint32_t)w.name.step : 0); }

Counterpart Holders::counterpart(const Want &w, uint64_t now) const
{
	const int32_t shard = res_.shard();
	if (w.said || w.peer || shard < 0)
		return {};
	const int32_t own = placement_.counterpart(w.name, shard, env_.id);
	return { own, own >= 0 && !ev_.answering_entry(own, now) && placement_.counterpart(w.name, shard, env_.id, true) != own };
}

std::vector<int32_t> Holders::near(const Want &w) const
{
	const Candidates c = candidates(w);
	const uint64_t begin = placement_.spread(c, turn(w));
	uint64_t places[near_most];
	int n = 0;
	bool round = false;
	for (uint64_t at = begin; n < near_most;) {
		std::optional<uint64_t> p = placement_.from(c, at);
		if (!p && !round) {
			round = true;
			p = placement_.from(c, 0);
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
		if (const int32_t x = Placement::at(places[k]); can_ask(x))
			out.push_back(x);
	for (int32_t x : { c.also, w.hint })
		if (can_ask(x) && std::find(out.begin(), out.end(), x) == out.end())
			out.push_back(x);
	return out;
}

int Holders::storing(const Name &unit, uint64_t now) const
{
	const std::vector<int32_t> xs = near(Want{ unit });
	return (int)std::count_if(xs.begin(), xs.end(), [&](int32_t x) { return holds(x, unit, now); });
}

// What a stage's nodes log alike, by how far each one's log is (Far): the first on from the asker's place, those whose
// log has just come to it before those farther, so that many askers take many of them, and the farthest, whom those
// behind ask, are asked last. A value to fill its own stage's log is taken of that stage's first. Any other value, of its
// candidates near the asker's place. What no step waits for: of one that is asked for none of it yet, while fewer give
// than are to at once; else of the one that is asked for the least.
//
// Every node whose record says it holds the value is found, whichever is taken: the logs that hold it are those of the
// stage that makes it and of the one that takes it, and how far each node's is the order has as its record says it (says).
int32_t Holders::holder(const Want &w, const Asked &a, const Slots &slots, uint64_t now) const
{
	static const std::map<int32_t, int> none;
	const std::map<int32_t, int> &given = w.of == Class::step ? none : slots.in_bulk();
	const bool enough = given.size() >= (size_t)env_.givers_at_once();
	const std::optional<Graph::Alike> alike = env_.graph.logged_alike(w.name);
	if (!alike) {
		Choice givers(a.to(), a.own());
		for (int32_t x : near(w))
			givers.add(x, gives(x, w, a, slots, now));
		const auto much = [&](int32_t x) {
			const auto of = given.find(x);
			return of != given.end() ? of->second : enough ? INT_MAX : 0;
		};
		return (w.of == Class::step ? givers.take(turn(w)) : givers.take(turn(w), much)).node;
	}
	std::pair<int, int32_t> least{ INT_MAX, -1 };
	for (const auto &[x, much] : given)
		if (gives(x, w, a, slots, now))
			least = std::min(least, { much, x });
	if (enough && least.second >= 0)
		return least.second;
	const int own = res_.shard() >= 0 ? env_.layout.stage(res_.shard()) : -1;
	const bool taken_first = w.peer && own == alike->taken;
	const int32_t from = (int32_t)(turn(w) * (uint32_t)env_.layout.P % (uint32_t)env_.layout.N);
	const auto anew = [&](int32_t x) { return !given.count(x) && gives(x, w, a, slots, now); };
	for (int s : { taken_first ? alike->taken : alike->made, taken_first ? alike->made : alike->taken })
		if (const int32_t x = s < 0 ? -1 : far_.holder(s, w.name.step, from, anew); x >= 0)
			return x;
	return least.second;
}

void Holders::check_none_gives(const Want &w, const Asked &a, const Slots &slots, uint64_t now) const
{
	verify_.check(
		[&] {
			if (!env_.graph.logged_alike(w.name))
				return true;
			const std::vector<int32_t> xs = all(w);
			return std::none_of(xs.begin(), xs.end(), [&](int32_t x) { return gives(x, w, a, slots, now); });
		},
		[&] { return std::format("it finds none that holds {}, and one says so", w.name.str()); });
}

Holders::Next Holders::next(const Want &w, const Asked &a, const Slots &slots, uint64_t now, bool besides) const
{
	const auto may = [&](int32_t x) {
		return may_ask(x, now) && !a.is_passed(x) && !(a.own_silent() && x == a.own()) && !(besides && (x == a.to() || placement_.listed_on(x, res_.shard())));
	};
	const auto has_slot = [&](int32_t x) { return !takes_slot(w) || slots.may(x, now); };
	const Candidates c = candidates(w);
	const uint64_t begin = placement_.spread(c, turn(w));
	Next d;
	d.named = a.named();
	// of the request itself, a node heard to say it has it, whether it answers yet or not (once had, it has it)
	const int32_t first[] = { w.hint, w.name.kind == Kind::request ? c.also : -1 };
	if (!d.named.begun) {
		const auto x = std::find_if(std::begin(first), std::end(first), may);
		if (x != std::end(first) && !has_slot(*x)) {
			d.waits = true;
			return d;
		}
		d.named = Placement::Turn{ true, false, begin, begin };
		if (x != std::end(first)) {
			d.x = *x;
			return d;
		}
	}
	for (int k = 0; k < skipped_most; k++) {
		const Placement::Turn before = d.named;
		const std::optional<int32_t> x = placement_.next(c, d.named, begin);
		d.over = !x;
		if (!x)
			return d;
		if (*x == first[0] || *x == first[1] || !may(*x))
			continue;
		if (has_slot(*x))
			d.x = *x;
		else
			d.named = before, d.waits = true;
		return d;
	}
	return d;
}

std::vector<int32_t> Holders::beside(const Want &w, const Asked &a, uint64_t now) const
{
	const Candidates c = candidates(w);
	const auto may = [&](int32_t x) { return x != a.to() && may_ask(x, now) && placement_.place(c, x); };
	std::vector<int32_t> out;
	if (may(a.own()))
		out.push_back(a.own());
	if (res_.shard() >= 0)
		for (int32_t x : placement_.nodes_on(res_.shard()))
			if (x != a.own() && may(x))
				out.push_back(x);
	return out;
}

std::vector<int32_t> Holders::all(const Want &w) const
{
	std::vector<int32_t> out;
	for (int32_t x : placement_.list(candidates(w)))
		if (can_ask(x))
			out.push_back(x);
	if (can_ask(w.hint) && std::find(out.begin(), out.end(), w.hint) == out.end())
		out.push_back(w.hint);
	return out;
}

}	// namespace protocol
