#include "protocol/exchange/wants.h"

#include <algorithm>
#include <set>
#include <utility>

namespace protocol {

// ---- the weights and the tables

Ranges weights_wants(const Residence &res, const Fetch &in, int givers, bool first, bool pressed)
{
	Ranges out;
	if (!res.pulled())
		return out;
	const bool copy = one_more_copy(res, first);
	for (const Name &n : res.lacked(givers * Residence::of_each))
		if (!copy || !pressed || in.find(n))
			out.wants.push_back(Want{ .name = n, .of = copy ? Class::spare : Class::bulk });
	out.places = copy ? 0 : std::min(givers, res.pulled()->to_come());
	return out;
}

// ---- the headers

std::vector<Want> headers_wants(const Evidence &ev, const Headers &headers, const std::map<int32_t, HasMore> &has, const Fetch *run, uint64_t now)
{
	std::vector<Want> wants;
	for (const auto &[requester, m] : has) {
		if (!ev.to_ask(m.x, now))	// (until another says so)
			continue;
		const auto want = [&](const Name &n) {
			if (!headers.holds(n) && !(run && run->find(n)))
				wants.push_back(Want{ .name = n, .hint = m.x, .holds_up = HoldsUp::not_yet, .of = Class::bulk, .said = true });
		};
		const RequestId &r = m.said.request;
		want(request_name(r));
		if (headers.holds(request_name(r)))	// (its tokens have no place before)
			for (int32_t i = 0, from = headers.lacks_from(r); i < m.said.tokens - headers.tokens(r) && (int)wants.size() < header_names_at_once; i++)
				want(token_name(r, from + i));
	}
	return wants;
}

// ---- the lane's run

uint64_t run_names_most(const Layout &layout, const Terms &t, int tokens)
{
	const uint64_t P = (uint64_t)layout.P, ahead = steps_asked_ahead, C = (uint64_t)std::max(tokens, 1), most = (uint64_t)t.n_ctx;
	uint64_t own = 0, gathered = 0;
	for (const ModelShape::Stage &s : t.model.stages)
		own = std::max<uint64_t>(own, s.allreduces.size());
	for (int q = (layout.G - 1) * layout.P; layout.S > 1 && q < layout.S; q++)
		gathered = std::max<uint64_t>(gathered, layout.head_served(q).size());
	const uint64_t round = 2 * P;
	const uint64_t step = round + gathered + round + own * round;
	const uint64_t next = ahead * (round + 2);
	const uint64_t askers = P * ahead;
	const uint64_t jobs = std::min(most, askers) + std::min(most, (uint64_t)layout.table_stages.size() * askers * C);
	return step + next + jobs + 1 + (uint64_t)t.link.givers_at_once();
}

std::vector<Need> needs_of(const Lane &lane, const std::vector<Name> &fill)
{
	std::vector<Need> out = needs(lane);
	for (const Name &n : fill)
		out.push_back(log_need(n));
	return out;
}

WantsBy wants_by(const RunNow &run, const Placement &placement, const Residence &res, const std::vector<Name> &fill)
{
	const NeedsBy needs = needs_by(run.lane);
	return WantsBy{ needs, needs.request ? -1 : run.request_said, run.jobs.changes(), placement.changes(), res.stored_changes(), fill };
}

namespace {

// a value a step waits for, unless the lane holds it (what it makes itself when asked, it asks of no one: a step's rows
// of the tables its own storage holds)
void want(const RunNow &run, std::vector<Want> &out, const Name &n, HoldsUp up, int32_t hint = -1)
{
	if (!run.lane.holds(n) && !run.jobs.makes(n))
		out.push_back(Want{ .name = n, .hint = hint, .holds_up = up, .of = Class::step });
}

}	// namespace

// What it lacks of a lane's request, in the order it asks for it, need by need, each name once: where it is first
// said, with what is said there of who may hold it
std::vector<Want> wants(const RunNow &run, const std::vector<Need> &needs)
{
	std::vector<Want> out;
	std::set<Name> seen;
	const auto add = [&](const Want &w) {
		if (seen.insert(w.name).second)
			out.push_back(w);
	};
	for (const Need &g : needs)
		if (g.of == Need::Of::round) {
			const Reduce r = reduce(run.lane, g.round);
			for (size_t i = 0; i < r.size(); i++)
				if (const std::optional<Want> w = want_at(r, i, g.holds_up))
					add(*w);
		} else
			for (const Want &w : routes(run, g))
				add(w);
	return out;
}

// the names a need is asked by, as things are: by which values are held and which are coming (reads_value says which
// names it looks at)
std::vector<Want> routes(const RunNow &run, const Need &g)
{
	using Of = Need::Of;
	std::vector<Want> out;
	switch (g.of) {
	case Of::request: want(run, out, request_name(run.lane.request()), g.holds_up, run.request_said); break;
	case Of::jobs:
		for (const auto &[n, s] : run.jobs.all())	// likely of who asked
			if (!s.making)
				for (const Name &m : run.jobs.made_of(n))
					want(run, out, m, g.holds_up, s.from);
		break;
	case Of::round: break;	// (reduce)
	case Of::value: want(run, out, g.name, g.holds_up); break;
	case Of::log:
		if (!run.lane.logs().holder(g.name))	// (a log in its storage holds it not, written or being written)
			out.push_back(Want{ .name = g.name, .holds_up = g.holds_up, .peer = true, .of = Class::bulk });
		break;
	}
	return out;
}

// a group looks at whether n is held, or coming: the request; the tokens and what the last stage hands on, of which
// its jobs are made; the parts and the sums of its all-reduce, and their slices; its one value
bool reads_value(const Env &env, const Need &g, const Name &n)
{
	using Of = Need::Of;
	switch (g.of) {
	case Of::request: return n.kind == Kind::request;
	case Of::jobs: return n.kind == Kind::token || env.graph.head_input(n);
	case Of::round:	// (the head's: the parts it gathers are of shards of other stages)
		if (n.step != g.step || n.round != g.round.round)
			return false;
		if (n.kind == Kind::sum)
			return n.at == g.round.stage;
		return n.kind == Kind::part && (env.layout.stage(n.at) == g.round.stage ||
						std::any_of(g.round.gathered.begin(), g.round.gathered.end(), [&](const Name &p) { return p.at == n.at; }));
	case Of::value:
	case Of::log: return n == g.name;
	}
	return true;
}

// A sum (or a sum's slice) it lacks comes two ways, both open as long as it lacks it: of a node that holds it, or made
// here of its parts. So its parts are asked for, each of its counterpart, and the sum besides, lazily (Want::lazy): a
// value like any other whose maker is this node, soon while each part it lacks is on its way (Asker::ask_one). Here,
// what is wanted at a place of it: a part, the sum, one of the sum's other slices
std::optional<Want> want_at(const Reduce &r, size_t place, HoldsUp up)
{
	if (r.over)
		return std::nullopt;
	const auto want = [&](const Name &n, bool lazy = false) { return Want{ .name = n, .lazy = lazy, .holds_up = up }; };
	if (place < r.parts.size())
		return r.lacks_part(place) ? std::optional(want(r.parts[place].name)) : std::nullopt;
	if (place == r.parts.size())
		return r.sum.held ? std::nullopt : std::optional(want(r.sum.name, true));
	const Reduce::Value &s = r.slices[place - r.parts.size() - 1];
	return s.held ? std::nullopt : std::optional(want(s.name));
}

// ---- kept from one settle to the next

std::vector<char> Wanted::laid_out(const Lane &lane, std::vector<Need> &anew)
{
	std::vector<char> fresh;
	std::vector<Routed> was = std::exchange(needs_, {});
	size_t k = 0;	// (they keep their order: each looked for past the last found)
	for (Need &n : anew) {
		Routed &g = needs_.emplace_back();
		g.need = std::move(n);
		if (g.need.of != Need::Of::round)
			continue;
		const auto one = std::find_if(was.begin() + (ptrdiff_t)k, was.end(), [&](const Routed &x) { return x.reduce && x.need.round.sum == g.need.round.sum; });
		fresh.resize(needs_.size());
		if (one == was.end()) {
			g.reduce = reduce(lane, g.need.round);
			fresh.back() = true;
		} else {
			g.reduce = std::move(one->reduce);
			k = (size_t)(one - was.begin()) + 1;
		}
	}
	return fresh;
}

void Wanted::kept_up(const RunNow &run, std::vector<Need> *anew, const Changes &since, Fetch &f)
{
	std::vector<char> fresh;
	if (anew)
		fresh = laid_out(run.lane, *anew);
	fresh.resize(needs_.size());
	f.groups_are(needs_.size());
	std::vector<size_t> places;
	for (size_t i = 0; i < needs_.size(); i++) {
		Routed &g = needs_[i];
		const auto reads = [&](const Name &n) { return reads_value(run.lane.env(), g.need, n); };
		if (!g.reduce) {
			if (anew || std::any_of(since.held.begin(), since.held.end(), reads) || std::any_of(since.coming.begin(), since.coming.end(), reads))
				f.want(i, routes(run, g.need));
			continue;
		}
		Reduce &r = *g.reduce;
		places.clear();
		bool all = anew != nullptr;
		if (!fresh[i])
			for (const Name &n : since.held)
				all |= reads(n) && held_other(run.lane, g.need.round, r, n, places);
		const auto at = [&](size_t p) { f.want(i, p, want_at(r, p, g.need.holds_up)); };
		if (all) {
			f.places_are(i, r.size());
			for (size_t p = 0; p < r.size(); p++)
				at(p);
		} else
			for (size_t p : places)
				at(p);
	}
	f.said();
}

}	// namespace protocol
