#include "protocol/exchange/wants.h"

#include <algorithm>
#include <set>
#include <utility>

namespace protocol {

// ---- the weights and the tables

Ranges weights_wants(const Env &env, const Residence &res, const std::map<Name, Asked> &asked, bool first, bool pressed, int storing)
{
	Ranges out;
	if (!res.pulled)
		return out;
	const bool copy = one_more_copy(res, first);
	const int givers = std::clamp(storing, 1, env.terms.link.givers_at_once());
	for (const Name &n : res.lacked(givers * Residence::of_each))
		if (!copy || !pressed || asked.count(n))
			out.wants.push_back(Want{ .name = n, .of = copy ? Class::spare : Class::bulk });
	out.places = copy ? 0 : std::min(givers, res.pulled->to_come());
	return out;
}

// ---- the headers

std::vector<Want> headers_wants(const Evidence &ev, const Headers &headers, const HeadersWanted &kept, const std::map<Name, Asked> *run_asked, uint64_t now)
{
	std::vector<Want> wants;
	for (const auto &[requester, m] : kept.more) {
		if (!ev.to_ask(m.x, now))	// (until another says so)
			continue;
		const auto want = [&](const Name &n) {
			if (!headers.holds(n) && !(run_asked && run_asked->count(n)))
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

std::vector<Need> needs_of(const Lane &lane, const std::vector<Name> &fill)
{
	std::vector<Need> out = needs(lane);
	for (const Name &n : fill)
		out.push_back(log_need(n));
	return out;
}

WantsBy wants_by(const Lane &lane, const Jobs &jobs, const Placement &placement, const Residence &res, int32_t request_said, const std::vector<Name> &fill)
{
	const NeedsBy needs = needs_by(lane);
	return WantsBy{ needs, needs.request ? -1 : request_said, jobs.changes(), placement.changes(), res.stored_changes, fill };
}

namespace {

// a value a step waits for, unless the lane holds it (what it makes itself when asked, it asks of no one: a step's rows
// of the tables its own storage holds)
void want(const Lane &lane, const Jobs &jobs, std::vector<Want> &out, const Name &n, HoldsUp up, int32_t hint = -1)
{
	if (!lane.holds(n) && !jobs.makes(n))
		out.push_back(Want{ .name = n, .hint = hint, .holds_up = up, .of = Class::step });
}

}	// namespace

// What it lacks of a lane's request, in the order it asks for it, need by need, each name once: where it is first
// said, with what is said there of who may hold it
std::vector<Want> wants(const Lane &lane, const Jobs &jobs, int32_t request_said, const std::vector<Need> &needs)
{
	std::vector<Want> out;
	std::set<Name> seen;
	const auto add = [&](const Want &w) {
		if (seen.insert(w.name).second)
			out.push_back(w);
	};
	for (const Need &g : needs)
		if (g.of == Need::Of::round) {
			const Reduce r = reduce(lane, g.round);
			for (size_t i = 0; i < r.size(); i++)
				if (const std::optional<Want> w = want_at(r, i, g.holds_up))
					add(*w);
		} else
			for (const Want &w : routes(lane, jobs, request_said, g))
				add(w);
	return out;
}

// the names a need is asked by, as things are: by which values are held and which are coming (reads_value says which
// names it looks at)
std::vector<Want> routes(const Lane &lane, const Jobs &jobs, int32_t request_said, const Need &g)
{
	using Of = Need::Of;
	std::vector<Want> out;
	switch (g.of) {
	case Of::request: want(lane, jobs, out, request_name(lane.request), g.holds_up, request_said); break;
	case Of::jobs:
		for (const auto &[n, s] : jobs.all())	// likely of who asked
			if (!s.making)
				for (const Name &m : jobs.made_of(n))
					want(lane, jobs, out, m, g.holds_up, s.from);
		break;
	case Of::round: break;	// (reduce)
	case Of::value: want(lane, jobs, out, g.name, g.holds_up); break;
	case Of::log:
		if (!lane.logs.holder(g.name))	// (a log in its storage holds it not, written or being written)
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
	case Of::jobs: return n.kind == Kind::token || (n.kind == Kind::handed && n.at == env.graph.LAST());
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
// value like any other whose maker is this node, soon while each part it lacks is on its way (Asker::ask_for). Here,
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

}	// namespace protocol
