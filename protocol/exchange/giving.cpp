// What is done with what others ask of an owner: answered, kept, and let go of.
#include "protocol/exchange/giving.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <format>
#include <map>
#include <optional>

namespace protocol {

// An ask, and what is said of what it asks. Held in memory: given, behind what waits before it of its class. Held in the
// storage (Owner::stores): it is there, behind what waits before it; it is read in its turn (Owner::read_for; make_for),
// and the ask is kept, with its place on the link up from now, whenever the value is read, so that what is asked later
// comes behind it. Else it is not held: what the owner makes for who asks is begun (make_for), and the ask is kept where
// asks are (Switches::asks_kept) if the owner is to have what is asked, and that is said; it is no less not held for that.
// Asked only if it holds it (Ask::ready), nothing is kept of the ask nor made for it but of what its storage holds.
//
// No room to keep one more (Give::keep): of what is in the storage it is said to be there all the same, behind all that
// waits; it has no place, and nothing is read for it: its asker says it again, or goes to another. Those that have a
// place want only so much, so one has room in the end. Of what the owner is to make, it is not said to be kept
Answer Giving::answer(Owner &o, const Ask &a, int32_t from) const
{
	if (const Values::Bytes b = o.to_give(a.name, a.of)) {
		const uint32_t ahead = give(o, from, a, b, now, a.of);
		return ahead > 0 && up.reads_next(a.of) ? Answer{ a.name, true, 0, true } : Answer{ a.name, true, ahead };
	}
	if (!o.stores(a.name)) {
		if (a.ready)
			return Answer{ a.name };
		make_for(o, a.name, from, a.of);
		up.let_go(from, a.name);	// (it was in the storage as it was asked before)
		const bool kept = switches.asks_kept && o.will_have(a.name) && o.out.keep(a.name, from, { a.off, a.len }, now, a.of, false);
		return Answer{ a.name, false, 0, false, kept };
	}
	if (!o.out.keep(a.name, from, { a.off, a.len }, now, a.of, true))
		return Answer{ a.name, true, std::max(up.waiting(a.of), 1u) };	// (to be gone from, if that goes down no more)
	make_for(o, a.name, from, a.of);
	up.asked(from, a, a.of, now);
	return up.reads_next(a.of) ? Answer{ a.name, true, 0, true } : Answer{ a.name, true, up.ahead(from, a.name) };
}

uint32_t Giving::give(Owner &o, int32_t to, const Ask &a, const Values::Bytes &b, uint64_t at, Class of) const
{
	o.gave(a.name, of, now);
	return up.give(to, a, b, at, ev.link(to), of);
}

void Giving::over(Owner &o) const
{
	for (const auto &[n, by] : o.out.awaited)
		for (const auto &[from, w] : by)
			up.let_go(from, n);
}

void Giving::let_go(Owner &o, int32_t from, const RequestId &r) const
{
	Give &g = o.out;
	for (auto it = g.awaited.begin(); it != g.awaited.end();) {
		const Name &n = it->first;
		if (const auto a = it->second.find(from); n.request == r && n.kind != Kind::request && n.kind != Kind::token && a != it->second.end()) {
			up.let_go(from, n);
			g.counts(n, from, a->second.stored, false);
			it->second.erase(a);
		}
		it = it->second.empty() ? g.awaited.erase(it) : std::next(it);
	}
}

// what the owner reads of its storage for who asks is to be read (Owner::read_for); what it makes for it is a job of its:
// asked again, it is asked for still
void Giving::make_for(Owner &o, const Name &n, int32_t from, Class of) const
{
	if (o.read_for(n, of, now))
		return;
	Give &g = o.out;
	if (auto it = g.jobs.find(n); it != g.jobs.end())
		it->second.used = now;
	else if (o.makes_on_demand(n)) {
		g.jobs[n] = Job{ false, now, from };
		g.jobs_changed++;
		g.used(now);
	}
}

// The asks `from` left with the owner for what it is to make, said again all at once, as before (AsBefore): each is
// said again as it was said last, and all that is done of an ask said by name is done of it (answer). So what is made
// for it when asked is asked for still, and the ask is kept on from now
void Giving::as_before(Owner &o, int32_t from) const
{
	std::vector<Ask> said;
	for (auto [l, end] = o.out.left.equal_range(from); l != end; ++l) {
		const Awaited &w = o.out.awaited.at(l->second).at(from);
		for (const Awaited::Run &r : w.runs)
			said.push_back(Ask{ l->second, r.off, r.len, false, w.of });
	}
	for (const Ask &a : said)
		answer(o, a, from);
}

// what it made for others, and what it was to, goes once no one asked for a timeout
//
// Looked for when the earliest of them may have gone (Give::used_since), not each time
void Giving::expire(Give &g, Values &v) const
{
	const auto job_goes = [&](const auto &kv) { return !kv.second.making && now - kv.second.used > ev.timeout; };
	const auto value_goes = [&](const Name &, const Values::Held &h) { return h.kept == Values::Kept::asked && now - h.used > ev.timeout; };
	if (!Give::gone_by(g.used_since, now, ev.timeout)) {
		if (verify && (std::any_of(g.jobs.begin(), g.jobs.end(), job_goes) ||
			       std::any_of(v.that_go().begin(), v.that_go().end(), [&](const auto &kv) { return value_goes(kv.first, kv.second); }))) {
			net.log(std::format("node {}: what it made for others was to be looked at", id));
			std::abort();
		}
		return;
	}
	if (std::erase_if(g.jobs, job_goes))
		g.jobs_changed++;
	v.drop(value_goes);
	g.used_since = Give::none;
	for (const auto &[n, job] : g.jobs)
		if (!job.making)
			g.used(job.used);
	for (const auto &[n, h] : v.that_go())
		if (h.kept == Values::Kept::asked)
			g.used(h.used);
}

// The asks it kept: each answered once it holds what was asked, or dropped three poll periods after it was last said
// (Timing::asks_kept_for; by name, or with all its asker left here, as before: as_before), or once it makes the
// value no more. That last the asker is told at
// once, by what the node says of itself: the forecast it left the ask on is over (a node takes an all-reduce's sum of
// another and makes its own part no more), and the asker, which else looks for a holder a candidate a poll period,
// asks at once for what the record says the node holds instead.
//
// An ask kept stands as it was left until what it reads is other: so each time only those are looked at whose value
// came to be held (the names of held_changed; a slice's, the whole it is cut of); and all of them when what it will
// have may be other (Give::WillHave), when the request or a token came (held by
// the request and the step alone: Lane::held), or when the earliest may have waited as long as an ask is kept (Give::kept_since)
std::set<int32_t> Giving::kept(Owner &o, const std::vector<Name> &held_changed) const
{
	Give &g = o.out;
	std::set<int32_t> no_more;	// the askers of asks dropped as what it makes no more
	// the asks for a name: given, dropped, or left; dry: only whether any would be given or dropped
	auto look = [&](std::map<Name, std::map<int32_t, Awaited>>::iterator it, bool dry) {
		const Name &n = it->first;
		const bool will = o.will_have(n);
		std::array<std::optional<Values::Bytes>, classes> of;	// by class, what it holds for its askers, once looked for
		bool any = false;
		for (auto a = it->second.begin(); a != it->second.end();) {
			std::optional<Values::Bytes> &held = of[(size_t)a->second.of];
			if (!held)
				held = o.to_give(n, a->second.of);
			const Values::Bytes &b = *held;
			const bool keep = b || will;
			if (b || !keep || now - a->second.at > times.asks_kept_for()) {
				any = true;
				if (dry)
					break;
				Awaited &w = a->second;
				if (b && !(w.stored && now - w.at > times.said_still(ev.link(a->first))))
					for (const Awaited::Run &r : w.runs)	// (judged by when it came, however late it is given)
						give(o, a->first, Ask{ n, r.off, r.len }, b, w.at, w.of);
				else {
					up.let_go(a->first, n);
					if (!keep)
						no_more.insert(a->first);
				}
				g.counts(n, a->first, w.stored, false);
				a = it->second.erase(a);
			} else
				++a;
		}
		return any;
	};
	const Give::WillHave will = o.will_have_by();
	bool all = g.will_have != will || Give::gone_by(g.kept_since, now, times.asks_kept_for()) ||
		   std::any_of(held_changed.begin(), held_changed.end(), [](const Name &n) { return n.kind == Kind::request || n.kind == Kind::token; });
	if (all) {
		g.will_have = will;
		g.kept_since = Give::none;
		for (auto it = g.awaited.begin(); it != g.awaited.end();) {
			look(it, false);
			for (const auto &[from, a] : it->second)
				g.kept_since = std::min(g.kept_since, a.at);
			it = it->second.empty() ? g.awaited.erase(it) : std::next(it);
		}
		return no_more;
	}
	if (g.awaited.empty())
		return no_more;
	std::set<Name> names;	// those asked for, in the order of the names, as all of them are looked at
	for (const Name &n : held_changed) {
		if (g.awaited.count(n))
			names.insert(n);
		if (n.slice < 0 && (n.kind == Kind::part || n.kind == Kind::sum))	// (and its slices that are: Name's order has them by the slice)
			for (auto it = g.awaited.lower_bound(slice_name(n, 0)); it != g.awaited.end() && it->first.at == n.at && it->first.slice >= 0;) {
				const Name one = slice_name(n, it->first.slice);
				if (it->first == one)
					names.insert(one);
				it = g.awaited.lower_bound(it->first < one ? one : slice_name(n, one.slice + 1));
			}
	}
	for (const Name &n : names) {
		const auto it = g.awaited.find(n);
		look(it, false);
		if (it->second.empty())
			g.awaited.erase(it);
	}
	if (verify)
		for (auto it = g.awaited.begin(); it != g.awaited.end(); ++it)
			if (look(it, true)) {
				net.log(std::format("node {}: an ask it kept for {} was to be looked at", id, it->first.str()));
				std::abort();
			}
	return no_more;
}

}	// namespace protocol
