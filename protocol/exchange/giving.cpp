// What is done with what others ask of an owner: answered, kept, and let go of.
#include "protocol/exchange/giving.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <map>

namespace protocol {

// An ask: given, if the owner holds what is asked; else what it makes or reads for who asks is begun (make_for), and
// the ask is kept where asks are (Switches::asks_kept) if the owner is to have what is asked. Asked only if it holds it
// (Ask::ready): nothing kept of the ask, nothing made for it, but of what it holds in its storage (Owner::stores)
void Giving::answer(Owner &o, const Ask &a, int32_t from, uint64_t echo, int32_t shard) const
{
	const bool more = spare(a.name, shard);
	const Values::Bytes b = o.to_give(a.name);
	if (!b && a.ready && !o.stores(a.name))
		return;
	if (!b) {
		make_for(o, a.name, from, more);
		if (switches.asks_kept && o.will_have(a.name))
			o.out.keep(a.name, from, { a.off, a.len }, now, echo, more);
		return;
	}
	o.asked(a.name, now, more);
	up.give(from, a, b, echo, now, ev.link(from), more);
}

// what the owner makes or reads for who asks is a job of its: asked again, it is asked for still, and only one more
// copy while it is that for all who asked
void Giving::make_for(Owner &o, const Name &n, int32_t from, bool spare) const
{
	Give &g = o.out;
	if (auto it = g.jobs.find(n); it != g.jobs.end()) {
		it->second.used = now;
		if (it->second.spare && !spare) {
			it->second.spare = false;
			g.jobs_changed++;
		}
	} else if (o.makes_on_demand(n)) {
		g.jobs[n] = Job{ false, now, from, spare };
		g.jobs_changed++;
		g.used(now);
	}
}

// what it made for others goes once no one asked for so long, and what it was to once no one did for a timeout
//
// Looked for when the earliest of them may have gone (Give::used_since), not each time
void Giving::expire(Give &g, Values &v, uint64_t value_after) const
{
	const auto job_goes = [&](const auto &kv) { return !kv.second.making && now - kv.second.used > ev.timeout; };
	const auto value_goes = [&](const Name &, const Values::Held &h) { return h.kept == Values::Kept::asked && now - h.used > value_after; };
	if (!Give::gone_by(g.used_since, now, std::min(value_after, ev.timeout))) {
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
// (Timing::asks_kept_for), or once it makes the value no more. That last the asker is told at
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
		const Values::Bytes b = o.to_give(n);
		const bool keep = b || o.will_have(n);
		if (b && !dry)
			o.asked(n, now, std::all_of(it->second.begin(), it->second.end(), [](const auto &a) { return a.second.spare; }));
		bool any = false;
		for (auto a = it->second.begin(); a != it->second.end();)
			if (b || !keep || now - a->second.at > times.asks_kept_for()) {
				any = true;
				if (dry)
					break;
				if (!b && !keep)
					no_more.insert(a->first);
				for (const Awaited::Run &r : a->second.runs)
					if (b)
						up.give(a->first, Ask{ n, r.off, r.len }, b, a->second.echo, a->second.at, ev.link(a->first), a->second.spare);
				a = it->second.erase(a);
			} else
				++a;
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
	std::set<Name> names;	// in the order of the names, as all of them are looked at
	for (const Name &n : held_changed) {
		names.insert(n);
		if (n.slice < 0 && (n.kind == Kind::part || n.kind == Kind::sum))
			for (int k = 0; k < layout.P; k++)
				names.insert(slice_name(n, k));
	}
	for (const Name &n : names)
		if (auto it = g.awaited.find(n); it != g.awaited.end()) {
			look(it, false);
			if (it->second.empty())
				g.awaited.erase(it);
		}
	if (verify)
		for (auto it = g.awaited.begin(); it != g.awaited.end(); ++it)
			if (look(it, true)) {
				net.log(std::format("node {}: lane {}: an ask it kept for {} was to be looked at", id, o.reading().lane, it->first.str()));
				std::abort();
			}
	return no_more;
}

}	// namespace protocol
