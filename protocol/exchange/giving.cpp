#include "protocol/exchange/giving.h"

#include <algorithm>
#include <format>

namespace protocol {

namespace {

Give::Most most_of(const Env &env, bool makes)
{
	return { Give::stored_most(env.own, env.times.ask_again(env.terms.link)), makes ? Give::to_make_most(env.layout, env.terms) : 0 };
}

}	// namespace

Giver::Giver(const Env &env, const Switches &switches, const Verifier &verify, const Evidence &ev, Uplink &up, Holdings &holdings)
	: env_(env), switches_(switches), verify_(verify), ev_(ev), up_(up), holdings_(holdings),
	  give_{ Give(most_of(env, false)), Give(most_of(env, false)), Give(most_of(env, true)) }
{
}

// ---- a datagram's asks

Giver::Said Giver::answer(const Datagram &d, const Self &self, uint64_t now)
{
	Said out;
	if (d.as_before) {
		AsBefore kept;
		for (const Give &g : give_) {
			const AsBefore of = g.as_before(d.from);
			kept.count += of.count;
			kept.digest ^= of.digest;
		}
		out.as_before = AsBefore::Answer{ kept == *d.as_before, d.as_before->digest };
		if (out.as_before->same)
			for (Holding c : { Holding::weights, Holding::logs, Holding::run })
				as_before(c, d.from, self, now);
	}
	std::vector<Answer> &said = out.answers;
	for (const Ask &a : d.asks) {
		Answer s{ a.name };
		if (const std::optional<Holding> c = holdings_.of(a.name))
			s = answer(*c, a, d.from, self, now);
		if (said.empty() || said.back().name != a.name)
			said.push_back(s);
		else if (s.held)
			said.back() = said.back().held && !said.back().reading && (s.reading || said.back().ahead <= s.ahead) ? said.back() : s;
		else if (!said.back().held)
			said.back().kept = said.back().kept || s.kept;
	}
	return out;
}

// Answers one ask. The value is held in memory: it is given, behind what waits ahead of it in its class. It is in the
// storage (stores): the answer says it is there, behind what waits ahead of it; it is read in its turn (Holdings::start), and
// the ask is kept, with its position on the uplink from now whenever the value is read, so that what is asked later
// comes behind it. Else it is not held: what the run makes for askers is begun (Holdings::start), and where asks are kept
// (Switches::asks_kept) the ask is kept if the value is to be had, and the answer says so; it is no less not held for
// that. An ask only for a value held now (Ask::ready) has nothing kept of it and nothing made for it, except from what
// its storage holds.
//
// When the quota of kept asks is full (Give::keep): a value in the storage is said to be there all the same, behind all
// that waits; the ask has no position, and nothing is read for it: its asker repeats it, or goes to another node. The
// asks that have a position want only so much, so there is room in the end. For a value to be made, the answer does not
// say the ask is kept.
Answer Giver::answer(Holding c, const Ask &a, int32_t from, const Self &self, uint64_t now)
{
	Give &g = give_[(size_t)c];
	if (const Values::Bytes b = holdings_.gives(c, a.name, a.of)) {
		holdings_.gave(c, a.name, from, a.of, now);
		const uint32_t ahead = up_.give(from, a, b, now, ev_.link(from), a.of);
		return ahead > 0 && up_.reads_next(a.of) ? Answer{ a.name, true, 0, true } : Answer{ a.name, true, ahead };
	}
	if (!holdings_.stores(c, a.name)) {
		if (a.ready)
			return Answer{ a.name };
		holdings_.start(c, a.name, from, a.of, now);
		up_.let_go(from, a.name);	// (it was in the storage as it was asked before)
		const bool kept = switches_.asks_kept && holdings_.will_have(c, self, a.name) && g.keep(a, from, now, false);
		return Answer{ a.name, false, 0, false, kept };
	}
	if (!g.keep(a, from, now, true))
		// (to be gone from, if that goes down no more)
		return Answer{ a.name, true, std::max(up_.waiting(a.of), 1u) };
	holdings_.start(c, a.name, from, a.of, now);
	up_.asked(from, a, a.of, now);
	return up_.reads_next(a.of) ? Answer{ a.name, true, 0, true } : Answer{ a.name, true, up_.ahead(from, a.name) };
}

// The asks `from` left with a holding for what it is to make were said again all at once, as before (AsBefore): each
// counts as said again as it was last said, and all that is done for an ask said by name is done for it (answer). So
// what is made for it on demand stays asked for, and the ask is kept on from now.
void Giver::as_before(Holding c, int32_t from, const Self &self, uint64_t now)
{
	for (const Ask &a : give_[(size_t)c].left_by(from))
		answer(c, a, from, self, now);
}

void Giver::let_go(int32_t from, const RequestId &r)
{
	for (Give &g : give_)
		g.drop(
			from, [&](const Name &n) { return n.request == r && !in_header(n); }, [&](const Name &n) { up_.let_go(from, n); });
}

void Giver::run_changed()
{
	give_[(size_t)Holding::run].clear([&](int32_t from, const Name &n) { up_.let_go(from, n); });
	will_have_[(size_t)Holding::run] = {};
}

// A kept ask stays as it was left until something it depends on changes. So each call examines only the asks whose
// value came to be held (held_changed; for a slice, also the whole it is cut from); and all of them when what the
// holding is to have may have changed (Holdings::WillHave), when the request or a token came (held by the request and the
// step alone), or when the earliest may have waited as long as an ask is kept (Give::due).
//
// When an ask is dropped because the value is to be had no more, its asker is told at once, by what the node says of
// itself: the forecast the ask was left on is over (a node takes an all-reduce's sum from another and makes its own
// part no more). The asker, which would otherwise look for a holder at one candidate per poll period, asks at once for
// what the record says the node holds.
std::set<int32_t> Giver::kept(Holding c, const std::vector<Name> &held_changed, const Self &self, uint64_t now)
{
	Give &g = give_[(size_t)c];
	const Give &has = g;
	const Timing &times = env_.times;
	std::set<int32_t> no_more;	// the askers of asks dropped as to be had no more
	// What becomes of the asks kept for a name, asker by asker: given or dropped (true: it is kept no more), or
	// left. dry: only whether it would be given or dropped
	const auto goes_of = [&](const Name &n, bool dry) {
		// (by class, what it holds for its askers, once looked for)
		return [&, dry, will = holdings_.will_have(c, self, n), of = std::array<std::optional<Values::Bytes>, classes>{}](int32_t from, const Awaited &w) mutable {
			std::optional<Values::Bytes> &held = of[(size_t)w.of];
			if (!held)
				held = holdings_.gives(c, n, w.of);
			const Values::Bytes &b = *held;
			const bool keep = b || will;
			if (!(b || !keep || now - w.at > times.asks_kept_for()))
				return false;
			if (dry)
				return true;
			if (b && !(w.stored && now - w.at > times.said_still(ev_.link(from))))
				// (judged by when it came, however late it is given)
				for (const Awaited::Run &r : w.runs) {
					holdings_.gave(c, n, from, w.of, now);
					up_.give(from, Ask{ n, r.off, r.len }, b, w.at, ev_.link(from), w.of);
				}
			else {
				up_.let_go(from, n);
				if (!keep)
					no_more.insert(from);
			}
			return true;
		};
	};
	const bool other = will_have_[(size_t)c].changed(holdings_.will_have_by(c, self));
	if (other || has.due(now, times.asks_kept_for()) || std::any_of(held_changed.begin(), held_changed.end(), in_header)) {
		g.settle_all([&](const Name &n) { return goes_of(n, false); });
		return no_more;
	}
	for (const Name &n : has.asked_of(held_changed))	// (in the order of the names, as all of them are looked at)
		g.settle(n, goes_of(n, false));
	const Name *missed = nullptr;
	verify_.check(
		[&] {
			missed = has.first_to_go([&](const Name &n) { return goes_of(n, true); });
			return !missed;
		},
		[&] { return std::format("an ask it kept for {} was to be looked at", missed->str()); });
	return no_more;
}

}	// namespace protocol
