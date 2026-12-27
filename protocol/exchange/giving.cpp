#include "protocol/exchange/giving.h"

#include <algorithm>
#include <utility>

namespace protocol {

namespace {

// the asks kept for what holding c has in the storage
Give stored(const Env &env, const Verifier &verify, const Holdings &holdings, Holding c)
{
	return Give(env, verify, holdings, c, Give::stored_most(env.own, env.again()));
}

}	// namespace

Giver::Giver(const Env &env, const Verifier &verify, const Evidence &ev, Uplink &up, Holdings &holdings)
	: env_(env), ev_(ev), up_(up), holdings_(holdings),
	  give_{ stored(env, verify, holdings, Holding::weights), stored(env, verify, holdings, Holding::logs), stored(env, verify, holdings, Holding::run) }
{
}

// ---- a datagram's asks

Giver::Said Giver::answer(const Datagram &d, const Self &self, uint64_t now)
{
	Said out;
	if (d.as_before && keeping_) {
		const Keeping::Again again = keeping_->as_before(*d.as_before, d.from);
		out.as_before = again.answer;
		// (all that is done for an ask said by name is done for each: so what is made for it on demand stays asked for)
		for (const Ask &a : again.asks)
			answer(Holding::run, a, d.from, self, now);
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
// comes behind it. Else it is not held: what the run makes for askers is begun (Holdings::start), and an ask of the run
// may be kept for what it has yet to make (Keeping), which the answer says; it is no less not held for that. An ask only
// for a value held now (Ask::ready) has nothing kept of it and nothing made for it, except from what its storage holds.
//
// When the quota of kept asks is full (Give::keep): a value in the storage is said to be there all the same, behind all
// that waits; the ask has no position, and nothing is read for it: its asker repeats it, or goes to another node. The
// asks that have a position want only so much, so there is room in the end.
Answer Giver::answer(Holding c, const Ask &a, int32_t from, const Self &self, uint64_t now)
{
	Give &g = give_[(size_t)c];
	if (const Values::Bytes b = holdings_.gives(c, a.name, a.of)) {
		holdings_.gave(c, a.name, from, a.of, now);
		const uint32_t ahead = up_.give(from, a, b, now, ev_.link(from), a.of);
		return ahead > 0 && up_.reads_next(a.of) ? Answer{ a.name, true, 0, true } : Answer{ a.name, true, ahead };
	}
	Keeping *const keeping = c == Holding::run ? keeping_ : nullptr;
	// What it makes when asked is as what it reads: it has it, and the ask stays here until it is made, so that the
	// asker waits at this node and goes to no other. One that asks only for what is ready begins nothing.
	if (!holdings_.stores(c, a.name) && (a.ready || !holdings_.made_when_asked(c, a.name))) {
		if (a.ready)
			return Answer{ a.name };
		holdings_.start(c, a.name, from, a.of, now);
		up_.let_go(from, a.name);	// (it was in the storage as it was asked before)
		const bool kept = keeping && keeping->keep(a, from, self, now);
		if (kept)
			g.forget(a.name, from);	// (an ask is kept in one place)
		return Answer{ a.name, false, 0, false, kept };
	}
	if (!g.keep(a, from, now))
		// (to be gone from, if that goes down no more)
		return Answer{ a.name, true, std::max(up_.waiting(a.of), 1u) };
	if (keeping)
		keeping->forget(a.name, from);
	holdings_.start(c, a.name, from, a.of, now);
	up_.asked(from, a, a.of, now);
	return up_.reads_next(a.of) ? Answer{ a.name, true, 0, true } : Answer{ a.name, true, up_.ahead(from, a.name) };
}

void Giver::let_go(int32_t from, const RequestId &r)
{
	for (Give &g : give_)
		for (const Name &n : g.let_go(from, r))
			up_.let_go(from, n);
	if (keeping_)
		keeping_->let_go(from, r);
}

void Giver::run_changed()
{
	for (const auto &[from, n] : give_[(size_t)Holding::run].clear())
		up_.let_go(from, n);
	if (keeping_)
		keeping_->run_changed();
}

// When an ask is dropped because the value is to be had no more, its asker is told at once, by what the node says of
// itself: the forecast the ask was left on is over (a node takes an all-reduce's sum from another and makes its own
// part no more). The asker, which would otherwise look for a holder at one candidate per poll period, asks at once for
// what the record says the node holds.
std::set<int32_t> Giver::kept(Holding c, const std::vector<Name> &held_changed, const Self &self, uint64_t now)
{
	std::vector<Give::Gone> gone = give_[(size_t)c].look(held_changed, self, now);
	const size_t stored = gone.size();	// (those asked for what the storage held; the rest were left)
	if (c == Holding::run && keeping_)
		for (Give::Gone &g : keeping_->due(held_changed, self, now))
			gone.push_back(std::move(g));
	std::set<int32_t> no_more;
	const Give::Gone *before = nullptr;
	Values::Bytes bytes;	// ... of that one's value: one copy for all that ask for it
	for (size_t i = 0; i < gone.size(); i++) {
		const Give::Gone &g = gone[i];
		// (what was read is not given to one that says its ask no more)
		const bool unsaid = i < stored && now - g.ask.at > env_.times.said_still(ev_.link(g.from));
		if (g.fate != Give::Fate::given || unsaid) {
			up_.let_go(g.from, g.name);
			if (g.fate == Give::Fate::no_more)
				no_more.insert(g.from);
			continue;
		}
		if (!before || before->name != g.name || before->ask.of != g.ask.of)
			bytes = holdings_.gives(c, g.name, g.ask.of);
		before = &g;
		holdings_.gave(c, g.name, g.from, g.ask.of, now);
		for (const Awaited::Run &r : g.ask.runs)	// (judged by when it came, however late it is given)
			up_.give(g.from, Ask{ g.name, r.off, r.len }, bytes, g.ask.at, ev_.link(g.from), g.ask.of);
	}
	return no_more;
}

}	// namespace protocol
