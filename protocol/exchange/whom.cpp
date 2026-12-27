#include "protocol/exchange/whom.h"

#include "protocol/evidence/choice.h"

namespace protocol {

Whom who_gives(const Holders &holders, const Want &w, const Asked &a, const Slots &slots, uint64_t now)
{
	const Evidence &ev = holders.evidence();
	if (w.said) {
		const bool there = !a.is_passed(w.hint) && ev.to_ask(w.hint, now);
		return Whom{ there ? w.hint : -1, there };
	}
	const bool word = holders.can_ask(a.from()) && !a.is_passed(a.from()) && ev.answering_entry(a.from(), now) && ev.life_heard(a.from()) == a.from_life() &&
			  (!takes_slot(w) || slots.may(a.from(), now));
	if (word && a.from() == a.to())
		return Whom{ a.from(), true };
	for (int32_t x : { a.to(), a.own() })
		if (holders.gives(x, w, a, slots, now))
			return Whom{ x, true };
	if (const int32_t x = holders.holder(w, a, slots, now); x >= 0)
		return Whom{ x, true };
	holders.check_none_gives(w, a, slots, now);
	return word ? Whom{ a.from(), true } : Whom{};
}

// ---- asks kept: the node that is to make a value

// Asks kept (Switches::asks_kept): a value is asked of the node that is to make it before any node has it, and that
// node keeps the ask and gives the value the moment it has it. In a pipeline that flows the node that takes a value
// waits for the one that makes it, so most values are asked before they are: kept, an ask costs the value one trip from
// the moment it is made; not kept, the asker finds it at its next turn through the candidates.
//
// That a node will make a value is a forecast: its record says where it stands, not that what it waits for will come.
// So it decides nothing but where an ask waits. A node that holds the value is asked before any that is to make it, and
// while an ask waits here the asker goes on looking for a holder, as fast as without asks kept if this node is behind
// others of its stage (Asker::look_on). Without them every ask is of a node that may hold the value now, each candidate
// in its turn, and a request is as right and only slower.

// its counterpart while it is to make the value soon; else another that is to, the farthest first
Whom left_with(const Holders &holders, const Want &w, const Asked &a, uint64_t now)
{
	const Name &n = w.name;
	Whom best;
	const auto take = [&](int32_t x) {	// (of those alike the first)
		if (holders.can_ask(x) && !a.is_passed(x))
			if (const Maker m = to_make(holders, x, n, a, now); m > best.maker)
				best = Whom{ x, false, m };
		return best.maker == Maker::soon;
	};
	if (take(a.to()) || take(a.own()))
		return best;
	if (!w.peer && holders.behind(n, [&](int32_t x) { return take(x) || best.maker == Maker::later; }))
		return best;
	Choice makers(a.to(), a.own());
	for (int32_t x : holders.near(w))
		if (!a.is_passed(x))
			makers.add(x, (int)to_make(holders, x, n, a, now));
	const Classified c = makers.take(holders.turn(w));
	return c.node >= 0 ? Whom{ c.node, false, (Maker)c.kind } : best;
}

// What candidate x is as the node an ask for a value no node is known to hold is left with: one that is to make it soon
// before one that is to later (Graph::makes_soon). The asker's counterpart by the layout (own) that answers and has
// said nothing of the lane is by the layout about to make it, until it says otherwise, so that a request's first value
// is asked of it and which other nodes the asker happens to have heard does not take it from the node the layout gives
// it.
//
// One that stands in for a node taken as gone and has not answered (Asked::stands_in) is by the roster alone, which is
// no evidence: of many nodes gone at once the roster says for long that they are where they were. So one that answers
// and is to make the value is asked before it, and it is asked whether it is there (Asker::ask_one), so that the next
// value goes to it once it is; with no other to ask it is asked for the value itself. The layout's own that has not
// answered is asked for the value all the same: at a request's start no node has heard another, and those that wait
// would all go to the few they happen to have heard. Either is taken to make it no more in this turn if it says nothing
// in an answer's time (Asked::own_silent), until it says it does.
//
// A node that keeps an ask is asked once (Asker::waits_there) and heard once a poll period, and the step wanted moves on meanwhile: what it
// said before the asker began to lack the value (Asked::lacked_since) says less than it has done, never more. So the
// asker's counterpart is taken as to make the value soon until what it said since says later: a record puts the
// layout's node behind another only if it is no older than the want
Maker to_make(const Holders &holders, int32_t x, const Name &n, const Asked &a, uint64_t now)
{
	const Evidence &ev = holders.evidence();
	const Entry *e = ev.answering_entry(x, now);
	if (!e)
		return x != a.own() || a.own_silent() || ev.quiet(x, now) ? Maker::no : a.stands_in() ? Maker::unheard : Maker::soon;
	const Maker m = holders.makes(x, n, now);
	return m == Maker::later && x == a.own() && n.request && e->echo < a.lacked_since() ? Maker::soon : m;
}

}	// namespace protocol
