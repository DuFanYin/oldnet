#include "protocol/exchange/whom.h"

#include <algorithm>
#include <climits>
#include <format>
#include <utility>

namespace protocol {

// One of the candidates that this turn is not through with (Asked::passed): no node is settled on for good, nor any
// judged to hold the value not.
//
// - the node that gives it: one that holds it by its own word or by a piece that came of it (Asked::from), if it is
//   the one asked, so that a value comes of one node while that one gives; one whose record says it holds it, a
//   fact: the one asked last, else the asker's counterpart, else another (giver); else that node of its word;
// - else the node an ask is left with (left_with), where asks are kept;
// - else the next of them all, by its name (by_name): one of them may hold it and its record not say so.
//
// That it was asked by name is held against no node: one that says since that it holds the value, or is to make it, is
// one of the above at once, whether the turn came past it or not. None left by name: the turn is over, and begins again
// (Asker::ask_for)
Whom whom(const Env &env, const Switches &switches, const Verifier &verify, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now,
	  const std::vector<const Fetch *> &asks, const Want &w, const Asked &a, const RequestId *request, uint32_t turn, const Far *far)
{
	if (w.said) {	// (of the node that says it has it, and of no other)
		const bool there = !a.is_passed(w.hint) && ev.to_ask(w.hint, now);
		return Whom{ there ? w.hint : -1, there };
	}
	const bool word = a.from >= 0 && a.from != env.id && !a.is_passed(a.from) && ev.answering_entry(a.from, now) && ev.life_heard(a.from) == a.from_life;
	if (word && a.from == a.to)
		return Whom{ a.from, true };
	const auto gives = [&](int32_t x) {
		const Entry *e = candidate(env, ev, x) && !a.is_passed(x) ? ev.answering_entry(x, now) : nullptr;
		return e && holds(env, ev, now, x, *e, w.name, request);
	};
	for (int32_t x : { a.to, a.own, giver(env, ev, placement, shard, now, asks, w, a, request, turn, far) })
		if (x >= 0 && gives(x))
			return Whom{ x, true };
	verify.check(
		[&] {	// none of its candidates says it holds it
			if (!far || (w.name.kind != Kind::handed && w.name.kind != Kind::sum))
				return true;
			const std::vector<int32_t> xs = candidates(env, ev, placement, shard, w);
			return std::none_of(xs.begin(), xs.end(), gives);
		},
		[&] { return std::format("it finds none that holds {}, and one says so", w.name.str()); });
	if (word)
		return Whom{ a.from, true };
	if (const Whom m = switches.asks_kept ? left_with(env, switches, ev, placement, shard, now, asks, w, a, request, turn, far) : Whom{}; m.x >= 0)
		return m;
	return by_name(env, ev, placement, shard, now, w, a, turn);
}

Own own_node(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now, const Want &w, const Asked &a)
{
	if (w.said)
		return Own{ -1, false, a.own_silent };
	// (a log's value any node of the stage holds alike: no counterpart)
	const int32_t own = w.peer ? -1 : counterpart(env, placement, shard, w.name);
	return Own{ own, stands_in(env, ev, placement, shard, now, own, w.name), a.own_silent && own == a.own };
}

ByName by_name(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now, const Want &w, const Asked &a, uint32_t turn, int32_t but,
	       int32_t but_on)
{
	const auto may = [&](int32_t x) {
		return x != but && !(but_on >= 0 && placement.listed_on(x, but_on)) && candidate(env, ev, x) && !a.is_passed(x) && !(a.own_silent && x == a.own) &&
		       (!ev.quiet(x, now) || ev.ask_due(x, now));
	};
	const Candidates c = candidates_of(env, shard, w);
	const uint64_t begin = placement.spread(c, turn);
	ByName d;
	d.named = a.named;
	// The hint before any other: of the request itself, a node heard to say it has it, whether it answers yet or
	// not (once had, it has it); and then its requester, which has it
	const int32_t first[] = { w.hint, w.name.kind == Kind::request ? c.also : -1 };
	if (!d.named.begun) {
		d.named = Placement::Turn{ true, false, begin, begin };
		for (int32_t x : first)
			if (may(x)) {
				d.x = x;
				return d;
			}
	}
	for (int k = 0; k < skipped_most; k++) {
		const std::optional<int32_t> x = placement.next(c, d.named, begin);
		if (!x) {
			d.over = true;
			return d;
		}
		if (*x != first[0] && *x != first[1] && may(*x)) {
			d.x = *x;
			return d;
		}
	}
	return d;
}

// another that says it holds the value. What a stage's nodes log alike, by how far each one's log is (Far): the first
// on from the asker's place, those whose log has just come to it before those farther, so that many askers take many of
// them, and the farthest, whom those behind ask, are asked last. Any other value, of its candidates near the asker's
// place (near), from the asker's turn on.
//
// Every node whose record says it holds the value is found, whichever is taken: the logs that hold it are those of the
// stage that makes it (a sum: that adds it) and, of what a stage hands on, of the next, which takes it; and how far
// each node's is the order has as its record says it (log_says). A value to fill its own stage's log is taken of that
// stage's first
int32_t giver(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now, const std::vector<const Fetch *> &asks, const Want &w,
	      const Asked &a, const RequestId *request, uint32_t turn, const Far *far)
{
	const Name &n = w.name;
	const auto gives = [&](int32_t x) {
		const Entry *e = candidate(env, ev, x) && !a.is_passed(x) ? ev.answering_entry(x, now) : nullptr;
		return e && holds(env, ev, now, x, *e, n, request);
	};
	if (far && (n.kind == Kind::handed || n.kind == Kind::sum)) {	// what every node of a stage logs alike
		const int own = shard >= 0 ? env.layout.stage(shard) : -1, made = n.kind == Kind::handed ? n.at : env.graph.adding_stage(n.at, n.round);
		const int taken = n.kind == Kind::handed && made + 1 < env.layout.G ? made + 1 : -1;
		const int first = w.peer && own == taken ? taken : made;
		const int32_t from = (int32_t)(turn * (uint32_t)env.layout.P % (uint32_t)env.layout.N);
		// what no step waits for: of one that is asked for none of it yet, while fewer give than are to at
		// once; else of the one that is asked for the least
		const std::map<int32_t, int> given = in_bulk(asks, w);
		std::pair<int, int32_t> least{ INT_MAX, -1 };
		for (const auto &[x, much] : given)
			if (gives(x))
				least = std::min(least, { much, x });
		if (given.size() < (size_t)env.terms.link.givers_at_once() || least.second < 0)
			for (int s : { first, first == made ? taken : made })
				if (const int32_t x = s < 0 ? -1 : far->holder(s, n.step, from, [&](int32_t y) { return !given.count(y) && gives(y); }); x >= 0)
					return x;
		return least.second;
	}
	Choice givers(a.to, a.own);
	for (int32_t x : near(env, ev, placement, shard, w, turn))
		givers.add(x, gives(x));
	return least_asked(env, asks, w, givers, turn).node;
}

int32_t counterpart(const Env &env, const Placement &placement, int32_t shard, const Name &n) { return shard >= 0 ? placement.counterpart(n, shard, env.id) : -1; }

bool stands_in(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now, int32_t own, const Name &n)
{
	return own >= 0 && !ev.answering_entry(own, now) && placement.counterpart(n, shard, env.id, true) != own;
}

// What no step waits for is wanted several at once, and asked of as many nodes at once as the link down takes links up:
// each gives one after another, and none has its link up idle while another has more to give. How many each is asked
// for now, of all this node's holdings (of what a step waits for: none is counted)
std::map<int32_t, int> in_bulk(const std::vector<const Fetch *> &asks, const Want &w)
{
	std::map<int32_t, int> of;
	if (w.of != Class::step)
		for (const Fetch *f : asks)
			for (const auto &[x, n] : f->in_bulk())
				of[x] += n;
	return of;
}

// ... of several alike the one that is asked for the least, and none beside them once they are enough, if one of them
// will do
Classified least_asked(const Env &env, const std::vector<const Fetch *> &asks, const Want &w, const Choice &c, uint32_t turn)
{
	if (w.of == Class::step)
		return c.take(turn);
	const std::map<int32_t, int> of = in_bulk(asks, w);
	const bool enough = of.size() >= (size_t)env.terms.link.givers_at_once();
	return c.take(turn, [&](int32_t x) {
		const auto n = of.find(x);
		return n != of.end() ? n->second : enough ? INT_MAX : 0;
	});
}

// ---- asks kept: the node that is to make a value

// Asks kept (Switches::asks_kept): a value is asked of the node that is to make it before any node has it, and that
// node keeps the ask and gives the value the moment it has it. In a pipeline that flows the node that takes a value
// waits for the one that makes it, so most values are asked before they are: kept, an ask costs the value one trip from
// the moment it is made; not kept, the asker finds it at its next turn through the candidates.
//
// That a node will make a value is a forecast: its record says where it stands, not that what it waits for will come.
// So it decides nothing but where an ask waits. A node that holds the value is asked before any that is to make it
// (whom), and while an ask waits here the asker goes on looking for a holder, as fast as without asks kept if this node
// is behind others of its stage (Asker::ask_for). Without them every ask is of a node that may hold the value now, each
// candidate in its turn, and a request is as right and only slower.

// its counterpart while it is to make the value soon; else another that is to, the farthest first
Whom left_with(const Env &env, const Switches &switches, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now,
	       const std::vector<const Fetch *> &asks, const Want &w, const Asked &a, const RequestId *request, uint32_t turn, const Far *far)
{
	const Name &n = w.name;
	Whom best;
	const auto take = [&](int32_t x) {	// (of those alike the first)
		if (x >= 0 && candidate(env, ev, x) && !a.is_passed(x))
			if (const Maker m = to_make(env, switches, ev, now, x, n, a, request); m > best.maker)
				best = Whom{ x, false, m };
		return best.maker == Maker::soon;
	};
	if (take(a.to) || take(a.own))
		return best;
	if (far && (n.kind == Kind::handed || n.kind == Kind::sum) && !w.peer)
		far->nearest(env.graph.made_on(n).stage, n.step, [&](int32_t x) { return take(x) || best.maker == Maker::later; });
	else {
		Choice makers(a.to, a.own);
		for (int32_t x : near(env, ev, placement, shard, w, turn))
			if (!a.is_passed(x))
				makers.add(x, (int)to_make(env, switches, ev, now, x, n, a, request));
		if (const Classified c = least_asked(env, asks, w, makers, turn); c.node >= 0)
			best = Whom{ c.node, false, (Maker)c.kind };
	}
	return best;
}

// What candidate k is as the node an ask for a value no node is known to hold is left with: one that is to make it soon
// before one that is to later (Graph::makes_soon). The asker's counterpart by the layout (own) that answers and has
// said nothing of the lane is by the layout about to make it, until it says otherwise, so that a request's first value
// is asked of it and which other nodes the asker happens to have heard does not take it from the node the layout gives
// it.
//
// One that stands in for a node taken as gone and has not answered (Asked::stands_in) is by the roster alone, which is
// no evidence: of many nodes gone at once the roster says for long that they are where they were. So one that answers
// and is to make the value is asked before it, and it is asked whether it is there (Asker::ask_for), so that the next
// value goes to it once it is; with no other to ask it is asked for the value itself. The layout's own that has not
// answered is asked for the value all the same: at a request's start no node has heard another, and those that wait
// would all go to the few they happen to have heard. Either is taken to make it no more in this turn if it says nothing
// in an answer's time (Asked::own_silent), until it says it does.
//
// A node asked once (Settings::asked_once) is heard once a poll period, and the step wanted moves on meanwhile: what it
// said before the asker began to lack the value (Asked::lacked_since) says less than it has done, never more. So the
// asker's counterpart is taken as to make the value soon until what it said since says later: a record puts the
// layout's node behind another only if it is no older than the want
Maker to_make(const Env &env, const Switches &switches, const Evidence &ev, uint64_t now, int32_t x, const Name &n, const Asked &a, const RequestId *request)
{
	const Entry *e = ev.answering_entry(x, now);
	if (!e)
		return x != a.own || a.own_silent || ev.quiet(x, now) ? Maker::no : a.stands_in ? Maker::unheard : Maker::soon;
	const Maker m = maker(env, ev, now, x, *e, n, request);
	return m == Maker::later && x == a.own && request && switches.asked_once && e->echo < a.lacked_since ? Maker::soon : m;
}

// The asker's counterpart by the layout is there, in this turn, and is to make the value soon, by what it said
// (to_make). While it is, its forecast is gone by though another node holds the value: for a poll period from when one
// was first seen to (Asker::ask_for)
bool own_makes_soon(const Env &env, const Switches &switches, const Evidence &ev, uint64_t now, const Want &w, const Asked &a, const RequestId *request)
{
	if (!switches.asks_kept || a.own < 0 || !request || a.is_passed(a.own))
		return false;
	return ev.answering_entry(a.own, now) && to_make(env, switches, ev, now, a.own, w.name, a, request) == Maker::soon;
}

}	// namespace protocol
