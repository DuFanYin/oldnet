#include "protocol/optimize/kept_asks.h"

#include <algorithm>
#include <utility>

#include "protocol/evidence/choice.h"

namespace protocol {

// ---- the asking side: the node an ask is left with

const Asked *LeftAsks::kept_by(int32_t x, Holding h, const Name &n) const
{
	const auto &of = left_[(size_t)h];
	const auto l = of.find(n);
	const Asked *a = l != of.end() && l->second.kept.echo != 0 ? asker_.asks(h)->find(n) : nullptr;
	return a && kept_by(x, l->second, *a) ? a : nullptr;
}

LeftAsks::Maker LeftAsks::makes(int32_t x, const Name &n, uint64_t now) const
{
	const Entry *e = env_.layout.is_node(x) ? ev_.answering_entry(x, now) : nullptr;
	if (!e || asker_.holders().holds(x, n, now))
		return Maker::no;
	// (one that does not compute the request yet counts as at its start: the ask tells it of the request. Rows: by the
	// layout alone)
	const LaneRecord *r = n.request && n.kind != Kind::rows ? ev_.fresh_record(x, n.request, now) : &at_start;
	const Graph &g = env_.graph;
	return !r ? Maker::no : g.makes_soon(x, e->self, *r, n) ? Maker::soon : g.makes(x, e->self, *r, n) ? Maker::later : Maker::no;
}

// What candidate x is as the node an ask for a value no node is known to hold is left with: one that is to make it soon
// before one that is to later (Graph::makes_soon). The asker's counterpart by the layout (own) that answers and has
// said nothing of the lane is by the layout about to make it, until it says otherwise, so that a request's first value
// is asked of it and which other nodes the asker happens to have heard does not take it from the node the layout gives
// it.
//
// One that stands in for a node taken as gone and has not answered (Holders::stands_in) is by the roster alone, which is
// no evidence: of many nodes gone at once the roster says for long that they are where they were. So one that answers
// and is to make the value is asked before it, and it is asked whether it is there (Asker::ask_one), so that the next
// value goes to it once it is; with no other to ask it is asked for the value itself. The layout's own that has not
// answered is asked for the value all the same: at a request's start no node has heard another, and those that wait
// would all go to the few they happen to have heard. Either is taken to make it no more in this turn if it says nothing
// in an answer's time (Asked::own_silent), until it says it does.
//
// A node that keeps an ask is asked once (stay) and heard once a poll period, and the step wanted moves on meanwhile: what it
// said before the asker began to lack the value (Asked::lacked_since) says less than it has done, never more. So the
// asker's counterpart is taken as to make the value soon until what it said since says later: a record puts the
// layout's node behind another only if it is no older than the want
LeftAsks::Maker LeftAsks::to_make(int32_t x, const Want &w, const Asked &a, uint64_t now) const
{
	const Entry *e = ev_.answering_entry(x, now);
	if (!e)
		return x != a.own() || a.own_silent() || ev_.quiet(x, now) ? Maker::no : asker_.holders().stands_in(w, x) ? Maker::unheard : Maker::soon;
	// The head's part is made for the request its maker computes, for no other. By what it said since the value is
	// lacked: a word from before may be from before it took the request up, and says not that it makes it not.
	if (w.name.kind == Kind::part && env_.graph.made_when_asked(w.name) && e->said.request && e->said.request != w.name.request && e->echo >= a.lacked_since())
		return Maker::no;
	const Maker m = makes(x, w.name, now);
	return m == Maker::later && x == a.own() && w.name.request && e->echo < a.lacked_since() ? Maker::soon : m;
}

// its counterpart while it is to make the value soon; else another that is to, the farthest first
LeftAsks::Made LeftAsks::maker_of(const Want &w, const Asked &a, uint64_t now) const
{
	const Holders &holders = asker_.holders();
	Made best;
	const auto take = [&](int32_t x) {	// (of those alike the first)
		if (holders.can_ask(x) && !a.is_passed(x))
			if (const Maker m = to_make(x, w, a, now); m > best.maker)
				best = Made{ x, m };
		return best.maker == Maker::soon;
	};
	if (take(a.to()) || take(a.own()))
		return best;
	if (!w.peer && holders.behind(w.name, [&](int32_t x) { return take(x) || best.maker == Maker::later; }))
		return best;
	Choice makers(a.to(), a.own());
	for (int32_t x : holders.near(w))
		if (!a.is_passed(x))
			makers.add(x, (int)to_make(x, w, a, now));
	const Classified c = makers.take(holders.turn(w));
	return c.node >= 0 ? Made{ c.node, (Maker)c.kind } : best;
}

// The node keeps it by its word, and as long as the word may be so still: in the life it said it in, and for a poll period,
// after which it is said again, so that a node gone is found. A value that is late is asked for each time.
Waiting::Stay LeftAsks::stay(Holding h, const Want &w, const Asked &a, uint64_t now)
{
	Left &l = left_[(size_t)h][w.name];
	const Made of = maker_of(w, a, now);
	const bool kept = of.x >= 0 && of.x == a.to() && kept_by(of.x, l, a);
	// asked of another since, or to be asked by name now (but for a sum that waits for its parts: it is asked of no one)
	if (!kept_by(a.to(), l, a) || (of.x < 0 && !(w.lazy && asker_.asks(h)->parts_come(a))))
		l.kept = {};
	Stay s{ .at = of.x, .soon = of.maker == Maker::soon };
	const uint64_t again = l.kept.echo + env_.times.poll;
	if (!kept || l.kept.life != ev_.life_heard(of.x) || again <= now || (l.late_at != 0 && now >= l.late_at))
		return s;
	s.say = false;
	if (w.holds_up == HoldsUp::not_yet)	// (nothing waits for it: looked at again as it is to be said again)
		s.until = l.late_at != 0 ? std::min(again, l.late_at) : again;
	return s;
}

// ---- ... and looked for besides

void LeftAsks::says(int32_t shard, int32_t step)
{
	for (int g = shard < 0 ? -1 : env_.layout.stage(shard); g >= 0 && made_[(size_t)g] < step; g--)
		made_[(size_t)g] = step;
}

void LeftAsks::heard(const std::vector<int32_t> &of)
{
	says(lane_.res().shard(), lane_.run()->kv.cache);
	for (int32_t x : of)
		if (const Entry *e = asker_.holders().said(x))
			says(e->self.shard, e->said.rec.cache);
}

// The farthest step known to be made on a stage: as the nodes said, or that of the last token made, which every stage made
// (the prompt's tokens, had from the start, say nothing)
int32_t LeftAsks::made_to(int stage) const
{
	if (stage < 0)
		return EMPTY;
	const Headers::Held *h = lane_.head();
	const int32_t tokens = headers_.lacks_from(lane_.request());	// (the first it lacks)
	return std::max(made_[(size_t)stage], h && tokens >= h->steps.M() ? tokens - 1 : EMPTY);
}

// The node a is left with is behind the farthest known to have made a step, by more than the one its word may be old by, or
// nothing fresh is heard of it: others likely have the value, whose records do not say so
bool LeftAsks::behind(const Want &w, const Asked &a, uint64_t now) const
{
	const LaneRecord *maker = w.name.request ? ev_.fresh_record(a.to(), w.name.request, now) : &at_start;
	return a.left() && (!maker || works_from(*maker) + 1 < made_to(env_.graph.made_on(w.name).stage));
}

// Once the value holds this node up. If its node is behind, it is looked for at once (with no word of the node, once its
// answer would have come), and as fast as an ask goes from one node to the next. If its node is not behind, no one has the
// value yet, and each other that is to make it does so a moment before or after: asked just then it would give all of it
// besides.
Waiting::Besides LeftAsks::besides(Holding h, const Want &w, const Asked &a, uint64_t now)
{
	if (w.holds_up == HoldsUp::not_yet)
		return {};
	Left &l = left_[(size_t)h][w.name];
	const bool slow = behind(w, a, now), heard = !w.name.request || ev_.fresh_record(a.to(), w.name.request, now);
	const uint64_t poll = env_.times.poll, again = env_.again();
	const uint64_t since = w.holds_up == HoldsUp::stopped && lane_.run() ? std::max(a.lacked_since(), lane_.run()->kv.stopped_at) : a.lacked_since();
	if (now - since < (!slow ? poll : heard ? 0 : again))
		return {};
	const auto due = [&](uint64_t &looked_at, uint64_t each) {
		const bool is = looked_at < since || now - looked_at >= each;
		looked_at = is ? now : looked_at;
		return is;
	};
	return { .near = due(l.near_at, poll), .next = due(l.next_at, slow ? again : poll) };
}

// ---- ... said again

// The others kept at that node are said again with it once its poll period there is over, and begin their periods with its
// own, so that they go together from then on, and their answers. Not those with pieces arriving: they are asked for by their
// pieces
std::vector<Ask> LeftAsks::said(Holding h, const Want &w, const Asked &a, bool anew, uint64_t now)
{
	std::vector<Ask> out;
	auto &of = left_[(size_t)h];
	const int32_t x = a.to();
	const Left &own = of[w.name];
	if (!kept_by(x, own, a))
		return out;
	if (anew)
		anew_.insert(x);
	if (own.kept.echo + env_.times.poll > now)
		return out;
	again_.insert(x);
	for (auto &[n, l] : of)
		if (const Asked *o = kept_by(x, h, n); o && o != &a && !asker_.asks(h)->coming(n)) {
			out.push_back(Ask{ n, o->off(), o->len(), false, o->of() });
			l.kept.echo = now;
		}
	return out;
}

// Only if the node said of each of them in this life of its that it keeps it, and none says anything new of itself. And not
// if they were said so last and it has not answered since that it is the same: what it keeps may be other than is thought
// here, so they go one by one, and it says of each whether it keeps it.
std::map<int32_t, Waiting::Same> LeftAsks::together()
{
	std::map<int32_t, Same> out;
	for (int32_t x : std::exchange(again_, {})) {
		if (unconfirmed_.erase(x) > 0 || anew_.count(x) > 0)
			continue;
		Same all;
		bool each = true;
		for (Holding h : { Holding::weights, Holding::logs, Holding::run })
			for (const auto &[n, l] : left_[(size_t)h])
				if (kept_by(x, h, n)) {
					each = each && l.kept.life == ev_.life_heard(x) && !asker_.asks(h)->coming(n);
					all.names.insert(n);
				}
		if (!each)
			continue;
		all.word.count = (uint16_t)all.names.size();
		for (const Name &n : all.names)
			all.word.digest ^= name_digest(n);
		unconfirmed_[x] = all.word.digest;
		out[x] = std::move(all);
	}
	anew_.clear();
	return out;
}

// ---- ... and what comes

void LeftAsks::answered(Holding h, const Answer &s, const Word &by)
{
	if (const Asked *a = asker_.asks(h)->find(s.name); a && !s.held && a->to() == by.from && !a->taken())
		left_[(size_t)h][s.name].kept = s.kept ? by : Word{};
}

void LeftAsks::answered(const AsBefore::Answer &s, const Word &by)
{
	const auto said = unconfirmed_.find(by.from);
	if (said == unconfirmed_.end() || !s.same || s.digest != said->second)
		return;
	unconfirmed_.erase(said);
	for (Holding h : { Holding::weights, Holding::logs, Holding::run })
		for (auto &[n, l] : left_[(size_t)h])
			if (l.kept.life == by.life && kept_by(by.from, h, n))
				l.kept.echo = std::max(l.kept.echo, by.echo);
}

// A value that is there waits no more to be made. And as its first piece comes, whatever that node made before it
// (Graph::made_before), keeps the ask for, and was asked as the same class, it gave before this one: a datagram arrives at
// most a jitter span before one sent ahead of it, so what is still missing then was lost.
std::vector<Waiting::By> LeftAsks::came(Holding h, const Name &n, const Fetch::Took &took, int32_t from, uint64_t now)
{
	std::vector<By> out;
	auto &of = left_[(size_t)h];
	if (const auto l = of.find(n); took.placed && l != of.end())
		l->second.kept = {};
	if (took.began)
		for (const auto &[m, l] : of)
			if (const Asked *a = kept_by(from, h, m); a && a->of() == took.of && env_.graph.made_before(m, n))
				out.push_back({ m, now + ev_.link(from).jitter_ns });
	return out;
}

// Whatever was made together with n (Graph::made_together) and is still lacked is late an answer's time from now, because its
// maker had it when n was made
std::vector<Waiting::By> LeftAsks::made(const Name &n, uint64_t now)
{
	std::vector<By> out;
	const uint64_t late = now + env_.again();
	for (const auto &[m, a] : asker_.asks(Holding::run)->all())
		if (env_.graph.made_together(n, m))
			if (Left &l = left_[(size_t)Holding::run][m]; l.late_at == 0 || l.late_at > late) {
				l.late_at = late;
				out.push_back({ m, late });
			}
	return out;
}

void LeftAsks::gone(Holding h, const Name &n) { left_[(size_t)h].erase(n); }

void LeftAsks::run_changed()
{
	left_[(size_t)Holding::run].clear();
	made_.assign(made_.size(), EMPTY);
}

bool makes_token(const Graph &graph, int32_t x, const Entry &e, const Name &n) { return e.said.request == n.request && graph.makes(x, e.self, e.said.rec, n); }

// ---- the giving side

size_t KeptAsks::most(const Layout &layout, const Terms &t)
{
	size_t rounds = 1;	// the handoff's own, or the head's
	for (const ModelShape::Stage &s : t.model.stages)
		rounds = std::max(rounds, s.allreduces.size() + 1);
	const size_t P = (size_t)layout.P, k = std::max<size_t>(2, ((size_t)layout.N + (size_t)layout.S - 1) / (size_t)std::max(layout.S, 1));
	return k * ((P - 1) * 2 * rounds * 2 + P * 2 * (1 + (size_t)steps_asked_ahead));
}

bool KeptAsks::keep(const Ask &a, int32_t from, const Self &self, uint64_t now)
{
	if (!holdings_.will_have(Holding::run, self, a.name) || !left_.keep(a, from, now))
		return false;
	by_asker_[from].insert(a.name);
	return true;
}

void KeptAsks::goes(const Name &n, int32_t from)
{
	const auto of = by_asker_.find(from);
	if (of != by_asker_.end() && of->second.erase(n) > 0 && of->second.empty())
		by_asker_.erase(of);
}

void KeptAsks::forget(const Name &n, int32_t from)
{
	left_.forget(n, from);
	goes(n, from);
}

AsBefore KeptAsks::left_by(int32_t from) const
{
	AsBefore all;
	if (const auto of = by_asker_.find(from); of != by_asker_.end())
		for (const Name &n : of->second) {
			all.count++;
			all.digest ^= name_digest(n);
		}
	return all;
}

Keeping::Again KeptAsks::as_before(const AsBefore &said, int32_t from) const
{
	Again again{ { left_by(from) == said, said.digest }, {} };
	if (const auto of = by_asker_.find(from); again.answer.same && of != by_asker_.end())
		for (const Name &n : of->second) {
			const Awaited &a = *left_.find(n, from);
			for (const Awaited::Run &r : a.runs)
				again.asks.push_back(Ask{ n, r.off, r.len, false, a.of });
		}
	return again;
}

std::vector<Give::Gone> KeptAsks::due(const std::vector<Name> &held_changed, const Self &self, uint64_t now)
{
	std::vector<Give::Gone> gone = left_.look(held_changed, self, now);
	for (const Give::Gone &g : gone)
		goes(g.name, g.from);
	return gone;
}

void KeptAsks::let_go(int32_t from, const RequestId &r)
{
	for (const Name &n : left_.let_go(from, r))
		goes(n, from);
}

void KeptAsks::run_changed()
{
	left_.clear();
	by_asker_.clear();
}

}	// namespace protocol
