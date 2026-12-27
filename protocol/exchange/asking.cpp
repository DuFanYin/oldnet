// The asking side of a node: what each holding wants is set and asked for, and the pieces that arrive are taken.
#include "protocol/exchange/asking.h"

#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <set>
#include <utility>

namespace protocol {

void Asker::run_changed(const Jobs *jobs)
{
	if (run_)
		copies_before_ += run_->in.copies();
	run_.reset();
	jobs_ = jobs;
	if (jobs)
		run_.emplace(env_.layout, &slots_, &changes_.coming);
	holders_.of(jobs ? &lane_.request() : nullptr);
}

std::string Asker::waits(Holding h, uint64_t now) const
{
	const Fetch *f = in(h);
	return f ? f->waits(now) : std::string();
}

void Asker::check_there(uint64_t now) const
{
	int32_t other = -1;
	verify_.check(
		[&] {
			if (!hearsay_.hears(now))
				return true;
			for (int32_t x = 0; x < env_.layout.N; x++)
				if (x != env_.id && placement_.is_gone(x) != hearsay_.gone(x, now)) {
					other = x;
					return false;
				}
			return true;
		},
		[&] { return std::format("whether node {} is there is other in its placement than as it is heard", other); });
}

// Asks for what it lacks, holding by holding, in this order: the weights, the lane's run, the headers. The order
// matters: the headers' wants leave out what the run asks for, and whether the weights are pressed goes by what the run
// asked for at the settle before.
Asks Asker::ask(const Changes &since, bool first_copy, uint64_t now)
{
	check_there(now);
	const Residence &res = res_;
	Settling s;
	const bool pressed = one_more_copy(res, first_copy) && run_ && run_->in.asks_as(Class::bulk);
	const int givers = pulls_of(env_, res.pulled() ? holders_.storing(res.pulled()->unit, now) : 0);
	const Ranges ranges = weights_wants(res, weights_in_, givers, first_copy, pressed);
	weights_in_.say(ranges.wants);
	ask_for(s, weights_in_, since.peers, now);
	if (run_) {
		run_wants(since, ranges.places, now);
		ask_for(s, run_->in, since.peers, now);
	}
	headers_wanted_.kept_up(headers_);
	headers_in_.say(headers_wants(ev_, headers_, headers_wanted_.more(), run_ ? &run_->in : nullptr, now));
	ask_for(s, headers_in_, since.peers, now);
	for (int32_t x : s.said_again)
		as_before(s, x);
	return std::move(s.out);
}

// What the run wants: its needs are laid out again when the lane's own state or the node's differs from the key they
// were laid out under (WantsBy). This runs at every settle while there is a run, whatever else the node does: what
// changed is taken from the change list at each settle, and is applied here or nowhere.
void Asker::run_wants(const Changes &since, int weights_places, uint64_t now)
{
	OfLane &r = *run_;
	const Residence &res = res_;
	const Lane &lane = lane_;
	// of each of a step's values the run put since the node last asked, before it asks
	if (switches_.asks_kept)
		for (const Name &n : since.put)
			r.in.made_with(env_.graph, n, now + again());
	r.made.says(env_.layout, res.shard(), lane.run()->kv.cache);
	r.made.hear(env_.layout, holders_, holders_.hear(since.peers, now));
	const std::vector<Name> fill = log_fill(env_, lane, holders_.log_heard(), weights_places);
	const RunNow run{ lane, *jobs_, holders_.request_said() };
	std::optional<std::vector<Need>> anew;
	if (r.by.changed(wants_by(run, placement_, res, fill)))
		anew = needs_of(lane, fill);
	r.wanted.kept_up(run, anew ? &*anew : nullptr, since, r.in);
	verify_.check([&] { return r.in.wants() == wants(run, needs_of(lane, fill)); }, "what it kept of what it wants is other than what it wants");
}

int32_t Asker::made_to(int stage) const
{
	const Lane &lane = lane_;
	const Headers &headers = headers_;
	const Headers::Held *h = lane.head();
	const int32_t tokens = headers.lacks_from(lane.request());	// (the first it lacks)
	// (the prompt's tokens say nothing)
	return run_->made.to(stage, h && tokens >= h->steps.M() ? tokens - 1 : EMPTY);
}

bool takes(Holding h, const Name &n, const Lane &lane, const Headers &headers)
{
	switch (h) {
	case Holding::weights: return !n.request;
	case Holding::logs: return in_header(n) && !headers.holds(n);
	case Holding::run: return n.request && lane.run() && lane.request() == n.request && !lane.held(n) && !headers.holds(n);
	}
	return false;
}

Asker::Took Asker::take(const Piece &p, int32_t from, const Life &life, uint64_t now)
{
	Took t;
	for (Holding h : { Holding::weights, Holding::logs, Holding::run })
		if (in(h) && takes(h, p.name, lane_, headers_)) {
			const Took one = take_piece(h, p, from, life, now);
			t.taken |= one.taken, t.settles |= one.settles;
		}
	return t;
}

void Asker::put(Holding h, const Name &n, std::vector<char> &&bytes)
{
	switch (h) {
	case Holding::weights: res_.put(n, std::move(bytes), store_); break;
	case Holding::logs: headers_.put(n, std::move(bytes)); break;
	case Holding::run: lane_.put(n, std::move(bytes)); break;
	}
}

void Asker::answered(const Datagram &d)
{
	if (!d.answers.empty()) {
		const Link &l = ev_.link(d.from);
		const Timing &times = env_.times;
		const std::array<uint64_t, classes> apart{ times.sends_one(l, Class::step), times.sends_one(l, Class::bulk), times.sends_one(l, Class::spare) };
		for (const Answer &said : d.answers)
			for (Holding h : { Holding::weights, Holding::logs, Holding::run })
				if (Fetch *f = in(h); f && takes(h, said.name, lane_, headers_))
					f->answered(said, d.from, d.stamp, d.echo.t, apart);
	}
	if (d.as_before_answer)
		if (const auto said = as_before_waits_.find(d.from);
		    said != as_before_waits_.end() && d.as_before_answer->same && d.as_before_answer->digest == said->second) {
			as_before_waits_.erase(said);
			for (Holding h : { Holding::weights, Holding::logs, Holding::run })
				if (Fetch *f = in(h))
					f->kept_still(d.from, d.stamp.life, d.echo.t);
		}
}

// On the first piece of a value from `from`: whatever that node made before it (Graph::made_before), keeps the ask for by its
// word (Asked::kept), and was asked as the same class, it gave before this one; still missing a jitter span later (of the
// link to `from`), it was lost (Fetch::lost_by).
Asker::Took Asker::take_piece(Holding h, const Piece &p, int32_t from, const Life &life, uint64_t now)
{
	Fetch &f = *in(h);
	const uint64_t span = ev_.link(from).jitter_ns;
	Fetch::Took took = f.take(p, from, life, now, span);
	if (!took.taken)
		return {};
	if (took.began)
		f.lost_behind(from, took.of, now + span, [&](const Name &n) { return env_.graph.made_before(n, p.name); });
	const Asked *a = f.find(p.name);
	// (... or what is missing of one is lost by now, by what came after it: Fetch::lost_by)
	const bool settles = took.whole || (a && a->at() == 0) || f.lost_due(now);
	if (took.whole)
		put(h, p.name, std::move(*took.whole));
	return Took{ true, settles };
}

namespace {

// x says nothing, and it is time to ask of it: whether it is there is asked, and is known an answer's time after
bool to_ask_after(const Evidence &ev, int32_t x, uint64_t now) { return !ev.answering_entry(x, now) && ev.ask_due(x, now); }

}	// namespace

Whom Asker::whom(const Want &w, const Asked &a, uint64_t now) const
{
	if (const Whom gives = who_gives(holders_, w, a, slots_, now); gives.x >= 0 || w.said)
		return gives;
	if (switches_.asks_kept && !takes_slot(w))
		if (const Whom makes = left_with(holders_, w, a, now); makes.x >= 0)
			return makes;
	return holders_.next(w, a, slots_, now);
}

Whom Asker::in_turn(const Want &w, Asked &a, uint64_t now) const
{
	Whom d = whom(w, a, now);
	if (d.over) {
		a.turn_over();
		d = now - a.last() >= again() ? whom(w, a, now) : Whom{};
	}
	if (d.over)
		a.turn_came({});
	else if (d.named)
		a.turn_came(*d.named);
	a.waits_for_slot(d.waits);
	return d;
}

void Asker::ask_for(Settling &s, Fetch &f, const std::vector<int32_t> &heard, uint64_t now)
{
	const std::vector<Asked *> due = f.due(heard, now, again());
	verify_.check([&] { return f.is_due(due, now, again()); }, "what it kept of what it asks for is other than what it wants");
	for (Asked *a : due)
		ask_one(s, f, *a, now);
}

void Asker::ask_one(Settling &s, Fetch &f, Asked &a, uint64_t now)
{
	const Want &w = f.want(a);
	const bool unanswered = a.left() && a.to() == a.own() && !ev_.answering_entry(a.to(), now) && !ev_.quiet(a.to(), now);
	const Asked::Lost lost = a.looked_at(holders_.counterpart(w, now), unanswered, now);
	const Whom d = in_turn(w, a, now);
	// A sum this node makes of parts that are on their way (Want::lazy) waits here, asked of no one, while no node is
	// seen to hold it
	if (w.lazy && !d.taken && f.parts_come(a)) {
		f.asked_at(a, now);
		return;
	}
	f.goes_to(a, d.x, d.taken, d.maker, now);
	// A range comes of as many nodes at once as answer and hold it (weights_wants): each that may is asked about itself
	// when it is time, and does not wait until it happens to speak to this one
	if (in_storage(w.name))
		for (int32_t x : holders_.near(w))
			if (x != d.x && to_ask_after(ev_, x, now))
				s.out.touch(x);
	if (d.x < 0)
		return;
	// so is its counterpart while another is asked: once it is heard again the next value is asked of it
	if (a.own() >= 0 && a.own() != d.x && to_ask_after(ev_, a.own(), now))
		s.out.touch(a.own());

	const uint32_t window = env_.times.window(ev_.link(d.x));
	const bool kept = a.kept().at != 0;	// the node keeps the ask
	const bool anew = a.of() != w.of || f.coming(w.name) || (lost.all && lost.of == d.x);	// ... which would tell it something new
	if (!anew && waits_there(a, now)) {
		look_on(s, w, a, Ask{ w.name, 0, window, true, w.of }, now);
		if (w.holds_up == HoldsUp::not_yet) {	// (nothing waits for it: looked at again as it is to be said again)
			const uint64_t until = a.kept().at + env_.times.poll;
			f.stands(a, a.late_at() != 0 ? std::min(until, a.late_at()) : until);
		}
		return;
	}
	if (kept && anew)
		s.said_anew.insert(d.x);
	for (const Ask &ask : f.asks(a, d.x, window, lost))
		s.out.say(d.x, ask);
	if (takes_slot(w))
		slots_.asked(d.x, now, now + env_.times.slot_void(ev_.link(d.x)));
	// Its poll period there is over: the others kept there are said again with it, and begin their periods with its own,
	// so that they go together from then on, and their answers. One word may go in place of them all (as_before)
	if (kept && a.kept().at + env_.times.poll <= now) {
		for (const Ask &ask : f.said_again(a, now))
			s.out.say(d.x, ask);
		s.said_again.insert(d.x);
	}
	look_on(s, w, a, Ask{ w.name, a.off(), a.len(), true, w.of }, now);
}

// By its word, and as long as the word may be so still: in the life it said it in, and for a poll period, after which it is
// said again, so that a node gone is found. A value that is late is asked for each time (Fetch::made_with).
bool Asker::waits_there(const Asked &a, uint64_t now) const
{
	return switches_.asks_kept && a.kept().at != 0 && a.kept().life == ev_.life_heard(a.to()) && a.kept().at + env_.times.poll > now &&
	       !(a.late_at() != 0 && now >= a.late_at());
}

void Asker::look_on(Settling &s, const Want &w, Asked &a, const Ask &ready, uint64_t now)
{
	if (!switches_.asks_kept || a.taken() || w.holds_up == HoldsUp::not_yet || takes_slot(w))	// (what takes a slot is asked of one node at a time)
		return;
	// Its node is behind the farthest known to have made a step, by more than the one its word may be old by, or nothing
	// fresh is heard of it: others likely have the value, whose records do not say so. It is looked for at once then (with
	// no word of the node, once its answer would have come), and as fast as an ask goes from one node to the next. If its
	// node is not behind, no one has the value yet, and each other that is to make it does so a moment before or after:
	// asked just then it would give all of it besides.
	const LaneRecord *maker = a.left() ? holders_.made_by(a.to(), w.name, now) : nullptr;
	const bool behind = a.left() && (!maker || works_from(*maker) + 1 < made_to(env_.graph.made_on(w.name).stage));
	const uint64_t poll = env_.times.poll;
	const uint64_t since = w.holds_up == HoldsUp::stopped && run_ ? std::max(a.lacked_since(), std::as_const(lane_).run()->kv.stopped_at) : a.lacked_since();
	if (now - since < (!behind ? poll : maker ? 0 : again()))
		return;
	const auto due = [&](uint64_t looked_at, uint64_t each) { return looked_at < since || now - looked_at >= each; };
	if (due(a.shard_looked_at(), poll)) {
		a.looked_on_shard(now);
		for (int32_t x : holders_.beside(w, a, now))
			s.out.say(x, ready);
	}
	if (!due(a.next_looked_at(), behind ? again() : poll))
		return;
	a.looked_next(now);
	for (int k = 0; k < 3; k++) {	// (past its counterpart, looked at above, and round by the first)
		const Holders::Next next = holders_.next(w, a, slots_, now, true);
		a.turn_came(next.over ? Placement::Turn{} : next.named);
		if (next.x >= 0 && next.x != a.own()) {
			s.out.say(next.x, ready);
			break;
		}
	}
}

// Only if x said of each of them in this life of its that it keeps it, and none says anything new of itself. And not if
// they were said so last and x has not answered since that it is the same (as_before_waits_): what x keeps may be other than
// is thought here, so they go one by one, and x says of each whether it keeps it.
void Asker::as_before(Settling &s, int32_t x)
{
	if (as_before_waits_.erase(x) > 0 || s.said_anew.count(x) > 0 || !switches_.asks_kept)
		return;
	const Life life = ev_.life_heard(x);
	std::set<Name> names;
	for (Holding h : { Holding::weights, Holding::logs, Holding::run })
		if (const Fetch *f = in(h)) {
			const std::optional<std::vector<Name>> kept = f->kept_at(x, life);
			if (!kept)
				return;
			names.insert(kept->begin(), kept->end());
		}
	AsBefore all{ (uint16_t)names.size(), 0 };
	for (const Name &n : names)
		all.digest ^= name_digest(n);
	as_before_waits_[x] = all.digest;
	s.out.as_before[x] = Asks::Same{ all, std::move(names) };
}

}	// namespace protocol
