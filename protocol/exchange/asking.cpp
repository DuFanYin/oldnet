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
		run_.emplace(&slots_, &changes_.coming);
	holders_.of(jobs ? &lane_.request() : nullptr);
	if (waiting_)
		waiting_->run_changed();
}

std::string Asker::waits(Holding h, uint64_t now) const
{
	const Fetch *f = asks(h);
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
	Asks out;
	const bool pressed = one_more_copy(res, first_copy) && run_ && run_->in.asks_as(Class::bulk);
	const int givers = pulls_of(env_, res.pulled() ? holders_.storing(res.pulled()->unit, now) : 0);
	const Ranges ranges = weights_wants(res, weights_in_, givers, first_copy, pressed);
	weights_in_.say(ranges.wants);
	ask_for(out, Holding::weights, since.peers, now);
	if (run_) {
		run_wants(since, ranges.places, now);
		ask_for(out, Holding::run, since.peers, now);
	}
	headers_wanted_.kept_up(headers_);
	headers_in_.say(headers_wants(ev_, headers_, headers_wanted_.more(), run_ ? &run_->in : nullptr, now));
	ask_for(out, Holding::logs, since.peers, now);
	if (waiting_)
		out.as_before = waiting_->together();
	return out;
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
	if (waiting_)
		for (const Name &n : since.put)
			for (const Waiting::By &m : waiting_->made(n, now))
				if (Asked *a = r.in.find(m.name))
					r.in.looked_by(*a, m.by);
	const std::vector<int32_t> heard = holders_.hear(since.peers, now);
	if (waiting_)
		waiting_->heard(heard);
	const std::vector<Name> fill = log_fill(env_, lane, holders_.log_heard(), weights_places);
	const RunNow run{ lane, *jobs_, holders_.request_said() };
	std::optional<std::vector<Need>> anew;
	if (r.by.changed(wants_by(run, placement_, res, fill)))
		anew = needs_of(lane, fill);
	r.wanted.kept_up(run, anew ? &*anew : nullptr, since, r.in);
	verify_.check([&] { return r.in.wants() == wants(run, needs_of(lane, fill)); }, "what it kept of what it wants is other than what it wants");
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

bool Asker::asked_takes_slot(const Name &n) const
{
	for (const Fetch *f : { &weights_in_, &headers_in_, run_ ? &run_->in : nullptr })
		if (const Asked *a = f ? f->find(n) : nullptr)
			return protocol::takes_slot(f->want(*a));
	return false;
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
	const Waiting::Word by{ d.from, d.stamp.life, d.echo.t };
	if (!d.answers.empty()) {
		const Link &l = ev_.link(d.from);
		const Timing &times = env_.times;
		const std::array<uint64_t, classes> apart{ times.sends_one(l, Class::step), times.sends_one(l, Class::bulk), times.sends_one(l, Class::spare) };
		for (const Answer &said : d.answers)
			for (Holding h : { Holding::weights, Holding::logs, Holding::run })
				if (Fetch *f = in(h); f && takes(h, said.name, lane_, headers_)) {
					if (waiting_)
						waiting_->answered(h, said, by);
					f->answered(said, d.from, d.stamp, apart);
				}
	}
	if (d.as_before_answer && waiting_)
		waiting_->answered(*d.as_before_answer, by);
}

Asker::Took Asker::take_piece(Holding h, const Piece &p, int32_t from, const Life &life, uint64_t now)
{
	Fetch &f = *in(h);
	const uint64_t span = ev_.link(from).jitter_ns;
	Fetch::Took took = f.take(p, from, life, now, span);
	if (!took.taken)
		return {};
	if (waiting_)
		for (const Waiting::By &m : waiting_->came(h, p.name, took, from, now))
			f.lost_by(m.name, m.by, from);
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

Whom Asker::whom(Holding h, const Asked &a, uint64_t now) const
{
	const Want &w = asks(h)->want(a);
	if (const Whom gives = who_gives(holders_, w, a, slots_, now); gives.x >= 0 || w.said)
		return gives;
	if (waiting_ && !takes_slot(w))
		if (const Waiting::Stay s = waiting_->stay(h, w, a, now); s.at >= 0)
			return Whom(s);
	// What the head's part is made of, for the node that asked this one to make it: that one makes it, a moment later
	// if not yet. It is asked while it answers, and not looked for by name among all that could have it.
	if (w.hint >= 0 && env_.graph.head_input(w.name) && holders_.there(w.hint, now))
		return Whom(w.hint);
	return holders_.next(w, a, slots_, now);
}

Whom Asker::in_turn(Holding h, Asked &a, uint64_t now)
{
	Whom d = whom(h, a, now);
	if (d.over) {
		a.turn_over();
		d = now - a.last() >= env_.again() ? whom(h, a, now) : Whom{};
	}
	if (d.over)
		a.turn_came({});
	else if (d.named)
		a.turn_came(*d.named);
	a.waits_for_slot(d.waits);
	return d;
}

void Asker::ask_for(Asks &out, Holding h, const std::vector<int32_t> &heard, uint64_t now)
{
	Fetch &f = *in(h);
	for (const Name &n : f.gone())
		if (waiting_)
			waiting_->gone(h, n);
	const std::vector<Asked *> due = f.due(heard, now, env_.again());
	verify_.check([&] { return f.is_due(due, now, env_.again()); }, "what it kept of what it asks for is other than what it wants");
	for (Asked *a : due)
		ask_one(out, h, *a, now);
}

void Asker::ask_one(Asks &out, Holding h, Asked &a, uint64_t now)
{
	Fetch &f = *in(h);
	const Want &w = f.want(a);
	const bool unanswered = a.left() && a.to() == a.own() && !ev_.answering_entry(a.to(), now) && !ev_.quiet(a.to(), now);
	const Asked::Lost lost = a.looked_at(holders_.counterpart(w), unanswered, now);
	const Whom d = in_turn(h, a, now);
	// A sum this node makes of parts that are on their way (Want::lazy) waits here, asked of no one, while no node is
	// seen to hold it
	if (w.lazy && !d.taken && f.parts_come(a)) {
		f.asked_at(a, now);
		return;
	}
	// what would tell a node its ask is left with something new is said to it at once
	const bool anew = a.of() != w.of || f.coming(w.name) || (lost.all && lost.of == d.x);
	f.goes_to(a, d.x, d.as(), now);
	// A range comes of as many nodes at once as answer and hold it (weights_wants): each that may is asked about itself
	// when it is time, and does not wait until it happens to speak to this one
	if (in_storage(w.name))
		for (int32_t x : holders_.near(w))
			if (x != d.x && to_ask_after(ev_, x, now))
				out.touch(x);
	if (d.x < 0)
		return;
	// so is its counterpart while another is asked: once it is heard again the next value is asked of it
	if (a.own() >= 0 && a.own() != d.x && to_ask_after(ev_, a.own(), now))
		out.touch(a.own());

	const uint32_t window = env_.times.window(ev_.link(d.x));
	if (!d.stay.say && !anew) {
		ask_besides(out, h, a, Ask{ w.name, 0, window, true, w.of }, now);
		if (d.stay.until != 0)
			f.stands(a, std::min(d.stay.until, now + env_.times.poll));
		return;
	}
	for (const Ask &ask : f.asks(a, window, lost))
		out.say(d.x, ask);
	if (takes_slot(w))
		slots_.asked(d.x, now, now + env_.times.slot_void(ev_.link(d.x)));
	if (d.stay.at >= 0)
		for (const Ask &ask : waiting_->said(h, w, a, anew, now))
			out.say(d.x, ask);
	ask_besides(out, h, a, Ask{ w.name, a.off(), a.len(), true, w.of }, now);
}

void Asker::ask_besides(Asks &out, Holding h, Asked &a, const Ask &ready, uint64_t now)
{
	const Want &w = in(h)->want(a);
	if (!waiting_ || a.taken() || takes_slot(w))	// (what takes a slot is asked of one node at a time)
		return;
	const Waiting::Besides also = waiting_->besides(h, w, a, now);
	if (also.near)
		for (int32_t x : holders_.beside(w, a, now))
			out.say(x, ready);
	for (int k = 0; also.next && k < 3; k++) {	// (past its counterpart, looked at above, and round by the first)
		const Holders::Next next = holders_.next(w, a, slots_, now, true);
		a.turn_came(next.over ? Placement::Turn{} : next.named);
		if (next.x >= 0 && next.x != a.own()) {
			out.say(next.x, ready);
			break;
		}
	}
}

}	// namespace protocol
