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
	run_.reset();
	jobs_ = jobs;
	if (jobs)
		run_.emplace(env_.layout, &changes_.coming);
}

std::string Asker::waits(Holding h, uint64_t now) const
{
	const Fetch *f = h == Holding::weights ? &weights_in_ : h == Holding::logs ? &headers_in_ : run_ ? &run_->in : nullptr;
	return f ? f->waits(now) : std::string();
}

// Asks for what it lacks, holding by holding, in this order: the weights, the lane's run, the headers. The order
// matters: the headers' wants leave out what the run asks for, and whether the weights are pressed goes by what the run
// asked for at the settle before. The asks to one node go together (Settling).
void Asker::ask(const Changes &since, bool first_copy, uint64_t now)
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
	const Residence &res = res_;
	const Lane &lane = lane_;
	Settling s;
	s.asks = { &weights_in_, &headers_in_ };
	if (run_)
		s.asks.push_back(&run_->in);
	const bool pressed = one_more_copy(res, first_copy) && run_ && run_->in.asks_as(Class::bulk);
	const Ranges ranges = weights_wants(env_, res, weights_in_.asked, first_copy, pressed, res.pulled ? storing(env_, ev_, placement_, res.shard, now, res.pulled->unit) : 0);
	weights_wanted_.are(first_copy, pressed, ranges.places);
	weights_in_.say(ranges.wants);
	ask_for(s, weights_in_, nullptr, nullptr, 0, since.peers, now);
	if (run_) {
		run_wants(since, now);
		ask_for(s, run_->in, &lane.request, &run_->of, lane.run->kv.stopped_at, since.peers, now);
	}
	headers_wanted_.kept_up(headers_);
	headers_in_.say(headers_wants(ev_, headers_, headers_wanted_, run_ ? &run_->in.asked : nullptr, now));
	ask_for(s, headers_in_, nullptr, nullptr, 0, since.peers, now);
	send(s);
}

// What the run wants: its needs are laid out again when the lane's own state or the node's differs from the key they
// were laid out under (WantsBy). This runs at every settle while there is a run, whatever else the node does: what
// changed is taken from the change list at each settle, and is applied here or nowhere.
void Asker::run_wants(const Changes &since, uint64_t now)
{
	OfLane &r = *run_;
	const Residence &res = res_;
	const Lane &lane = lane_;
	// of each of a step's values the run put since the node last asked, before it asks
	if (switches_.asked_once)
		for (const Name &n : since.put)
			r.in.made_with(env_.graph, n, now + env_.times.ask_again(env_.terms.link));
	r.of.hear(env_, verify_, ev_, lane.request, res.shard, lane.run->kv.cache, now, since.peers);
	lane_.fill_on(r.of.log_heard);
	const std::vector<Name> fill = log_fill(env_, lane, r.of.log_heard, weights_wanted_.its_shards_places(res));
	const int32_t said = r.of.request_said;
	std::optional<std::vector<Need>> anew;
	if (r.by.changed(wants_by(lane, *jobs_, placement_, res, said, fill)))
		anew = needs_of(lane, fill);
	say_wants(lane, *jobs_, said, anew ? &*anew : nullptr, r.in, r.wanted, since.held, since.coming);
	verify_.check([&] { return r.in.wants() == wants(lane, *jobs_, said, needs_of(lane, fill)); }, "what it kept of what it wants is other than what it wants");
}

// Laid out again if the key changed, except that an all-reduce already asked for stays as it is cached. Then each need
// is repaired for what changed: an all-reduce through its values whose being held changed (Reduce); any other need is
// recomputed if a value it reads came to be held or was dropped, or its pieces started or stopped arriving. The result
// is always what wants() gives: the caller compares the two when verifying.
void Asker::say_wants(const Lane &lane, const Jobs &jobs, int32_t request_said, std::vector<Need> *anew, Fetch &f, Wanted &w, const std::vector<Name> &held,
		      const std::vector<Name> &coming)
{
	std::vector<char> fresh;	// by need: its all-reduce is as things are now
	if (anew) {
		std::vector<Wanted::Routed> was = std::exchange(w.needs, {});
		size_t k = 0;	// (they keep their order: each looked for past the last found)
		for (Need &n : *anew) {
			Wanted::Routed &g = w.needs.emplace_back();
			g.need = std::move(n);
			if (g.need.of != Need::Of::round)
				continue;
			const auto one = std::find_if(was.begin() + (ptrdiff_t)k, was.end(), [&](const Wanted::Routed &x) { return x.reduce && x.need.round.sum == g.need.round.sum; });
			fresh.resize(w.needs.size());
			if (one == was.end()) {
				g.reduce = reduce(lane, g.need.round);
				fresh.back() = true;
			} else {
				g.reduce = std::move(one->reduce);
				k = (size_t)(one - was.begin()) + 1;
			}
		}
	}
	fresh.resize(w.needs.size());
	f.groups_are(w.needs.size());
	std::vector<size_t> places;
	for (size_t i = 0; i < w.needs.size(); i++) {
		Wanted::Routed &g = w.needs[i];
		const auto reads = [&](const Name &n) { return reads_value(lane.env, g.need, n); };
		if (!g.reduce) {
			if (anew || std::any_of(held.begin(), held.end(), reads) || std::any_of(coming.begin(), coming.end(), reads))
				f.want(i, routes(lane, jobs, request_said, g.need));
			continue;
		}
		Reduce &r = *g.reduce;
		places.clear();
		bool all = anew != nullptr;
		if (!fresh[i])
			for (const Name &n : held)
				all |= reads(n) && held_other(lane, g.need.round, r, n, places);
		const auto at = [&](size_t p) { f.want(i, p, want_at(r, p, g.need.holds_up)); };
		if (all) {
			f.places_are(i, r.size());
			for (size_t p = 0; p < r.size(); p++)
				at(p);
		} else
			for (size_t p : places)
				at(p);
	}
	f.said();
}

int32_t Asker::made_to(int stage) const
{
	const Lane &lane = lane_;
	const Headers &headers = headers_;
	const Headers::Held *h = lane.head();
	const int32_t tokens = headers.lacks_from(lane.request);	// (the first it lacks)
	// (the prompt's tokens say nothing)
	return run_->of.made.to(stage, h && tokens >= h->steps.M() ? tokens - 1 : EMPTY);
}

Asker::Took Asker::take(const Piece &p, int32_t from, const Life &life, uint64_t now)
{
	Took t;
	for (Holding h : { Holding::weights, Holding::logs, Holding::run })
		if (Fetch *f = in(h); f && takes(h, p.name, lane_, headers_) && take_piece(h, *f, p, from, life, now, t.settles))
			t.taken = true;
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

// A piece of a value holding h asked for (f: its fetch) arrived from node `from`, in that life of its. false: not such
// a piece, or a duplicate. A value that is whole is put. On the first piece of a value from `from`: whatever that node
// made before it (Graph::made_before), keeps the ask for by its word (Asked::kept), and was asked as the same class, it
// gave before this one; still missing a jitter span later (of the link to `from`), it was lost (Fetch::lost_by).
bool Asker::take_piece(Holding h, Fetch &f, const Piece &p, int32_t from, const Life &life, uint64_t now, bool &settles)
{
	const Link &link = ev_.link(from);
	std::optional<std::vector<char>> whole;
	bool began = false;
	const std::map<Name, Asked> &asked = std::as_const(f).asked;
	const auto was = asked.find(p.name);
	const Class of = was != asked.end() ? was->second.of : Class::step;
	if (!f.take(p, from, life, now, whole, switches_.last_window_once, link.jitter_ns, began))
		return false;
	if (began)
		f.lost_behind(from, of, now + link.jitter_ns, [&](const Name &n) { return env_.graph.made_before(n, p.name); });
	const auto a = asked.find(p.name);
	// (... or what is missing of one is lost by now, by what came after it: Fetch::lost_by)
	settles = settles || whole || (a != asked.end() && a->second.at() == 0) || f.lost_due(now);
	if (whole)
		put(h, p.name, std::move(*whole));
	return true;
}

// Each value it lacks and has not asked for lately, of one node (whom). Taken: of a node that holds it, each time, as
// long as that one goes on giving it: what it gives lost is given again. With none known it is looked for: each time
// the candidate after the one it was asked of by name last (the turn is the value's, whatever else its candidates are
// asked meanwhile: by_name), which gives it if it holds it. Where asks are kept (Giver::kept) the ask goes first to a
// node that is to make the value and answers once it has it; the looking goes on all the same, for the value holding
// the node up: by name, on in the same turn, of nodes that may hold it by now, which give it if they do and keep
// nothing of the ask if they do not (look_on); as fast if the node the ask is left with is behind others of its stage,
// a candidate a poll period if it is not. So a node that holds the value is asked within a bound whatever is expected
// of the others, and one found is asked from then on. What comes in pieces is kept only of a value still asked.
//
// The candidates are asked in a turn. One asked by name is asked so no more in it, and that is all: it said of the
// value what was so then, and once it says that it holds it, or is to make it, it is asked as any that does, wherever
// the turn is. A node the turn is through with is asked no more in it whatever its record says (Asked::passed): one
// that said it holds the value not though it was taken to; one that holds it and gave nothing from one answer to the
// next, nor came nearer to it (Fetch::answered). So none is settled on whatever it says, and none is judged: it is
// asked in the next turn as any other. Once none is left by name the turn is over, and the next begins once an ask's
// time has gone by since a node was last asked. That a turn went by with the value given by none says nothing, and
// nothing goes by it: the value is asked for as long as it is lacked.
//
// Asked once (Settings::asked_once): an ask that waits at a node that is to make the value is state that node keeps,
// and said again it tells the node what it was told: who wants what follows from the asker's step, which moves once a
// step, not each time an answer takes. So the asker speaks while it does not know the node keeps the ask, and when the
// ask says something new. It knows by that node's word (Answer::kept): that it heard the ask says nothing of whether it
// had room for it. And it goes by that word as long as the word can be so still: while the node is in the life it said
// it in and, by its record, is to make the value (one that made it gave it, and keeps the ask no more: what was lost of
// it is asked for as of any that holds it); and for a poll period, after which it is said again (an ask is kept a few
// of them, and a node gone is found); each time once the value is late (Fetch::made_with), or is wanted for more than
// it was asked for as. Another node chosen, or the same in another life, it is said to that one. An ask of a node that
// holds the value, a fact, is said each time; so is one for a value of which a piece came. What a node makes when
// asked, and what is wanted to make that, wait so too: the node keeps the ask as it keeps any, and gives what it made.
//
// A name is looked at when it is to be asked (Fetch::due), not each time: between, its ask stands as it was left. And
// an ask that waits so for a value that holds nothing up yet is not looked at until it is to be said again: of whom it
// is asked is found once for each time it is said, not once an answer's time (Fetch::stands). That a node keeps an ask
// is so as it last said: what is heard of it other than it was, the asks that stand at it are looked at now
void Asker::ask_for(Settling &s, Fetch &f, const RequestId *request, const OfRun *of_run, uint64_t stopped_at, const std::vector<int32_t> &heard, uint64_t now)
{
	for (int32_t x : heard)
		f.heard(x);
	const Env &env = env_;
	const Switches &switches = switches_;
	const Evidence &ev = ev_;
	const Placement &placement = placement_;
	const int32_t shard = std::as_const(res_).shard;
	const std::vector<const Fetch *> &asks = s.asks;
	const Far *far = of_run ? &of_run->far : nullptr;
	const Timing &times = env.times;
	const Terms &terms = env.terms;
	const Graph &graph = env.graph;
	// (asked again as long after of whichever node: a link's condition is its profile's, Evidence::link)
	const uint64_t again = times.ask_again(terms.link);
	const std::vector<Asked *> due = f.due(now, again);
	const Fetch &has = f;
	verify_.check([&] {
		// as each time it would find them, looking at every name wanted
		std::vector<const Asked *> all;
		std::set<Name> names;
		bool listed = true;
		size_t stand = 0;
		for (uint32_t g = 0; g < has.groups.size(); g++)
			for (uint32_t i = 0; i < has.groups[g].size(); i++) {
				if (!has.groups[g][i] || !names.insert(has.groups[g][i]->name).second)
					continue;
				const auto a = has.asked.find(has.groups[g][i]->name);
				listed = listed && a != has.asked.end() && a->second.place() == Asked::Place{ g, i };
				if (listed && a->second.until() == 0 && (a->second.at() == 0 || now - a->second.at() >= again))
					all.push_back(&a->second);
				// (after now: one whose time came is to be asked now)
				stand += listed && a->second.until() != 0;
				listed = listed && (a->second.until() == 0 || a->second.until() > now);
			}
		return listed && names.size() == has.asked.size() && std::equal(all.begin(), all.end(), due.begin(), due.end()) && stand == has.stand_now();
	}, "what it kept of what it asks for is other than what it wants");
	auto datagram_to = [&](int32_t x) -> Datagram & { return datagram(s, x); };
	const uint32_t place = due.empty() ? 0 : protocol::place(env, placement, shard);
	for (Asked *due_now : due) {
		Asked &a = *due_now;
		const Want &w = f.want(a);
		bool lost_all = false;
		int32_t lost_of = -1;
		// by what came, what is missing of it was lost (Fetch::lost_by)
		const bool evident = f.lost_now(a, now, lost_all, lost_of);
		// The node asked last that is passed: it gives nothing (Asked::still). One that was only the next by
		// name is not: the turn is past it. Its counterpart, which the ask was left with on no word of it
		// (to_make), has not answered since
		Fetch::looked_at(a, now, a.left && a.to == a.own && !ev.answering_entry(a.to, now) && !ev.quiet(a.to, now));
		// (what is asked several at once of the same nodes, a value of each step to fill a log or each range of
		// one whole, is asked each of another of those that hold it, so that they come over as many links up)
		const uint32_t turn = turn_of(w, place);
		const Own own_now = own_node(env, ev, placement, shard, now, w, a);
		Fetch::counterpart_is(a, own_now.x, own_now.stands_in, own_now.silent);
		Whom d = whom(env, switches, verify_, ev, placement, shard, now, asks, w, a, request, turn, far);
		if (d.over) {	// the turn is over
			Fetch::turn_over(a);
			d = now - a.last >= again ? whom(env, switches, verify_, ev, placement, shard, now, asks, w, a, request, turn, far) : Whom{};
		}
		if (d.over)
			Fetch::turn_came(a, {});
		else if (d.named)
			Fetch::turn_came(a, *d.named);
		// The value waits on a forecast: what makes it for this node is there and makes it soon, its
		// counterpart (own_makes_soon) or this node of parts to come (lazy). A node that holds it is seen: a
		// fact, that the value is made elsewhere, and it stays one whether that node answers on or not. It is
		// not asked at once. A stage's nodes are past a step a moment apart, and the first of them holds what
		// the stage hands on and the sum alone for that moment: asked then by every node that takes them, its
		// link up carries the others' share and its own next part waits behind. So the wait is late a poll
		// period after the fact was first seen (late_at, kept with the ask as long as the wait lasts; as it is
		// late once a value made with it came), and what the wait costs when its forecast fails is no more than
		// that
		const bool made_here = w.lazy && f.parts_come(a);
		if (d.taken && (made_here || (d.x != a.own && a.from < 0 && own_makes_soon(env, switches, ev, now, w, a, request)))) {
			Fetch::late_by(a, now + times.poll);
			if (now < a.late_at)
				d = made_here ? Whom{} : Whom{ a.own, false, Maker::soon };
		}
		if (made_here && !d.taken) {	// it waits here: no one to ask
			f.asked_at(a, now);
			continue;
		}
		const int32_t own = a.own, x = d.x;
		const bool taken = d.taken;	// of a node that gives it
		const bool with_maker = d.maker != Maker::no;	// its ask is left with a node that is to make it
		f.asked_at(a, now);	// asked; or no one to ask now: looked at again a while after
		// (it waits at that node no more; what the node asked now said before it was gone from is of a queue
		// that is no more)
		Fetch::goes_to(a, x, with_maker);
		// a range of a shard or of tables: they come of as many nodes at once as answer and hold them
		// (weights_wants), so each that may is asked about itself when it is time, and is known an answer's
		// time after, not once it happens to speak to this one
		if (in_storage(w.name))
			for (int32_t o : near(env, ev, placement, shard, w, turn))
				if (o != x && !ev.answering_entry(o, now) && ev.ask_due(o, now))
					datagram_to(o);
		if (x < 0)
			continue;
		Fetch::asked_as(a, taken, d.maker, now);
		// its counterpart, while another is asked (it did not answer) and it says nothing: asked about
		// itself when it is time, so that once it is heard again the next value is asked of it
		if (own >= 0 && own != x && ev.ask_due(own, now) && !ev.answering_entry(own, now))
			datagram_to(own);
		// The value not taken of a holder, and holding the node up (Want::holds_up: one asked ahead of its step
		// holds nothing up; from when is its computation's, not the ask's, which may be listed anew): it is
		// looked for by name, of who holds it now (Ask::ready: given if held, else nothing kept of the ask nor
		// made for it). Of its counterpart and the nodes of its own shard, which take what it takes and are the
		// likeliest to hold it, each poll period. Of its other candidates one after another, on in the value's
		// turn by name (by_name), one a poll period from a poll period on: where the node the ask is left with
		// is as far as any of its stage, no one has the value yet, and each other that is to make it does so a
		// moment before or after that one. Asked just then it would give all of it besides, and its link up is
		// taken from who it is to give it to.
		//
		// But if that node is behind, or nothing fresh is heard of it, the value is likely with others already,
		// whose records do not say so: it is looked for at once (with no word of it, from when its answer would
		// have come), and of one an answer's time after another, as the ask itself goes from one to the next
		// when it is left with none, so that who holds it is found as soon as when no ask is kept. Behind: by
		// its record it is more than a step before the farthest that a node of its stage has made, as far as is
		// known here (made_to; one step before, its word may be older than the other's)
		const LaneRecord *maker = with_maker ? made_by(ev, x, now, request) : nullptr;
		const bool behind = with_maker && (!maker || works_from(*maker) + 1 < (of_run ? made_to(graph.made_on(w.name).stage) : EMPTY));
		auto look_on = [&](uint32_t off, uint32_t len) {
			if (taken || w.holds_up == HoldsUp::not_yet)
				return;
			const uint64_t since = w.holds_up == HoldsUp::stopped ? std::max(a.lacked_since, stopped_at) : a.lacked_since;
			if (now - since < (!behind ? times.poll : maker ? 0 : again))
				return;
			const auto due = [&](uint64_t looked_at, uint64_t each) { return looked_at < since || now - looked_at >= each; };
			auto look = [&](int32_t o) { datagram_to(o).asks.push_back(Ask{ w.name, off, len, true, w.of }); };
			if (due(a.shard_looked_at, times.poll)) {
				Fetch::looked_on_shard(a, now);
				const Candidates of = candidates_of(env, shard, w);
				const auto may = [&](int32_t o) { return o != x && candidate(env, ev, o) && placement.place(of, o) && (!ev.quiet(o, now) || ev.ask_due(o, now)); };
				if (may(own))
					look(own);
				if (shard >= 0)
					for (int32_t o : placement.nodes_on(shard))
						if (o != own && may(o))
							look(o);
			}
			if (due(a.next_looked_at, behind ? again : times.poll)) {
				Fetch::looked_next(a, now);
				// (past its counterpart, looked at above, and round by the first)
				for (int k = 0; k < 3; k++) {
					const Whom next = by_name(env, ev, placement, shard, now, w, a, turn, x, shard);
					Fetch::turn_came(a, next.over ? Placement::Turn{} : *next.named);
					if (next.x >= 0 && next.x != own) {
						look(next.x);
						break;
					}
				}
			}
		};
		const Name &name = w.name;
		const auto slot = has.coming.find(name);
		const auto none = has.coming.end();
		// What is missing of it was lost on its way, by what came since (evident): it is asked for as that, of
		// the node it was on its way from, however its ask was left; of a parity's run alone, if that parity is
		// kept still
		const bool lost_run = evident && x == lost_of && !lost_all && slot != none && slot->second.parity;
		const bool lost = evident && x == lost_of && lost_all;
		// it waits at x to be made (no piece of it came: one that came says the value is there, and what is
		// missing of it is asked for, by its pieces, once none came for a while: Fetch::take), x keeps it, by
		// its word of no longer than a poll period ago; and it has nothing new to say
		if (switches.asked_once && a.kept.at != 0 && a.kept.life == ev.life_heard(x) && a.kept.at + times.poll > now && a.of == w.of &&
		    slot == none && !(a.late_at != 0 && now >= a.late_at) && !lost) {
			look_on(0, times.window(ev.link(x)));
			// (nothing waits for it: looked at again as it is to be said again, or is late)
			if (w.holds_up == HoldsUp::not_yet)
				f.stands(a, a.late_at != 0 ? std::min(a.kept.at + times.poll, a.late_at) : a.kept.at + times.poll);
			continue;
		}
		// (x keeps its ask: said now, it says something new)
		if (a.kept.at != 0 && (a.of != w.of || slot != none || lost))
			s.said_anew.insert(x);
		f.asks(a, x, w.of);
		// the window from the first piece missing; of it, the pieces missing only (those that came after a lost
		// one stay)
		const uint32_t window = times.window(ev.link(x));
		uint32_t off = 0;
		std::vector<Ask> gaps;
		if (slot != none)
			for (const auto &[at, len] : slot->second.gaps(window, off))
				gaps.push_back(Ask{ name, at, len, false, w.of, lost });
		if (gaps.empty())
			gaps.push_back(Ask{ name, off, window, false, w.of, lost });
		Fetch::window_is(a, off, window);
		// lost of it, the pieces missing of the run of the parity kept alone: those, and nothing else of it now
		// (the rest may be on its way: asked for once none came for a while)
		if (lost_run) {
			gaps.clear();
			for (const auto &[at, len] : slot->second.parity_gaps())
				gaps.push_back(Ask{ name, at, len, false, w.of, true });
		}
		for (const Ask &g : gaps)
			datagram_to(x).asks.push_back(g);
		// said again as its poll period at x is over: so are the others that wait there, and their periods
		// begin again with its own, so that all go in one datagram from then on, and their answers in one. (Its
		// own does as x answers: until then it is said again each time, and they with it.) In place of them all
		// one word may go, that they are as before (as_before)
		if (a.kept.at != 0 && a.kept.at + times.poll <= now) {
			f.said_again_at(a, x, now, [&](const Name &other, const Asked &o) { datagram_to(x).asks.push_back(Ask{ other, o.off, o.len, false, o.of }); });
			s.said_again.insert(x);
		}
		look_on(off, window);
	}
}

// the datagram of this settling's that asks x (its header first), begun if there is none; one
// full is sent, and another begun
Datagram &Asker::datagram(Settling &s, int32_t x)
{
	auto [it, first] = s.out.try_emplace(x);
	if (first || header_size(it->second) + ask_bytes > datagram_bytes) {
		if (!first)
			voice_.send(x, std::move(it->second));
		it->second = voice_.head(x, header_most);
		it->second.asking = true;
	}
	return it->second;
}

// The asks left with x that x said it keeps were said again in this settle, their poll period over (ask). In place of
// each of them in the datagram x is told that they are as before (AsBefore): how many, and the digest of their names,
// of all that any of its holdings left with x and x said it keeps. x answers whether that is what it keeps for this
// node, and keeps them on if it is (Giver::answer). Only if x said of each of them in this life of its that it keeps
// it, and none says anything new of itself. And not if they were said so last and x has not answered since that it is
// the same (as_before_waits_): what x keeps may be other than is thought here, so they go one by one, as they are in
// the datagram, and x says of each whether it keeps it.
void Asker::as_before(Settling &s, int32_t x)
{
	if (as_before_waits_.erase(x) > 0 || s.said_anew.count(x) > 0 || !switches_.asked_once)
		return;
	const auto d = s.out.find(x);
	if (d == s.out.end())
		return;
	const Life life = ev_.life_heard(x);
	std::set<Name> names;
	for (const Fetch *f : s.asks)
		for (const auto &[n, a] : f->asked)
			if (a.to == x && a.kept.at != 0) {
				if (!(a.kept.life == life) || f->coming.count(n) > 0)
					return;
				names.insert(n);
			}
	AsBefore all{ (uint16_t)names.size(), 0 };
	for (const Name &n : names)
		all.digest ^= name_digest(n);
	std::erase_if(d->second.asks, [&](const Ask &q) { return !q.ready && !q.lost && names.count(q.name) > 0; });
	d->second.as_before = all;
	as_before_waits_[x] = all.digest;
}

void Asker::send(Settling &s)
{
	for (int32_t x : s.said_again)
		as_before(s, x);
	for (auto &[x, d] : s.out)
		voice_.send(x, std::move(d));
}

}	// namespace protocol
