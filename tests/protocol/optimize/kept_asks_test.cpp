// Tests of the asks kept (protocol/optimize/kept_asks.h). The asking side: with whom an ask is left, when it is said again,
// what it is known by that a value is late or was lost, and when it is looked for besides. The giving side, on a lane, a
// storage and a link up of its own: which asks a node says it keeps, and with none kept, that it keeps none; an ask said as
// before is as one said by name.
#include <cstdint>
#include <format>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/optimize/kept_asks.h"
#include "tests/check.h"
#include "tests/protocol/exchange/asker_fixture.h"
#include "tests/protocol/exchange/giver_fixture.h"

using namespace protocol;
using namespace giver_fixture;
using namespace asker_fixture;

namespace {

bool says_as_before(OneGiver &a, int32_t x, const AsBefore &said)	// whether x is told that its asks are as it says
{
	Datagram d;
	d.from = x;
	d.as_before = said;
	return a.giver.answer(d, a.self, a.now).as_before->same;
}

}	// namespace

// ---- the asking side

// Of whom a value that no node is known to hold is asked: its counterpart, though it was never heard and another answers.
// Once that one is taken as absent, the one that stands in for it, never heard either, is there by the roster alone: one
// that answers and is to make the value is asked before it, be it later. Once it answers it is one of those that are to
// make it, by what it says as any other, and of two that are to alike the one asked. Node 1 asks for what stage 0 hands on
// of step 3, of node 0 by the layout
TEST(kept_asks_one_that_stands_in_is_asked_once_it_answers)
{
	for (int32_t cache : { 2, -1 }) {	// (node 4 is to make step 3 next, or in four steps)
		OneAsker o;
		o.runs();
		const Want w{ handed_name(o.r, 0, 3) };
		Asked a;
		const auto whom = [&] {
			o.asks();
			a.looked_at(o.asker.holders().counterpart(w), false, o.now);
			const Waiting::Stay s = o.left.stay(Holding::run, w, a, o.now);
			return std::pair{ s.at, s.soon };
		};
		CHECK(whom() == std::pair(0, true));
		o.says(4, cache);
		CHECK(whom() == std::pair(0, true));	// (the layout's own)
		// node 0 is gone, no word of it for a timeout: node 2, which node 4 tells was alive, stands in for it
		for (const uint64_t gone = o.now + o.times.timeout + ms_ns(100); o.now < gone; o.now += ms_ns(50))
			o.says(4, cache, EMPTY, 2);
		o.says(4, cache, EMPTY, 2);
		CHECK(whom() == std::pair(4, cache == 2) && o.peers.hearsay.gone(0, o.now) && a.own() == 2 && o.asker.holders().stands_in(w, 2));
		Datagram d = o.of(2);	// (it computes none yet: it is to begin)
		d.self.shard = 0;
		d.self.loaded = true;
		bool back = false;
		o.peers.hear(d, o.now, back);
		CHECK(whom() == (cache == 2 ? std::pair(4, true) : std::pair(2, false)));
		o.says(2, -1);	// it says where it is: far behind
		CHECK(whom() == (cache == 2 ? std::pair(4, true) : std::pair(2, false)));
	}
}

// The head's part is made for the request its maker computes, and the ask for it is not left with one that says it computes
// another. It counts by what that node said since the value is lacked: said before, it may have taken the request up since.
// One that computes none is to take it up; and what a stage hands on is made by one that comes to the request, whatever it
// computes now
TEST(kept_asks_a_heads_part_is_not_left_with_one_that_computes_another)
{
	const RequestId other{ 6, 1 };
	enum class Says { before, since, none_since };
	for (const Says says : { Says::before, Says::since, Says::none_since })
		for (const bool head : { true, false }) {
			OneAsker o;
			o.runs();
			const Want w{ head ? part_name(o.r, 0, head_round, 0) : handed_name(o.r, 0, 0) };
			Asked a;
			const auto of_0 = [&](const RequestId &computes) { peers_fixture::says(o.peers, computes, EMPTY, 0, 0, EMPTY, o.now, o.now); };
			of_0(other);
			o.says(2, EMPTY);
			o.now += ms_ns(1);
			CHECK(o.asker.holders().counterpart(w) == 0);
			a.looked_at(0, false, o.now);	// (lacked from now)
			o.now += ms_ns(1);
			if (says != Says::before)
				of_0(says == Says::since ? other : RequestId{});
			o.asks();
			const Waiting::Stay s = o.left.stay(Holding::run, w, a, o.now);
			CHECK(s.at == (head && says == Says::since ? 2 : 0), std::format("{} {}: {}", (int)says, head, s.at));
		}
}

// Left with the node that is to make them and kept there, the asks for the inputs of its next steps are said again a poll
// period later and no sooner, all together, and one word goes in place of them: once more a poll period after that node
// confirms it, by name if it did not. An ask that is not kept is said each time it is due, and so are all once the node
// has started again
TEST(kept_asks_are_said_once_a_poll_period)
{
	OneAsker o;
	o.runs();
	const Name first = handed_name(o.r, 0, 0), next = handed_name(o.r, 0, 1);
	const std::set<Name> both{ first, next };
	const AsBefore word{ 2, name_digest(first) ^ name_digest(next) };
	const auto goes_on = [&](uint64_t by) {	// (node 0 is at its start, as this one)
		o.now += by;
		o.says(0, EMPTY);
		return o.asks();
	};
	CHECK(asked_of(goes_on(0), 0) == both);
	for (const Name &n : both)
		o.answers(0, n, false, n == first);
	CHECK(asked_of(goes_on(o.again), 0) == std::set<Name>{ next });
	for (const Name &n : both)
		o.answers(0, n, false, true);
	const uint64_t kept = o.now;
	while (o.now + 2 * o.again < kept + o.times.poll) {
		const Asks s = goes_on(o.again);
		CHECK(asked_of(s, 0).empty() && s.as_before.empty(), std::format("{} ms after", (o.now - kept) / 1000000));
	}
	const auto at = [&](uint64_t t) { return goes_on(t - o.now); };	// (t: later than now)
	const auto as_before = [&](const Asks &s) { return s.as_before.contains(0) && s.as_before.at(0).word == word && s.as_before.at(0).names.size() == 2; };
	Asks s = at(kept + o.times.poll);
	CHECK(asked_of(s, 0) == both && as_before(s));
	Datagram d = o.of(0);
	d.as_before_answer = AsBefore::Answer{ true, word.digest };
	o.asker.answered(d);
	s = at(kept + 2 * o.times.poll);
	CHECK(asked_of(s, 0) == both && as_before(s));
	s = at(kept + 3 * o.times.poll);	// (not confirmed)
	CHECK(asked_of(s, 0) == both && s.as_before.empty());
	s = at(kept + 4 * o.times.poll);
	CHECK(asked_of(s, 0) == both && as_before(s));
	// started again, it keeps none of what it kept
	d = o.of(0);
	d.stamp.life.incarnation++;
	d.self.shard = 0;
	d.self.loaded = true;
	bool back = false;
	o.peers.hear(d, o.now, back);
	o.now += o.again;
	s = o.asks();
	CHECK(asked_of(s, 0) == both && s.as_before.empty());
}

// The first piece of a value of a node says that what it made before it, and keeps the ask for, left it before: missing
// still a jitter span later it is asked for as lost, at once. A parity of a value that is kept there says so of others and
// not of its own
TEST(kept_asks_what_was_made_before_a_value_that_came_was_lost)
{
	for (const uint8_t parity : { 0, 2 }) {
		OneAsker o;
		o.runs();
		const Name first = handed_name(o.r, 0, 0), next = handed_name(o.r, 0, 1);
		o.says(0, EMPTY);
		o.asks();
		for (const Name &n : { first, next })
			o.answers(0, n, false, true);
		o.now += o.again;
		CHECK(o.asks().all.empty());
		o.comes(0, next, 4 * piece_bytes, 0, parity);
		CHECK(o.asks().all.empty());
		o.now += o.env.terms.link.jitter_ns;
		bool lost = false;
		const Asks s = o.asks();
		for (const Asks::Saying &x : s.all)
			lost |= x.ask && x.to == 0 && x.ask->name == first && x.ask->lost;
		CHECK(lost && of_whom(s, first) == std::vector<int32_t>{ 0 });
	}
}

// A value made with one that is here now is late an answer's time later: kept or not, it is asked for each time from then
// on. Node 2 takes of stage 0 what it hands on of a step and that stage's parts of the handoff, made together
TEST(kept_asks_what_was_made_with_a_value_that_is_here_is_late)
{
	OneAsker o(2, block_layout(2, 2, 8, 1));
	o.runs();
	const Name handed = handed_name(o.r, 0, 0);
	std::vector<Name> with;
	const auto goes_on = [&](uint64_t by) {
		o.now += by;
		for (int32_t x : { 0, 1 })
			o.says(x, EMPTY);
		return o.asks();
	};
	const Asks s = goes_on(0);
	for (const Asks::Saying &x : s.all)
		if (x.ask) {
			o.answers(x.to, x.ask->name, false, true);
			if (o.env.graph.made_together(handed, x.ask->name) && x.ask->name != handed)
				with.push_back(x.ask->name);
		}
	CHECK(!with.empty() && of_whom(s, handed).size() == 1);
	CHECK(of_whom(goes_on(o.again), handed).empty());
	o.lane.put(with[0], std::vector<char>(8, 'p'));
	CHECK(of_whom(goes_on(1), handed).empty());
	CHECK(of_whom(goes_on(o.again - 1), handed).empty());
	for (int k = 0; k < 3; k++)
		CHECK(of_whom(goes_on(o.again), handed).size() == 1);
}

// Its step waits for a value whose ask is left with a node: while no node is known to be further, others are looked at for
// it a poll period later, and once each poll period. Once that node is behind what was made, by what one of its stage said
// or one of a later stage, which that stage made too, others are looked at at once, and the next each time an answer would
// have come; and so on whatever is said later. They are asked for it only if they hold it. What nothing waits for is not
// looked for
TEST(kept_asks_a_value_waited_for_is_looked_for_besides)
{
	for (const int32_t who : { 2, 3 }) {
		OneAsker o;
		o.runs();
		const Name waited = handed_name(o.r, 0, 0), next = handed_name(o.r, 0, 1);
		const auto goes_on = [&](uint64_t by, int32_t further) {	// (who: its KV cache is after this step)
			o.now += by;
			o.says(0, EMPTY);
			o.says(who, further);
			return o.asks();
		};
		const auto besides = [&](const Asks &s) {
			std::set<int32_t> out;
			for (const Asks::Saying &x : s.all)
				if (x.ask && x.to != 0) {
					CHECK(x.ask->ready && x.ask->name == waited);
					out.insert(x.to);
				}
			return out;
		};
		const uint64_t from = o.now;
		CHECK(besides(goes_on(0, EMPTY)).empty());
		for (const Name &n : { waited, next })
			o.answers(0, n, false, true);
		while (o.now + o.again < from + o.times.poll)
			CHECK(besides(goes_on(o.again, EMPTY)).empty());
		const std::set<int32_t> looked = besides(goes_on(2 * o.again, EMPTY));
		CHECK(looked.size() == 4 && looked.count(3) && looked.count(5) && looked.count(7));	// (its own shard's, and one of stage 0's)
		CHECK(besides(goes_on(o.again, EMPTY)).empty());
		std::set<int32_t> others;
		for (int k = 0; k < 3; k++) {
			const std::set<int32_t> one = besides(goes_on(o.again, k == 0 ? 2 : EMPTY));
			CHECK(one.size() == 1, std::to_string(one.size()));
			others.insert(one.begin(), one.end());
		}
		CHECK(others.size() >= 2 && !others.count(3));
	}
}

// What takes a slot of the link down is asked of one node at a time, each time of another by name while none is known to
// hold it: it is not left with one that is to make it, nor looked for besides. A range of the shard's weights; and a sum
// for its log, which the nodes that are to make it are there to be asked for
TEST(kept_asks_what_takes_a_slot_is_asked_of_one_at_a_time)
{
	const Layout l = block_layout(2, 2, 16, 1);
	Terms t = OneAsker::terms_on(l);
	for (auto &stage : t.model.stages)
		stage.shard_bytes = 2 * t.range_bytes;
	for (const bool weights : { true, false }) {
		OneAsker o(2, l, t);	// (its shard's nodes: 2, 6, 10, 14; its stage's others: 3, 7, 11, 15)
		if (weights)
			CHECK(o.res.pull());
		else
			o.runs();
		std::map<Name, std::set<int32_t>> of;
		for (const uint64_t until = o.now + 3 * o.times.poll; o.now < until; o.now += o.again) {
			for (int32_t x : { 3, 6, 7, 10 })
				o.says(x, EMPTY);
			o.says(15, 2, 2);	// (its log is further, so that there is something to fill; asked, it has nothing)
			std::map<Name, int> times;
			for (const Asks::Saying &x : o.asks().all)
				if (x.ask && x.ask->of != Class::step) {
					times[x.ask->name]++;
					of[x.ask->name].insert(x.to);
					o.answers(x.to, x.ask->name, false);
				}
			for (const auto &[n, k] : times)
				CHECK(k == 1, std::format("{} asked of {} at once", n.str(), k));
		}
		CHECK(!of.empty());
		for (const auto &[n, xs] : of)
			CHECK(xs.size() >= 3, std::format("{} asked of {}", n.str(), xs.size()));
	}
}

// The ask is with one node at a time: asked of another meanwhile, it is not taken as kept where it was before, though
// that node said so and is there; it is said there again until that node says so again
TEST(kept_asks_one_asked_of_another_is_kept_no_more)
{
	OneAsker o;
	o.runs();
	const Name first = handed_name(o.r, 0, 0), next = handed_name(o.r, 0, 1);
	const auto goes_on = [&] {
		o.now += o.again;
		o.says(0, EMPTY);
		return o.asks();
	};
	goes_on();
	for (const Name &n : { first, next })
		o.answers(0, n, false, true);
	CHECK(asked_of(goes_on(), 0).empty());
	o.says(2, 0, 0);	// (its log has it; asked, it has it not)
	CHECK(of_whom(goes_on(), first) == std::vector<int32_t>{ 2 });
	o.answers(2, first, false);
	for (int k = 0; k < 3; k++)
		CHECK(asked_of(goes_on(), 0) == std::set<Name>{ first }, std::to_string(k));
	o.answers(0, first, false, true);
	CHECK(asked_of(goes_on(), 0).empty());
}

// The word that the asks left with a node are as before stands for those it keeps and that say nothing new. One said as
// lost is new: no such word goes with it. One a piece came of is kept there no more: the word is of the others
TEST(kept_asks_as_before_is_said_of_what_is_kept_and_not_new)
{
	for (const bool lost : { true, false }) {
		OneAsker o;
		o.runs();
		const Name first = handed_name(o.r, 0, 0), next = handed_name(o.r, 0, 1);
		o.says(0, EMPTY);
		o.asks();
		for (const Name &n : { first, next })
			o.answers(0, n, false, true);
		const uint64_t poll_over = o.now + o.times.poll;
		o.now += o.again;
		CHECK(asked_of(o.asks(), 0).empty());
		o.now = poll_over - o.env.terms.link.jitter_ns;
		o.says(0, EMPTY);
		CHECK(asked_of(o.asks(), 0).empty());
		o.comes(0, lost ? next : first, 4 * piece_bytes);	// (made after the other: what is missing of that one was lost)
		o.now = poll_over;
		const Asks s = o.asks();
		bool says_lost = false;
		for (const Asks::Saying &x : s.all)
			says_lost |= x.ask && x.to == 0 && x.ask->lost;
		CHECK(says_lost == lost);
		if (lost)
			CHECK(s.as_before.empty());
		else
			CHECK(s.as_before.contains(0) && s.as_before.at(0).word == (AsBefore{ 1, name_digest(next) }));
	}
}

// What came of a node says that another value left it before only if both were asked as the same class: what no step waits
// for leaves behind what one does
TEST(kept_asks_what_came_of_another_class_says_nothing)
{
	OneAsker o;
	o.runs();
	const Name first = handed_name(o.r, 0, 0), next = handed_name(o.r, 0, 1);
	o.says(0, EMPTY);
	o.asks();
	o.answers(0, first, false, true);
	const auto came = [&](Class of) {
		std::vector<Name> out;
		for (const Waiting::By &m : o.left.came(Holding::run, next, Fetch::Took{ .taken = true, .began = true, .of = of, .whole = {} }, 0, o.now))
			out.push_back(m.name);
		return out;
	};
	CHECK(came(Class::bulk).empty() && came(Class::step) == std::vector<Name>{ first });
}

// What the nodes said they made is of one request: with the next one's begun, the node an ask is left with is behind no
// one, though another of its stage was steps further in the one before. So others are looked at a poll period later, and
// not at once
TEST(kept_asks_another_request_begins_with_nothing_made)
{
	OneAsker o;
	o.runs();
	o.says(0, EMPTY);
	o.says(2, 2);
	o.asks();
	const RequestId q{ 6, 1 };
	o.computes(q);
	const Name waited = handed_name(q, 0, 0);
	const uint64_t from = o.now;
	const auto goes_on = [&] {
		for (int32_t x : { 0, 2 })
			o.says(x, EMPTY);
		return of_whom(o.asks(), waited);
	};
	CHECK(goes_on() == std::vector<int32_t>{ 0 });
	for (const Name &n : { waited, handed_name(q, 0, 1) })
		o.answers(0, n, false, true);
	for (o.now += o.again; o.now + o.again < from + o.times.poll; o.now += o.again)
		CHECK(goes_on().empty(), std::format("{} ms after", (o.now - from) / 1000000));
	o.now = from + o.times.poll + o.again;
	CHECK(goes_on().size() > 1);
}

// ---- the giving side

// What the run is to make is kept apart from what it reads of its storage: it keeps so many asks for a value it makes
// as it goes on (KeptAsks::most), and says so of those and of no other; they keep none for a step's rows out, nor
// do those them. One said again is kept as it was. What is asked by one with no place is not read for it. Asked only
// if it holds it, nothing is kept. Made, the value is given for the asks kept, and there is room again; made no more,
// the asks go and their askers are to be told
TEST(giving_says_which_asks_it_keeps)
{
	OneGiver a(terms_with(Terms{}.range_bytes, 0, 0.5));
	a.runs();
	a.res.found({}, { 0, 1 });
	const Give &g = a.giver.asks(Holding::run), &left = a.left.asks();
	const int32_t M = (int32_t)left.most(), S = (int32_t)g.most();
	CHECK(M >= 3 && M <= 25 && S >= 1 && S <= 15, std::format("{} {}", M, S));
	const Name made = handed_name(a.r, 0, 3), next = handed_name(a.r, 0, 4), stored = rows_name(a.r, 0, 0), other = rows_name(a.r, 1, 0);
	const auto kept = [&](int32_t x, const Name &n) {
		const Answer s = a.asks(x, n);
		CHECK(!s.held);
		return s.kept;
	};
	for (int32_t x = 1; x <= M; x++)
		CHECK(kept(x, made));
	CHECK(!kept(M + 1, made) && !kept(M + 2, made) && kept(2, made) && a.kept(left) == (size_t)M);
	for (int32_t x = 1; x <= S; x++)
		CHECK(a.asks(30 + x, stored).held);
	CHECK(a.asks(30, other).ahead > 0 && a.kept(left) == (size_t)M && a.kept(g) == (size_t)S);
	CHECK(left.kept() == (size_t)M && g.kept() == (size_t)S && a.jobs.has(stored) && !a.jobs.has(other));
	CHECK(!a.asks(1, made, Class::step, true).kept);	// (looked for of who holds it: nothing is kept of it)
	a.lane.put(made, encode_handed({ 7 }, std::vector<char>(2 * P, 'p')));
	std::map<int32_t, std::set<Name>> has;
	for (int ticks = 0; ticks < 400 && (ticks == 0 || a.up.wanted_at() != 0); ticks++, a.now += a.times.tick)
		a.goes_on(has);
	for (int32_t x = 1; x <= M; x++)
		CHECK(has[x] == std::set<Name>{ made }, std::to_string(x));
	for (int32_t x = 1; x <= S; x++)
		CHECK(has[30 + x] == std::set<Name>{ stored }, std::to_string(x));
	CHECK(has.size() == (size_t)(M + S) && left.kept() == 0 && g.kept() == 0);
	CHECK(kept(4, next));
	// it makes it no more: the ask is dropped, and its place with it
	a.self.loaded = false;
	CHECK(!kept(5, next) && a.looks() == std::set<int32_t>{ 4 } && left.kept() == 0);
}

// Asks not kept: what the run is to make is not held, and nothing is kept of the ask; what it makes only when asked is
// begun all the same. One word that asks are as before is not answered
TEST(giving_keeps_nothing_with_asks_not_kept)
{
	OneGiver a;
	a.giver.attach(nullptr);
	a.runs();
	const Name made = handed_name(a.r, 0, 3), head = part_name(a.r, 0, head_round, 1);
	CHECK(a.asks(1, made) == Answer{ made } && a.asks(1, head) == Answer{ head } && a.jobs.has(head));
	CHECK(a.giver.asks(Holding::run).kept() == 0 && a.left.asks().kept() == 0);
	Datagram d;
	d.from = 1;
	d.as_before = AsBefore{ 1, name_digest(made) };
	CHECK(!a.giver.answer(d, a.self, a.now).as_before);
	a.lane.put(made, encode_handed({ 7 }, std::vector<char>(P, 'p')));
	CHECK(a.looks().empty() && a.up.wanted_at() == 0);
}

// A step's rows asked for while the run lacks the step's tokens are to be made, and the ask is left here; asked again once
// it has them, they are to be read, and the ask is kept with those for what the storage holds, and is left here no more.
// And the other way: the head's part, had while the shard's weights are loaded, is to be made once they are loaded again
TEST(giving_keeps_an_ask_in_one_place)
{
	OneGiver a;
	a.runs();
	a.res.found({}, { 0 });
	const Name rows = rows_name(a.r, 0, 1);	// (of the first token generated)
	const Give &g = a.giver.asks(Holding::run), &left = a.left.asks();
	CHECK(a.asks(1, rows).kept && left.find(rows, 1) && !g.find(rows, 1) && a.left.left_by(1) == (AsBefore{ 1, name_digest(rows) }));
	a.headers.put(token_name(a.r, 0), encode_token(5));
	a.looks();
	CHECK(a.asks(1, rows).held && g.find(rows, 1) && !left.find(rows, 1) && a.left.left_by(1) == AsBefore{});
	const Name head = part_name(a.r, 0, head_round, 1);
	a.loads();
	CHECK(a.asks(1, head).held && g.find(head, 1) && !left.find(head, 1));
	a.res.load(a.cmp);
	CHECK(a.asks(1, head).kept && left.find(head, 1) && !g.find(head, 1));
}

// What it keeps of an asker's asks for what it is to make: so many, of that digest of their names, as each is kept and
// goes. Said again all at once, as before (AsBefore), each is kept on from then for as long as one said by name is;
// another asker's are not, nor is one for what is in the storage. Said with another digest, they are not as before,
// and none is kept on
TEST(giving_keeps_on_what_is_said_as_before)
{
	OneGiver a;
	a.runs();
	a.res.found({}, { 0 });
	const Name part = handed_name(a.r, 0, 3), sum = handed_name(a.r, 0, 4), third = handed_name(a.r, 0, 5), stored = rows_name(a.r, 0, 0);
	const Give &g = a.giver.asks(Holding::run), &left = a.left.asks();
	CHECK(a.asks(1, part).kept && a.asks(1, sum).kept && a.asks(2, part).kept && a.asks(1, stored).held);
	CHECK(a.left.left_by(1) == (AsBefore{ 2, name_digest(part) ^ name_digest(sum) }) && a.left.left_by(2) == (AsBefore{ 1, name_digest(part) }) &&
	      a.left.left_by(3) == AsBefore{});
	a.lane.put(part, encode_handed({ 7 }, std::vector<char>(P, 'p')));
	a.looks();
	CHECK(a.left.left_by(1) == (AsBefore{ 1, name_digest(sum) }) && a.left.left_by(2) == AsBefore{});
	CHECK(a.asks(1, third).kept && a.asks(2, third).kept && a.kept(left) == 3 && a.kept(g) == 1);
	const uint64_t kept_for = a.times.asks_kept_for(), tick = a.times.tick;
	a.now += kept_for - tick;
	CHECK(!says_as_before(a, 2, AsBefore{ 1, name_digest(sum) }) && !says_as_before(a, 2, AsBefore{ 2, name_digest(third) }));
	CHECK(says_as_before(a, 1, a.left.left_by(1)));
	a.now += 2 * tick;	// node 2's is as old as an ask is kept, and the one for what is stored; node 1's were said since
	a.looks();
	CHECK(a.kept(left) == 2 && a.left.left_by(1).count == 2 && a.left.left_by(2) == AsBefore{} && g.kept() == 0, std::to_string(a.kept(left)));
	a.now += kept_for - 2 * tick;
	a.looks();
	CHECK(a.kept(left) == 2);
	a.now += 2 * tick;
	a.looks();
	CHECK(a.kept(left) == 0 && a.left.left_by(1) == AsBefore{});
}

// What the run makes only when asked for is asked for still by an ask said as before, as by one said by name: the job
// does not go a timeout after the ask came, while its asker says each poll period that its asks are as before; said no
// more, the ask goes, and the job a timeout after it was last said
TEST(giving_makes_on_what_is_said_as_before)
{
	OneGiver a;
	a.runs();
	const Name head = part_name(a.r, 0, head_round, 1);
	const Give &left = a.left.asks();
	CHECK(a.asks(1, head).kept && a.jobs.has(head));
	const auto goes_on = [&] {
		a.looks();
		a.jobs.expire(a.now, a.ev.timeout, a.verify);
	};
	for (const uint64_t until = a.now + 2 * a.ev.timeout; a.now < until; goes_on()) {
		a.now += a.times.poll;
		CHECK(says_as_before(a, 1, a.left.left_by(1)));
	}
	CHECK(a.jobs.has(head) && a.kept(left) == 1 && a.left.left_by(1) == (AsBefore{ 1, name_digest(head) }));
	a.now += a.times.asks_kept_for() + a.times.tick;
	goes_on();
	CHECK(a.kept(left) == 0 && a.left.left_by(1) == AsBefore{} && a.jobs.has(head));
	a.now += a.ev.timeout;
	goes_on();
	CHECK(a.jobs.all().empty());
}

// The asks left are the run's: with another request computed here none is kept, whoever left it, no one is told of it, and
// none is as before
TEST(giving_keeps_no_ask_for_a_request_before)
{
	OneGiver a;
	a.runs();
	const Name made = handed_name(a.r, 0, 3);
	CHECK(a.asks(1, made).kept && a.asks(2, made).kept);
	const AsBefore left = a.left.left_by(1);
	a.computes(RequestId{ 6, 1 });
	CHECK(a.left.asks().kept() == 0 && a.left.left_by(1) == AsBefore{} && !says_as_before(a, 1, left) && a.looks().empty());
}

// What is read of the storage is given to who still says its ask as it comes: one that said it no more for as long as it
// would have had several answers is asking elsewhere. An ask left here is said once a poll period, and is given for all the
// same, as long as it is kept
TEST(giving_gives_what_it_read_to_who_still_asks)
{
	for (const bool late : { false, true }) {
		OneGiver a;
		a.runs();
		const Name read = handed_name(r1, 0, 0), made = handed_name(a.r, 0, 3);
		a.logs_hold(LogId{ r1, 0 }, read, std::vector<char>(P, 'x'));
		CHECK(a.asks(1, read).held && a.asks(2, made).kept);
		std::map<int32_t, std::set<Name>> has;
		a.goes_on(has);
		CHECK(has.empty() && a.store.log_reads.size() == 1);
		a.now += a.times.said_still(a.link) + late;
		CHECK(a.times.said_still(a.link) + 1 < a.times.asks_kept_for());
		a.lane.put(made, encode_handed({ 7 }, std::vector<char>(P, 'p')));
		for (int k = 0; k < 10; k++, a.now += a.times.tick)
			a.goes_on(has);
		CHECK(has.count(1) == !late && has[2] == std::set<Name>{ made }, std::to_string(late));
	}
}
