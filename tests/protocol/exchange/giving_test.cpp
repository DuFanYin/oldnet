// Tests of the giving side (protocol/exchange/giving.h), on a lane, a storage and a link up of its own: the asks it
// keeps are so many at most, whoever and however many ask, and every asker has its value in the end; what is said of an
// ask, by what is next to leave; what it reads of its storage for who asks.
#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/exchange/giving.h"
#include "tests/check.h"
#include "tests/protocol/exchange/giver_fixture.h"

using namespace protocol;
using namespace giver_fixture;

// Twenty nodes ask for four ranges each of the ten in its storage, and it keeps so many asks at most as its link up sends
// pieces in an ask's time (Give::stored_most): every one is told the range is there, those it does not keep how much
// waits before it, and that never as being read, so that they go elsewhere if they do not come nearer. Each says its
// ask again, and has every range in the end
TEST(giving_keeps_so_many_asks_and_every_asker_is_given)
{
	OneGiver a(terms_with(3 * P, 10 * 3 * P, 1));
	a.res.found({ 0 }, {});
	const Give &g = a.giver.asks(Holding::weights);
	const size_t most = g.most();
	CHECK(most >= 2 && most <= 20, std::to_string(most));
	std::vector<Name> names;
	for (int32_t k = 0; k < 10; k++)
		names.push_back(weights_name(0, k));
	std::map<int32_t, std::set<Name>> wants, has;
	for (int32_t x = 1; x <= 20; x++)
		for (int32_t k = 0; k < 4; k++)
			wants[x].insert(names[(size_t)((x + 3 * k) % 10)]);
	size_t kept_most = 0, turned_away = 0;
	int rounds = 0;
	for (; rounds < 1000 && has != wants; rounds++) {
		for (const auto &[x, ns] : wants)
			for (const Name &n : ns)
				if (!has[x].count(n)) {
					const size_t before = a.kept(g);
					const Answer s = a.asks(x, n);
					CHECK(s.held && !s.kept);
					if (!a.holdings.weight_reads().held(n, Class::step) && !g.find(n, x)) {
						turned_away++;
						CHECK(before == most && !s.reading && s.ahead > 0);
					}
					kept_most = std::max(kept_most, a.kept(g));
				}
		for (uint64_t until = a.now + a.times.ask_again(a.link); a.now < until; a.now += a.times.tick)
			a.goes_on(has);
	}
	CHECK(has == wants, std::format("after {} rounds", rounds));
	CHECK(kept_most == most && turned_away > 20 && g.kept() == a.kept(g), std::format("{} kept, {} turned away", kept_most, turned_away));
}

// Of a range in its storage it says that it is read while what is next to leave of the class it is asked for as is still to
// be read, it or one before it; and once that is read, how much is before it. What is read for another class says nothing
// of it: the class is as each asker says, whatever the value's name
TEST(giving_says_it_reads)
{
	OneGiver a(terms_with(100 * P, 101 * P));
	a.runs();
	a.res.found({ 0 }, {});
	const Name one = weights_name(0, 0), two = weights_name(0, 1), held = handed_name(a.r, 0, 5);	// (a hundred pieces, one piece; and one in memory)
	a.lane.put_made(held, std::vector<char>(100 * P, 'h'));
	std::map<int32_t, std::set<Name>> has;
	CHECK(a.asks(1, one, Class::bulk).reading && a.asks(2, two, Class::bulk).reading);
	CHECK(!a.asks(3, held).reading && !a.asks(4, held).reading);
	const Answer behind = a.asks(5, two);	// (as a step waits for it: behind the others of that class, given already)
	CHECK(behind.held && !behind.reading && behind.ahead > 100 * P);
	a.goes_on(has);	// (begun to be read)
	CHECK(a.asks(2, two, Class::bulk).reading);
	a.goes_on(has);
	const Answer read = a.asks(2, two, Class::bulk);	// (one is read: its pieces wait before two's)
	CHECK(read.held && !read.reading && read.ahead > 0, std::format("{} {} {}", read.held, read.reading, read.ahead));
}

// The head's part of its shard, which it makes when it is asked: its weights loaded, it says it has it and that it is not
// there yet, as of a value being read, and the ask is a job from then, of who asked. Before its weights are loaded it
// could not make it, and says it has it not; and one that asks only for what is ready is told so too, and begins nothing
TEST(giving_says_it_makes_the_heads_part)
{
	OneGiver a(terms_with(100 * P, 101 * P));
	a.runs();
	const Name head = part_name(a.r, 0, head_round, 1);
	CHECK(!a.asks(3, head).held);	// (no weights loaded)
	a.loads();
	a.jobs.expire(a.now + 2 * a.times.timeout, a.times.timeout, a.verify);	// (the job of that ask is gone)
	CHECK(!a.asks(3, head, Class::step, true).held && !a.jobs.has(head));
	const Answer at = a.asks(4, head);
	CHECK(at.held && at.reading && a.jobs.has(head) && a.jobs.all().at(head).from == 4, std::format("{} {} {}", at.held, at.reading, a.jobs.has(head)));
}

// It has what it makes when asked only of the shard it is on and of the request it computes: of the head's part of another
// shard of its stage, or of another request, it says that it has it not, and nothing is begun. With another request
// computed it is that one's it has. Nor has it a step's rows whose tokens it lacks, though it begins them: the tokens are
// others' to make, and may be long in coming
TEST(giving_makes_the_heads_part_of_its_shard_and_request_alone)
{
	const Layout two = block_layout(2, 2, 9, 1);
	Terms t;
	t.model = ModelShape(two.G);
	OneGiver a(t, 100 * P, two);
	a.runs();
	a.loads();
	const RequestId other{ 6, 1 };
	const Name own = part_name(a.r, 0, head_round, 1), of_other = part_name(other, 0, head_round, 1);
	for (const Name &n : { part_name(a.r, 1, head_round, 1), of_other })
		CHECK(!a.asks(3, n).held && a.jobs.all().empty(), n.str());
	CHECK(a.asks(3, own).held && a.jobs.has(own));
	a.res.found({}, { 0 });
	const Name rows = rows_name(a.r, 0, 2);
	CHECK(!a.asks(3, rows).held && a.jobs.has(rows));
	a.computes(other);
	CHECK(!a.asks(3, own).held && a.asks(3, of_other).held);
}

// The ask for what it makes when asked stays with those for what its storage holds, asks kept or not: once the part is made
// each that asked is given it, with no other word from it. One that asked only for what is ready is given nothing
TEST(giving_gives_the_heads_part_once_it_is_made)
{
	for (const bool kept : { true, false }) {
		OneGiver a;
		if (!kept)
			a.giver.attach(nullptr);
		a.runs();
		a.loads();
		const Name head = part_name(a.r, 0, head_round, 1);
		const Give &g = a.giver.asks(Holding::run);
		CHECK(a.asks(3, head).held && a.asks(4, head).held && !a.asks(2, head, Class::step, true).held);
		CHECK(g.find(head, 3) && g.find(head, 4) && g.kept() == 2 && a.left.asks().kept() == 0);
		std::map<int32_t, std::set<Name>> has;
		a.lane.put(handed_name(a.r, 1, 1), encode_handed({ 7 }, std::vector<char>{ 'h' }));
		a.goes_on(has);
		CHECK(a.cmp.heads == std::vector<int32_t>{ 1 } && has.empty() && g.kept() == 2);
		a.now += a.times.tick;
		CHECK(a.jobs.head_made(1, a.now) == head);
		a.lane.put_made(head, std::vector<char>(8, 'm'));
		for (int k = 0; k < 3; k++, a.now += a.times.tick)
			a.goes_on(has);
		CHECK(has == (std::map<int32_t, std::set<Name>>{ { 3, { head } }, { 4, { head } } }) && g.kept() == 0);
	}
}

// A slice asked of a node's logs is given of the whole its log holds: the whole is read once for every slice asked, and
// each asker is given its slice cut of it (Graph::cut), the slices together the whole. Stage 0 of three shards, an
// all-reduce that adds 8 bytes a token
TEST(giving_gives_a_slice_of_the_whole_its_log_holds)
{
	const Layout three = block_layout(3, 3, 22, 3);
	Terms t;
	t.model = ModelShape(three.G);
	t.model.stages[0].allreduces = { AllreduceBytes{ 0, 8 }, AllreduceBytes{} };
	t.model.stages[1].allreduces.resize(1);
	OneGiver a(t, 100 * P, three);
	const Name whole = sum_name(r1, 0, 0, 1);
	const std::vector<char> sum{ 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' };
	a.logs_hold(LogId{ r1, 0 }, whole, sum);
	for (int k = 0; k < 3; k++)
		CHECK(a.asks(1 + k, slice_name(whole, k)).held);
	CHECK(!a.asks(4, slice_name(sum_name(r1, 0, 0, 2), 1)).held);	// (of a step its log does not hold)
	std::map<int32_t, std::set<Name>> has;
	a.goes_on(has);
	CHECK(a.store.log_reads == (std::vector<std::pair<LogId, Name>>{ { LogId{ r1, 0 }, whole } }));
	a.goes_on(has);
	a.goes_on(has);
	CHECK(a.store.log_reads.empty() && has.size() == 3);
	std::vector<char> all;
	for (int k = 0; k < 3; k++) {
		const std::vector<char> &cut = a.got[{ 1 + k, slice_name(whole, k) }];
		CHECK(cut == *a.env.graph.cut(slice_name(whole, k), sum), std::to_string(k));
		all.insert(all.end(), cut.begin(), cut.end());
	}
	CHECK(all == sum);
}

// What a node reads of its logs for others is bounded, however many are asked for: of what is wanted for one thing as
// many bytes as three ranges of the weights, read or held, and the rest wait, those asked first the first, whatever
// their names
TEST(giving_reads_its_logs_within_a_bound)
{
	OneGiver a;
	const auto name = [](int32_t i) { return handed_name(r1, 0, i); };
	const size_t large = a.times.window(a.link);	// as large as a window of a value
	for (int32_t i = 0; i < 12; i++)
		a.logs_hold(LogId{ r1, 0 }, name(i), std::vector<char>(large, 'x'));
	const std::vector<int32_t> asked{ 9, 2, 11, 5, 0, 8, 1, 3, 10, 4 };
	uint64_t most = 0;
	size_t came = 0;
	std::map<int32_t, std::set<Name>> has;
	for (int k = 0; k < 100 && came < asked.size(); k++, a.now += a.times.tick) {
		for (size_t i = came; i < asked.size(); i++)	// (each asked for until it is put to the storage to be read)
			CHECK(a.asks(1, name(asked[i]), Class::bulk).held);
		a.goes_on(has);
		for (const auto &[id, n] : a.store.log_reads)
			CHECK(came < asked.size() && n == name(asked[came++]));
		most = std::max(most, a.holdings.held_bytes());
	}
	CHECK(came == asked.size() && most >= 4 * large && most <= 3 * (a.env.terms.range_bytes + value_held), std::format("{} came, {} held", came, most));
}

// Two nodes each pull four ranges of a shard of the one that holds them, one after another, a window at a time; two ranges
// are read at once at most, each held a while after it left. The link up is never without something to send from the first
// piece to the last: while a range leaves whole, the one before it goes from memory and the next is read
TEST(giving_reads_the_next_value_while_one_leaves)
{
	const Timing times;
	const uint32_t window = pieces_of(times.window({})) * P, range = 4 * window;
	OneGiver a(terms_with(range, 8 * (uint64_t)range), range);
	a.res.found({ 0 }, {});
	struct Puller {
		std::vector<Name> wants;
		uint32_t got = 0, asked = 0;	// of the first of them
		uint64_t last = 0;		// when it was asked for last, or a piece of it came
	};
	std::map<int32_t, Puller> pullers;
	for (int32_t k = 0; k < 8; k++)
		pullers[1 + k % 2].wants.push_back(weights_name(0, k));
	std::vector<std::pair<uint64_t, Name>> reads;	// what is being read, and when it comes: 100 ms after it was to be
	uint64_t began = 0, idle = 0;
	std::vector<int32_t> whole;	// who had a range whole, one after another
	for (const uint64_t until = a.now + s_ns(10); a.now < until && whole.size() < 8; a.now += ms_ns(1)) {
		for (auto &[x, w] : pullers)
			if (!w.wants.empty() && ((w.asked < range && w.got + window / 2 >= w.asked) || a.now - w.last >= a.times.ask_again(a.link))) {
				Datagram d;
				d.from = x;
				d.asks = { Ask{ w.wants[0], w.got, window, false, Class::bulk } };
				a.giver.answer(d, a.self, a.now);
				w.asked = std::min(w.got + window, range);
				w.last = a.now;
			}
		while (!reads.empty() && reads[0].first <= a.now) {
			a.holdings.weights_read(reads[0].second, true, std::vector<char>(range, 'w'), a.now);
			reads.erase(reads.begin());
		}
		a.looks();
		if (began != 0 && a.up.free_at() < a.now)
			idle += ms_ns(1);
		a.up.drain(
			a.now, [](int32_t) { return false; },
			[&](int32_t to, const Piece &p) {
				a.up.sent(p.bytes.size(), a.now);
				Puller &w = pullers.at(to);
				CHECK(!w.wants.empty() && p.name == w.wants[0]);
				began = began ? began : a.now;
				w.last = a.now;
				if ((w.got += (uint32_t)p.bytes.size()) == range) {
					whole.push_back(to);
					w.wants.erase(w.wants.begin());
					w.got = w.asked = 0;
				}
			});
		if (a.now % a.times.tick == 0)
			a.up.forget(a.now, a.times.timeout);
		a.holdings.read(a.now);
		for (const Name &n : std::exchange(a.store.ranges, {}))
			reads.emplace_back(a.now + ms_ns(100), n);
	}
	CHECK(whole == (std::vector<int32_t>{ 1, 2, 1, 2, 1, 2, 1, 2 }), std::format("{} whole", whole.size()));
	CHECK(idle <= ms_ns(5), std::format("the link had nothing to send for {} ms", idle / 1000000));
}
