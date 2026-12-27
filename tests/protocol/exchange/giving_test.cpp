// Tests of the giving side (protocol/exchange/giving.h), on a lane, a storage and a link up of its own: the asks it
// keeps are so many at most, whoever and however many ask, and every asker has its value in the end; which asks it says
// it keeps; an ask said as before is as one said by name; what is said of an ask, by what is next to leave.
#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/exchange/giving.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;

namespace {

constexpr uint32_t P = piece_bytes;
const RequestId r1{ 9, 1 };	// a request the fixture's lane does not compute

// the fixture's terms, with a shard of stage 0 of so many bytes in ranges of `range`, and a link up of so many Mbit/s
Terms terms_with(uint64_t range, uint64_t shard_bytes, double up_mbit = Link{}.up_mbit)
{
	Terms t = lane_fixture::OneLane::terms_on(block_layout(2, 1, 5, 1));
	t.range_bytes = range;
	t.model.stages[0].shard_bytes = shard_bytes;
	t.link.up_mbit = up_mbit;
	return t;
}

// Node 0 of the lane fixture as others ask of it: its lane, its storage, its link up, and its giving side. What it puts
// to its storage to be read comes when the test says
struct OneGiver : lane_fixture::OneLane {
	const Switches switches;
	const Timing &times = env.times;
	const Link &link = env.terms.link;
	Evidence ev;
	Placement placement;
	Uplink up;
	Jobs jobs;
	Holdings holdings;
	Giver giver;
	Self self;
	uint64_t now = s_ns(1);
	explicit OneGiver(Terms t = terms_with(Terms{}.range_bytes, 0), uint64_t longest = 100 * P, Layout l = block_layout(2, 1, 5, 1))
		: OneLane(0, std::move(t), std::move(l)), ev(env.times, env.terms.link, 50), placement(env.graph), up(env.times, env.terms.link, false, longest),
		  jobs(lane, cmp, store), holdings(env, lane, headers, logs, res, placement, store, changes), giver(env, switches, verify, ev, up, holdings)
	{
		self.shard = res.shard();
	}
	std::map<Name, std::vector<char>> logged;	// what its logs hold, as its storage reads it
	void logs_hold(const LogId &id, const Name &n, std::vector<char> bytes)
	{
		logs.put(id, n, std::make_shared<const std::vector<char>>(bytes), store);
		logged[n] = std::move(bytes);
	}
	void runs()	// its lane computes r, the request itself here, and its shard's weights are loaded
	{
		begins();
		has_request();
		holdings.run_changed(&jobs);
		giver.run_changed();
		self.loaded = true;
	}
	Answer asks(int32_t x, const Name &n, Class of = Class::step, bool ready = false)
	{
		Datagram d;
		d.from = x;
		d.asks = { Ask{ n, 0, 0, ready, of } };
		return giver.answer(d, self, now).answers.at(0);
	}
	AsBefore left(int32_t x) const	// what x left here for what is to be made, of every holding
	{
		AsBefore all;
		for (Holding c : { Holding::weights, Holding::logs, Holding::run }) {
			const AsBefore of = giver.asks(c).as_before(x);
			all.count += of.count;
			all.digest ^= of.digest;
		}
		return all;
	}
	bool says_as_before(int32_t x, const AsBefore &said)	// whether x is told that its asks are as it says
	{
		Datagram d;
		d.from = x;
		d.as_before = said;
		return giver.answer(d, self, now).as_before->same;
	}
	// the asks kept are looked at, as a node does when it settles: whom it is to tell that its ask is to be had no more
	std::set<int32_t> looks(std::vector<Name> held = {})
	{
		for (const Name &n : Changes::take(changes.held))
			held.push_back(n);
		for (const Name &n : Changes::take(changes.header))
			held.push_back(n);
		std::set<int32_t> no_more;
		if (lane.run())
			no_more = giver.kept(Holding::run, held, self, now);
		giver.kept(Holding::weights, Changes::take(changes.read_weights), self, now);
		giver.kept(Holding::logs, Changes::take(changes.read_logs), self, now);
		return no_more;
	}
	std::map<std::pair<int32_t, Name>, std::vector<char>> got;	// the bytes that left, by whom they went to
	// what was put to the storage to be read is read; the asks kept are looked at; what the link takes by the next tick
	// leaves (has: whom each piece went to); and what may be read next is put to the storage
	void goes_on(std::map<int32_t, std::set<Name>> &has)
	{
		for (const auto &[id, n] : std::exchange(store.log_reads, {})) {
			logs.read_done(id, n, true);
			holdings.log_read(n, true, std::vector<char>(logged.at(n)), now);
		}
		for (const Name &n : std::exchange(store.ranges, {})) {
			const uint64_t off = (uint64_t)n.step * env.terms.range_bytes;
			holdings.weights_read(n, true, std::vector<char>((size_t)std::min(env.terms.range_bytes, env.graph.stored_bytes(n) - off), 'a'), now);
		}
		if (lane.run()) {
			jobs.begin();
			for (const auto &[g, step] : std::exchange(store.rows, {})) {
				jobs.made(rows_name(r, g, step), now);
				lane.put_made(rows_name(r, g, step), std::vector<char>(P, 'r'));
			}
		}
		looks();
		for (uint64_t at = now; at != 0 && at < now + times.tick; at = up.wanted_at())	// (called as its link asks, until the next tick)
			up.drain(
				at, [](int32_t) { return false; },
				[&](int32_t to, const Piece &p) {
					up.sent(p.bytes.size(), at);
					has[to].insert(p.name);
					got[{ to, p.name }].insert(got[{ to, p.name }].end(), p.bytes.begin(), p.bytes.end());
				});
		holdings.read(now);
	}
	size_t kept(Holding c) const
	{
		size_t k = 0;
		giver.asks(c).first_to_go([&](const Name &) { return [&](int32_t, const Awaited &) { return k++, false; }; });	// (every one is looked at)
		return k;
	}
};

}	// namespace

// Twenty nodes ask for four ranges each of the ten in its storage, and it keeps so many asks at most as its link up sends
// pieces in an ask's time (Give::stored_most): every one is told the range is there, those it does not keep how much
// waits before it, and that never as being read, so that they go elsewhere if they do not come nearer. Each says its
// ask again, and has every range in the end
TEST(giving_keeps_so_many_asks_and_every_asker_is_given)
{
	OneGiver a(terms_with(3 * P, 10 * 3 * P, 1));
	a.res.found({ 0 }, {});
	const Give &g = a.giver.asks(Holding::weights);
	const size_t most = g.most().stored;
	CHECK(most >= 2 && most <= 20 && g.most().to_make == 0, std::to_string(most));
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
					const size_t before = a.kept(Holding::weights);
					const Answer s = a.asks(x, n);
					CHECK(s.held && !s.kept);
					if (!a.holdings.weight_reads().held(n, Class::step) && !g.find(n, x)) {
						turned_away++;
						CHECK(before == most && !s.reading && s.ahead > 0);
					}
					kept_most = std::max(kept_most, a.kept(Holding::weights));
				}
		for (uint64_t until = a.now + a.times.ask_again(a.link); a.now < until; a.now += a.times.tick)
			a.goes_on(has);
	}
	CHECK(has == wants, std::format("after {} rounds", rounds));
	CHECK(kept_most == most && turned_away > 20 && g.kept(true) == a.kept(Holding::weights), std::format("{} kept, {} turned away", kept_most, turned_away));
}

// What the run is to make is kept apart from what it reads of its storage: it keeps so many asks for a value it makes
// as it goes on (Give::to_make_most), and says so of those and of no other; they keep none for a step's rows out, nor
// do those them. One said again is kept as it was. What is asked by one with no place is not read for it. Asked only
// if it holds it, nothing is kept. Made, the value is given for the asks kept, and there is room again; made no more,
// the asks go and their askers are to be told
TEST(giving_says_which_asks_it_keeps)
{
	OneGiver a(terms_with(Terms{}.range_bytes, 0, 0.5));
	a.runs();
	a.res.found({}, { 0, 1 });
	const Give &g = a.giver.asks(Holding::run);
	const int32_t M = (int32_t)g.most().to_make, S = (int32_t)g.most().stored;
	CHECK(M >= 3 && M <= 25 && S >= 1 && S <= 15, std::format("{} {}", M, S));
	const Name made = handed_name(a.r, 0, 3), next = handed_name(a.r, 0, 4), stored = rows_name(a.r, 0, 0), other = rows_name(a.r, 1, 0);
	const auto kept = [&](int32_t x, const Name &n) {
		const Answer s = a.asks(x, n);
		CHECK(!s.held);
		return s.kept;
	};
	for (int32_t x = 1; x <= M; x++)
		CHECK(kept(x, made));
	CHECK(!kept(M + 1, made) && !kept(M + 2, made) && kept(2, made) && a.kept(Holding::run) == (size_t)M);
	for (int32_t x = 1; x <= S; x++)
		CHECK(a.asks(30 + x, stored).held);
	CHECK(a.asks(30, other).ahead > 0 && a.kept(Holding::run) == (size_t)(M + S));
	CHECK(g.kept(false) == (size_t)M && g.kept(true) == (size_t)S && a.jobs.has(stored) && !a.jobs.has(other));
	CHECK(!a.asks(1, made, Class::step, true).kept);	// (looked for of who holds it: nothing is kept of it)
	a.lane.put(made, encode_handed({ 7 }, std::vector<char>(2 * P, 'p')));
	std::map<int32_t, std::set<Name>> has;
	for (int ticks = 0; ticks < 400 && (ticks == 0 || a.up.wanted_at() != 0); ticks++, a.now += a.times.tick)
		a.goes_on(has);
	for (int32_t x = 1; x <= M; x++)
		CHECK(has[x] == std::set<Name>{ made }, std::to_string(x));
	for (int32_t x = 1; x <= S; x++)
		CHECK(has[30 + x] == std::set<Name>{ stored }, std::to_string(x));
	CHECK(has.size() == (size_t)(M + S) && g.kept(false) == 0 && g.kept(true) == 0);
	CHECK(kept(4, next));
	// it makes it no more: the ask is dropped, and its place with it
	a.self.loaded = false;
	CHECK(!kept(5, next) && a.looks() == std::set<int32_t>{ 4 } && g.kept(false) == 0);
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
	const Give &g = a.giver.asks(Holding::run);
	CHECK(a.asks(1, part).kept && a.asks(1, sum).kept && a.asks(2, part).kept && a.asks(1, stored).held);
	CHECK(g.as_before(1) == (AsBefore{ 2, name_digest(part) ^ name_digest(sum) }) && g.as_before(2) == (AsBefore{ 1, name_digest(part) }) && g.as_before(3) == AsBefore{});
	a.lane.put(part, encode_handed({ 7 }, std::vector<char>(P, 'p')));
	a.looks();
	CHECK(g.as_before(1) == (AsBefore{ 1, name_digest(sum) }) && g.as_before(2) == AsBefore{});
	CHECK(a.asks(1, third).kept && a.asks(2, third).kept && a.kept(Holding::run) == 4);
	const uint64_t kept_for = a.times.asks_kept_for(), tick = a.times.tick;
	a.now += kept_for - tick;
	CHECK(!a.says_as_before(2, AsBefore{ 1, name_digest(sum) }) && !a.says_as_before(2, AsBefore{ 2, name_digest(third) }));
	CHECK(a.says_as_before(1, a.left(1)));
	a.now += 2 * tick;	// node 2's is as old as an ask is kept, and the one for what is stored; node 1's were said since
	a.looks();
	CHECK(a.kept(Holding::run) == 2 && g.as_before(1).count == 2 && g.as_before(2) == AsBefore{} && g.kept(true) == 0, std::to_string(a.kept(Holding::run)));
	a.now += kept_for - 2 * tick;
	a.looks();
	CHECK(a.kept(Holding::run) == 2);
	a.now += 2 * tick;
	a.looks();
	CHECK(a.kept(Holding::run) == 0 && g.as_before(1) == AsBefore{});
}

// What the run makes only when asked for is asked for still by an ask said as before, as by one said by name: the job
// does not go a timeout after the ask came, while its asker says each poll period that its asks are as before; said no
// more, the ask goes, and the job a timeout after it was last said
TEST(giving_makes_on_what_is_said_as_before)
{
	OneGiver a;
	a.runs();
	const Name head = part_name(a.r, 0, head_round, 1);
	const Give &g = a.giver.asks(Holding::run);
	CHECK(a.asks(1, head).kept && a.jobs.has(head));
	const auto goes_on = [&] {
		a.looks();
		a.jobs.expire(a.now, a.ev.timeout, a.verify);
	};
	for (const uint64_t until = a.now + 2 * a.ev.timeout; a.now < until; goes_on()) {
		a.now += a.times.poll;
		CHECK(a.says_as_before(1, a.left(1)));
	}
	CHECK(a.jobs.has(head) && a.kept(Holding::run) == 1 && g.as_before(1) == (AsBefore{ 1, name_digest(head) }));
	a.now += a.times.asks_kept_for() + a.times.tick;
	goes_on();
	CHECK(a.kept(Holding::run) == 0 && g.as_before(1) == AsBefore{} && a.jobs.has(head));
	a.now += a.ev.timeout;
	goes_on();
	CHECK(a.jobs.all().empty());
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
