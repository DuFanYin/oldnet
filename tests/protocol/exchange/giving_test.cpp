// Tests of what is done with what others ask of an owner (protocol/exchange/giving.h): the asks it keeps are so many at
// most, of what is in its storage and of what it is to make each, whoever and however many ask, and every asker has its
// value in the end; what is said of an ask, by what is next to leave.
#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/exchange/giving.h"
#include "protocol/exchange/reads.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Net : NodeNetwork {
	void send(int, std::vector<char> &&) override {}
	void log(const std::string &) override {}
};

const RequestId r1{ 9, 1 };
constexpr uint32_t P = piece_bytes;

// what a storage holds, read as it is asked for (its pieces of so many bytes), and what the owner makes
struct Giver : Owner {
	Giver(const Give::Most &most, size_t longest) : Owner(most), reads(longest) {}
	Reads reads;
	std::map<Name, size_t> in_storage;	// how long each is
	std::set<Name> to_make, on_demand;	// (on_demand: of those, made only when asked for)
	std::map<Name, Values::Bytes> made;
	std::vector<Name> read;		// what it put to its storage, not come yet
	void say_wants(const Sources &, const std::vector<int32_t> &) override {}
	bool takes(const Name &) const override { return false; }
	void put(const Name &, std::vector<char> &&) override {}
	Reading reading() const override { return {}; }
	bool holds(const Name &n) const override { return made.count(n) > 0 || reads.held(n); }
	Values::Bytes to_give(const Name &n, Class of) const override
	{
		const auto it = made.find(n);
		return it != made.end() ? it->second : reads.held(n, of);
	}
	void gave(const Name &n, Class of, uint64_t now) override { reads.gave(n, of, now); }
	bool stores(const Name &n) const override { return in_storage.count(n) > 0; }
	bool will_have(const Name &n) const override { return stores(n) || to_make.count(n) > 0; }
	bool makes_on_demand(const Name &n) const override { return on_demand.count(n) > 0; }
	bool read_for(const Name &n, Class of, uint64_t now) override
	{
		if (stores(n))
			reads.ask(n, of, now);
		return stores(n);
	}
};

// the owner's node, 0 of fifty: what it is asked, and what leaves its link up
struct OneOwner {
	const Switches switches;
	const Timing times;
	const Link link;
	Evidence ev;
	Net net;
	Uplink up;
	Giver o;
	uint64_t now = s_ns(1);
	explicit OneOwner(const Give::Most &most, size_t longest = 100 * P) : ev(times, link, 50), up(times, link, false, longest), o(most, longest) {}
	Giving giving() { return Giving{ 0, switches, times, true, ev, up, net, now }; }
	Answer asks(int32_t x, const Name &n, Class of = Class::step) { return giving().answer(o, Ask{ n, 0, 0, false, of }, x); }
	// what was to be read is, what is held is given, and what the link takes by the next tick leaves: whom each piece of
	// went to
	void goes_on(std::map<int32_t, std::set<Name>> &has)
	{
		for (const Name &n : std::exchange(o.read, {}))
			o.reads.came(n, std::make_shared<const std::vector<char>>(o.in_storage.at(n), 'a'), now);
		giving().kept(o, o.reads.take_came());
		for (uint64_t at = now; at != 0 && at < now + times.tick; at = up.wanted_at())	// (called as its link asks, until the next tick)
			up.drain(
				at, [](int32_t) { return false; },
				[&](int32_t to, const Piece &p) {
					up.sent(p.bytes.size(), at);
					has[to].insert(p.name);
				});
		o.reads.next(now, times, link, [&](const Name &n, Class) {
			o.read.push_back(n);
			return true;
		});
	}
	size_t kept() const
	{
		size_t k = 0;
		for (const auto &[n, by] : o.out.awaited)
			k += by.size();
		return k;
	}
};

}	// namespace

// Twenty nodes ask for four values each of those in its storage, and it keeps eight asks at most: every one is told the
// value is there, those it does not keep how much waits before it, and that never as being read, so that they go elsewhere
// if they do not come nearer. Each says its ask again, and has every value in the end
TEST(giving_keeps_so_many_asks_and_every_asker_is_given)
{
	const Give::Most most{ 8, 3 };
	OneOwner a(most);
	std::vector<Name> names;
	for (int32_t k = 0; k < 10; k++) {
		names.push_back(handed_name(r1, 0, k));
		a.o.in_storage[names.back()] = 3 * P;
	}
	std::map<int32_t, std::set<Name>> wants, has;
	for (int32_t x = 1; x <= 20; x++)
		for (int32_t k = 0; k < 4; k++)
			wants[x].insert(names[(size_t)((x + 3 * k) % 10)]);
	size_t kept_most = 0, turned_away = 0;
	int rounds = 0;
	for (; rounds < 200 && has != wants; rounds++) {
		for (const auto &[x, ns] : wants)
			for (const Name &n : ns)
				if (!has[x].count(n)) {
					const size_t before = a.kept();
					const Answer s = a.asks(x, n);
					CHECK(s.held && !s.kept);
					const auto by = a.o.out.awaited.find(n);
					if (!a.o.to_give(n, Class::step) && (by == a.o.out.awaited.end() || !by->second.count(x))) {
						turned_away++;
						CHECK(before == most.stored && !s.reading && s.ahead > 0);
					}
					kept_most = std::max(kept_most, a.kept());
				}
		for (uint64_t until = a.now + a.times.ask_again(a.link); a.now < until; a.now += a.times.tick)
			a.goes_on(has);
	}
	CHECK(has == wants, std::format("after {} rounds", rounds));
	CHECK(kept_most == most.stored && turned_away > 20 && a.o.out.kept[true] == a.kept(), std::format("{} kept, {} turned away", kept_most, turned_away));
}

// What it is to make is kept apart: of five asks it keeps three, and says so of those and of no other; they keep none for
// what is in the storage out, nor do those them. One said again is kept as it was. What is asked by one with no place is not
// read for it. Made, the value is given for the asks kept, and there is room again
TEST(giving_says_which_asks_it_keeps)
{
	OneOwner a({ 2, 3 });
	const Name part = part_name(r1, 0, 0, 3), stored = handed_name(r1, 0, 1), other = handed_name(r1, 0, 2);
	a.o.to_make = { part };
	a.o.in_storage = { { stored, P }, { other, P } };
	const auto kept = [&](int32_t x) {
		const Answer s = a.asks(x, part);
		CHECK(!s.held);
		return s.kept;
	};
	CHECK(kept(1) && kept(2) && kept(3) && !kept(4) && !kept(5) && kept(2) && a.kept() == 3);
	CHECK(a.asks(6, stored).held && a.asks(7, stored).held && a.asks(8, other).ahead > 0 && a.kept() == 5);
	CHECK(a.o.out.kept[false] == 3 && a.o.out.kept[true] == 2);
	CHECK(!a.giving().answer(a.o, Ask{ part, 0, 0, true }, 1).kept);	// (looked for of who holds it: nothing is kept of it)
	a.o.made[part] = std::make_shared<const std::vector<char>>(2 * P, 'p');
	std::map<int32_t, std::set<Name>> has;
	a.giving().kept(a.o, { part });
	a.goes_on(has);
	CHECK(has.size() == 3 && has.count(1) && has.count(2) && has.count(3) && a.o.out.kept[false] == 0);
	CHECK(a.o.read == (std::vector<Name>{ stored }));
	a.o.made.clear();
	CHECK(kept(4));
	// it makes it no more: the ask is dropped, and its place with it
	a.o.to_make.clear();
	CHECK(!kept(5) && a.giving().kept(a.o, { request_name(r1) }) == std::set<int32_t>{ 4 } && a.o.out.kept[false] == 0);
}

// What it keeps of an asker's asks for what it is to make: so many, of that digest of their names, as each is kept and
// goes. Said again all at once, as before (Giving::as_before), each is kept on from then for as long as one said by
// name is; another asker's are not, nor is one for what is in the storage
TEST(giving_keeps_on_what_is_said_as_before)
{
	OneOwner a({ 2, 4 });
	const Name part = part_name(r1, 0, 0, 3), sum = sum_name(r1, 0, 0, 3), stored = handed_name(r1, 0, 1);
	a.o.to_make = { part, sum };
	a.o.in_storage = { { stored, P } };
	const Give &g = a.o.out;
	CHECK(a.asks(1, part).kept && a.asks(1, sum).kept && a.asks(2, part).kept && a.asks(1, stored).held);
	CHECK(g.as_before(1) == (AsBefore{ 2, name_digest(part) ^ name_digest(sum) }) && g.as_before(2) == (AsBefore{ 1, name_digest(part) }) && g.as_before(3) == AsBefore{});
	a.o.made[part] = std::make_shared<const std::vector<char>>(P, 'p');
	a.giving().kept(a.o, { part });
	CHECK(g.as_before(1) == (AsBefore{ 1, name_digest(sum) }) && g.as_before(2) == AsBefore{} && g.left.size() == 1);
	a.o.made.clear();
	CHECK(a.asks(1, part).kept && a.asks(2, part).kept && a.kept() == 4);
	const uint64_t kept_for = a.times.asks_kept_for(), tick = a.times.tick;
	a.now += kept_for - tick;
	a.giving().as_before(a.o, 1);
	a.now += 2 * tick;	// node 2's is as old as an ask is kept, and the one for what is stored; node 1's were said since
	a.giving().kept(a.o, {});
	CHECK(a.kept() == 2 && g.as_before(1).count == 2 && g.as_before(2) == AsBefore{} && g.kept[true] == 0, std::to_string(a.kept()));
	a.now += kept_for - 2 * tick;
	a.giving().kept(a.o, {});
	CHECK(a.kept() == 2);
	a.now += 2 * tick;
	a.giving().kept(a.o, {});
	CHECK(a.kept() == 0 && g.left.empty());
}

// What it makes only when asked for is asked for still by an ask said as before, as by one said by name: the job does
// not go a timeout after the ask came, while its asker says each poll period that its asks are as before; said no
// more, the ask goes, and the job a timeout after it was last said
TEST(giving_makes_on_what_is_said_as_before)
{
	OneOwner a({ 2, 4 });
	const Name head = part_name(r1, 0, head_round, 3);
	a.o.to_make = a.o.on_demand = { head };
	Values none;
	const Give &g = a.o.out;
	CHECK(a.asks(1, head).kept && g.jobs.count(head) == 1);
	const auto goes_on = [&] {
		a.giving().kept(a.o, {});
		a.giving().expire(a.o.out, none);
	};
	for (const uint64_t until = a.now + 2 * a.ev.timeout; a.now < until; goes_on()) {
		a.now += a.times.poll;
		a.giving().as_before(a.o, 1);
	}
	CHECK(g.jobs.count(head) == 1 && a.kept() == 1 && g.as_before(1) == (AsBefore{ 1, name_digest(head) }));
	a.now += a.times.asks_kept_for() + a.times.tick;
	goes_on();
	CHECK(a.kept() == 0 && g.left.empty() && g.jobs.count(head) == 1);
	a.now += a.ev.timeout;
	goes_on();
	CHECK(g.jobs.empty());
}

// Of a value in its storage it says that it is read while what is next to leave of the class it is asked for as is still to
// be read, it or one before it; and once that is read, how much is before it. What is read for another class says nothing
// of it: the class is as each asker says, whatever the value's name
TEST(giving_says_it_reads)
{
	OneOwner a({ 10, 0 });
	const Name one = sum_name(r1, 0, 0, 1), two = sum_name(r1, 0, 0, 2), held = handed_name(r1, 0, 5);
	a.o.in_storage = { { one, 100 * P }, { two, P } };
	a.o.made[held] = std::make_shared<const std::vector<char>>(100 * P, 'h');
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

// Two nodes each pull four ranges of a shard of the one that holds them, one after another, a window at a time; two ranges
// are read at once at most, each held a while after it left. The link up is never without something to send from the first
// piece to the last: while a range leaves whole, the one before it goes from memory and the next is read
TEST(giving_reads_the_next_value_while_one_leaves)
{
	const Timing times;
	const uint32_t window = pieces_of(times.window({})) * P, range = 4 * window;
	OneOwner a({ 10, 0 }, range);
	struct Puller {
		std::vector<Name> wants;
		uint32_t got = 0, asked = 0;	// of the first of them
		uint64_t last = 0;		// when it was asked for last, or a piece of it came
	};
	std::map<int32_t, Puller> pullers;
	for (int32_t k = 0; k < 8; k++) {
		const Name n = weights_name(0, k);
		a.o.in_storage[n] = range;
		pullers[1 + k % 2].wants.push_back(n);
	}
	std::vector<std::pair<uint64_t, Name>> reads;	// what is being read, and when it comes: 100 ms after it was to be
	uint64_t began = 0, idle = 0;
	std::vector<int32_t> whole;	// who had a range whole, one after another
	for (const uint64_t until = a.now + s_ns(10); a.now < until && whole.size() < 8; a.now += ms_ns(1)) {
		for (auto &[x, w] : pullers)
			if (!w.wants.empty() && ((w.asked < range && w.got + window / 2 >= w.asked) || a.now - w.last >= a.times.ask_again(a.link))) {
				a.giving().answer(a.o, Ask{ w.wants[0], w.got, window, false, Class::bulk }, x);
				w.asked = std::min(w.got + window, range);
				w.last = a.now;
			}
		while (!reads.empty() && reads[0].first <= a.now) {
			a.o.reads.came(reads[0].second, std::make_shared<const std::vector<char>>(range, 'w'), a.now);
			reads.erase(reads.begin());
		}
		a.giving().kept(a.o, a.o.reads.take_came());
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
		a.o.reads.next(a.now, a.times, a.link, [&](const Name &n, Class) {
			reads.emplace_back(a.now + ms_ns(100), n);
			return true;
		});
	}
	CHECK(whole == (std::vector<int32_t>{ 1, 2, 1, 2, 1, 2, 1, 2 }), std::format("{} whole", whole.size()));
	CHECK(idle <= ms_ns(5), std::format("the link had nothing to send for {} ms", idle / 1000000));
}
