// Tests of what an owner reads of its storage for others (protocol/exchange/reads.h): so many bytes at once of each class,
// however many are asked for, the first asked first; each held while there is something of it to give and a while after,
// and no longer.
#include <algorithm>
#include <cstdint>
#include <format>
#include <memory>
#include <vector>

#include "protocol/exchange/reads.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const RequestId r1{ 9, 1 };
constexpr size_t longest = 10000;	// the bytes of the longest value read
constexpr uint64_t kept = 100;	// how long a value is held after the last of it left

Name value(int32_t k) { return handed_name(r1, 0, k); }
Name range(int32_t k) { return weights_name(1, k); }

Reads::Bytes bytes(size_t n) { return std::make_shared<const std::vector<char>>(n, 'a'); }

// what it puts to the storage now
struct Asked {
	std::vector<Name> names;
	void of(Reads &r)
	{
		names.clear();
		r.begin([&](const Name &n, Class, uint64_t) {
			names.push_back(n);
			return true;
		});
	}
};

}	// namespace

// Two of the longest values of a class at once, however many are asked for: the third once one of them went (at once, for
// it was given to no one); in the order they were first asked for, asked for again or not. One no one says it asks for
// still is not read, and takes no other's place
TEST(reads_two_of_the_longest_at_once_the_first_asked_first)
{
	Reads r(longest);
	Asked reads;
	for (int32_t k : { 5, 3, 9, 1 })
		r.ask(value(k), Class::step, 10);
	r.ask(value(3), Class::step, 50);
	reads.of(r);
	CHECK(reads.names == (std::vector<Name>{ value(5), value(3) }));
	reads.of(r);
	CHECK(reads.names.empty());
	r.came(value(5), bytes(longest), 60);
	reads.of(r);
	CHECK(reads.names.empty());
	r.let_go(60, kept, 0);
	std::vector<Name> looked;
	r.begin([&](const Name &n, Class, uint64_t asked) {
		looked.push_back(n);
		return n != value(9) && asked == 10;
	});
	CHECK(looked == (std::vector<Name>{ value(9), value(1) }));
	r.failed(value(1));	// it could not be read: asked for again, it is read again
	r.ask(value(1), Class::step, 70);
	reads.of(r);
	CHECK(reads.names == (std::vector<Name>{ value(1) }) && !r.held(value(1)));
}

// Of shorter values as many as take the room of two of the longest, though each is held a while after it left: a hundred
// asked for, each read as soon as there is room for one more, be it as long as any. They never take more than that room,
// and once those held go the others are read
TEST(reads_short_values_as_many_as_take_the_room)
{
	Reads r(longest);
	for (int32_t k = 0; k < 100; k++)
		r.ask(value(k), Class::bulk, 10);
	const size_t size = 800, room = 2 * (longest + value_held);
	std::vector<Name> all;
	uint64_t most = 0;
	const auto reads_all = [&](uint64_t now) {
		for (Asked reads;;) {
			reads.of(r);
			if (reads.names.empty())
				break;
			CHECK(reads.names.size() <= 2);
			for (const Name &n : reads.names) {
				r.came(n, bytes(size), now);
				r.gave(n, now);
				all.push_back(n);
			}
			most = std::max(most, r.bytes());
		}
	};
	reads_all(20);
	const size_t first = all.size();
	CHECK(first > 8 && first * (size + value_held) <= room && (first + 1) * (size + value_held) + longest > room - longest, std::format("{} at once", first));
	for (uint64_t now = 20 + kept + 1; all.size() < 100 && now < 100 * kept; now += kept + 1) {
		r.let_go(now, kept, 0);
		reads_all(now);
	}
	CHECK(all.size() == 100 && all.front() == value(0) && all.back() == value(99) && most <= room);
}

// What is only one more copy has a place of its own, for one of the longest, and is read when no other waits to be; asked
// for as of a class before since, it waits with that one's, at the end
TEST(reads_one_more_copy_when_no_other_waits)
{
	Reads r(longest);
	Asked reads;
	r.ask(range(7), Class::spare, 10);
	r.ask(range(8), Class::spare, 10);
	reads.of(r);
	CHECK(reads.names == (std::vector<Name>{ range(7) }));
	for (int32_t k : { 1, 2, 3 })
		r.ask(range(k), Class::bulk, 10);
	r.ask(range(8), Class::bulk, 20);
	reads.of(r);
	CHECK(reads.names == (std::vector<Name>{ range(1), range(2) }));
	r.ask(range(9), Class::spare, 20);
	r.came(range(7), bytes(longest), 30);
	r.let_go(30, kept, 0);
	reads.of(r);
	CHECK(reads.names.empty());	// (two wait to be read before it)
	for (int32_t k : { 1, 2 })
		r.came(range(k), bytes(longest), 40);
	r.let_go(40, kept, 0);
	reads.of(r);
	CHECK(reads.names == (std::vector<Name>{ range(3), range(8), range(9) }));
}

// Each class has a room of its own: what fills one keeps nothing of another from being read
TEST(reads_of_each_class_apart)
{
	Reads r(longest);
	Asked reads;
	for (int32_t k = 0; k < 4; k++)
		r.ask(range(k), Class::bulk, 10);
	reads.of(r);
	CHECK(reads.names.size() == 2);
	for (int32_t k = 0; k < 3; k++)
		r.ask(value(k), Class::step, 20);
	reads.of(r);
	CHECK(reads.names == (std::vector<Name>{ value(0), value(1) }));
}

// Values longer than the longest (checkpoints) one at a time
TEST(reads_one_at_a_time)
{
	Reads r(longest, 1);
	Asked reads;
	r.ask(range(0), Class::bulk, 0);
	r.ask(range(1), Class::bulk, 0);
	reads.of(r);
	CHECK(reads.names == (std::vector<Name>{ range(0) }));
	r.came(range(0), bytes(5 * longest), 10);
	r.gave(range(0), 10);
	reads.of(r);
	CHECK(reads.names.empty());
	r.let_go(10 + kept + 1, kept, 0);
	reads.of(r);
	CHECK(reads.names == (std::vector<Name>{ range(1) }));
}

// A value read is held while pieces of it wait for the link up (they share its bytes), and so long after they were last
// found waiting, or a piece of it was last given: what was lost of it is given again with nothing read. Then it goes, at
// the next look, looked for so often and no more
TEST(reads_are_held_a_while_after_the_last_piece_left)
{
	Reads r(longest);
	Asked reads;
	r.ask(range(0), Class::bulk, 0);
	reads.of(r);
	r.came(range(0), bytes(100), 10);
	CHECK(r.take_came() == (std::vector<Name>{ range(0) }) && r.take_came().empty() && r.bytes() == 100);
	{
		const Reads::Bytes waits = r.held(range(0));
		r.gave(range(0), 20);
		r.let_go(1000, kept, 0);
		CHECK(r.held(range(0)) != nullptr);
	}
	r.let_go(1000 + kept, kept, 0);
	CHECK(r.held(range(0)) != nullptr);
	r.gave(range(0), 1050);	// (asked for again)
	r.let_go(1050 + kept, kept, 0);
	CHECK(r.held(range(0)) != nullptr);
	r.let_go(1051 + kept, kept, 0);
	CHECK(!r.held(range(0)) && r.bytes() == 0);
	// looked at every 25: what a look found waiting may have left just after
	r.ask(range(0), Class::bulk, 2000);
	reads.of(r);
	CHECK(reads.names.size() == 1);
	r.came(range(0), bytes(100), 2000);
	r.gave(range(0), 2000);
	r.let_go(2000 + kept + 25, kept, 25);
	CHECK(r.held(range(0)) != nullptr);
	r.let_go(2000 + kept + 49, kept, 25);	// (looked at less than 25 ago)
	CHECK(r.held(range(0)) != nullptr);
	r.let_go(2000 + kept + 50, kept, 25);
	CHECK(!r.held(range(0)));
}
