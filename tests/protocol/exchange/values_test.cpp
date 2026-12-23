#include "protocol/exchange/values.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const RequestId r1{ 9, 1 };
std::vector<char> bytes(size_t n, char c) { return std::vector<char>(n, c); }

}	// namespace

// a value comes to be held by the one way in, which says whether it is new; one of its name held before gives way
TEST(values_put)
{
	Values v;
	const Name part = part_name(r1, 1, 3, 5), rows = rows_name(r1, 0, 5);
	CHECK(!v.get(part) && !v.held(part) && v.bytes() == 0);
	CHECK(v.put(part, bytes(8, 'a'), Values::Kept::step) && *v.get(part) == bytes(8, 'a') && v.held(part)->kept == Values::Kept::step);
	CHECK(!v.put(part, bytes(6, 'b'), Values::Kept::step) && *v.get(part) == bytes(6, 'b') && v.that_go().size() == 1);
	// why it is held is the putter's to say: one made for who asked, with when it was asked
	CHECK(v.put(rows, bytes(4, 'c'), Values::Kept::asked, 70) && v.held(rows)->kept == Values::Kept::asked && v.held(rows)->used == 70);
	v.asked(rows, 90);
	v.asked(rows_name(r1, 0, 6), 90);	// (of none held: nothing)
	CHECK(v.held(rows)->used == 90 && v.that_go().size() == 2 && v.bytes() == 10);
	// the request and a token are the run's, whatever the putter says, and are not among those that go
	const Name token = token_name(r1, 7);
	CHECK(v.put(token, bytes(4, 't'), Values::Kept::step) && v.held(token)->kept == Values::Kept::run && *v.get(token) == bytes(4, 't'));
	CHECK(v.that_go().size() == 2 && v.held_as(Values::Kept::run) == 1 && v.held_as(Values::Kept::step) == 1 && v.bytes() == 14);
}

// ... and goes by the one way out, each asked in the order of the names; the run's are not asked: they stay
TEST(values_drop)
{
	Values v;
	v.put(request_name(r1), bytes(3, 'r'), Values::Kept::run);
	v.put(token_name(r1, 4), bytes(4, 't'), Values::Kept::run);
	for (int32_t i = 3; i < 7; i++)
		v.put(handed_name(r1, 0, i), bytes(2, 'h'), Values::Kept::step);
	v.put(rows_name(r1, 0, 4), bytes(5, 'c'), Values::Kept::asked, 10);
	std::vector<Name> seen;
	v.drop([&](const Name &n, const Values::Held &h) {
		seen.push_back(n);
		return h.kept == Values::Kept::step && n.step <= 4;
	});
	CHECK(seen.size() == 5 && std::is_sorted(seen.begin(), seen.end()));
	CHECK(!v.get(handed_name(r1, 0, 3)) && !v.get(handed_name(r1, 0, 4)) && v.get(handed_name(r1, 0, 5)) && v.get(handed_name(r1, 0, 6)));
	CHECK(v.get(request_name(r1)) && v.get(token_name(r1, 4)) && v.get(rows_name(r1, 0, 4)) && v.bytes() == 3 + 4 + 2 * 2 + 5);
	v.drop([](const Name &, const Values::Held &) { return true; });
	CHECK(v.that_go().empty() && v.get(request_name(r1)) && v.get(token_name(r1, 4)) && v.bytes() == 3 + 4);
}
