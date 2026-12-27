// Tests of the asks kept for others (protocol/exchange/give.h): so many of each kind at most, each kind in a room of
// its own; what an asker left for what is to be made, as it says it all at once; an ask said again.
#include <cstdint>
#include <utility>
#include <vector>

#include "protocol/exchange/give.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const RequestId r1{ 9, 1 };

}	// namespace

// Of five asks for what is to be made it keeps three, and one of those said again is kept as it was; of three for what
// is in the storage, two. Neither kind keeps the other out. One goes: there is room for one more of its kind alone
TEST(give_keeps_so_many_of_each_kind)
{
	Give g(Give::Most{ 2, 3 });
	const Name part = part_name(r1, 0, 0, 3), stored = handed_name(r1, 0, 1), other = handed_name(r1, 0, 2);
	const auto keeps = [&](int32_t x, const Name &n, bool in_storage) { return g.keep(n, x, { 0, 0 }, 100, Class::step, in_storage) != nullptr; };
	CHECK(keeps(1, part, false) && keeps(2, part, false) && keeps(3, part, false) && !keeps(4, part, false) && !keeps(5, part, false));
	CHECK(keeps(2, part, false) && g.kept[false] == 3);
	CHECK(keeps(6, stored, true) && keeps(7, stored, true) && !keeps(8, other, true) && g.kept[true] == 2 && g.kept[false] == 3);
	g.settle(part, [](int32_t from, const Awaited &) { return from == 1; });
	CHECK(g.kept[false] == 2 && !keeps(8, other, true) && keeps(4, part, false) && !keeps(5, part, false));
}

// What an asker left for what is to be made: so many, of the xor of their names' digests; what it left for what is in
// the storage is not of them
TEST(give_says_what_an_asker_left)
{
	Give g(Give::Most{ 2, 4 });
	const Name part = part_name(r1, 0, 0, 3), sum = sum_name(r1, 0, 0, 3), stored = handed_name(r1, 0, 1);
	g.keep(part, 1, { 0, 0 }, 100, Class::step, false);
	g.keep(sum, 1, { 0, 0 }, 100, Class::step, false);
	g.keep(part, 2, { 0, 0 }, 100, Class::step, false);
	g.keep(stored, 1, { 0, 0 }, 100, Class::step, true);
	CHECK(g.as_before(1) == (AsBefore{ 2, name_digest(part) ^ name_digest(sum) }) && g.as_before(2) == (AsBefore{ 1, name_digest(part) }) && g.as_before(3) == AsBefore{});
	g.settle(part, [](int32_t from, const Awaited &) { return from == 1; });
	CHECK(g.as_before(1) == (AsBefore{ 1, name_digest(sum) }) && g.as_before(2) == (AsBefore{ 1, name_digest(part) }) && g.left.size() == 2);
}

// The runs of pieces an asker asks for in one datagram stand beside each other; said again later, they take the place
// of those before, and the ask is of the class said last. One for what was in the storage and is to be made now
// changes rooms. No ask kept came before the time kept
TEST(give_keeps_what_was_said_last)
{
	Give g(Give::Most{ 1, 1 });
	const Name n = handed_name(r1, 0, 1);
	g.kept_since.looked(no_time);
	const auto since = [](uint64_t t) {
		Earliest e;
		e.looked(t);
		return e;
	};
	const Awaited *w = g.keep(n, 1, { 0, 10 }, 300, Class::step, true);
	CHECK(w && g.keep(n, 1, { 20, 5 }, 300, Class::step, true) == w && w->runs.size() == 2 && w->at == 300 && g.kept_since == since(300));
	CHECK(g.keep(n, 1, { 0, 4 }, 400, Class::bulk, true) == w && w->runs.size() == 1 && w->runs[0].len == 4 && w->at == 400 && w->of == Class::bulk);
	CHECK(g.kept[true] == 1 && g.kept[false] == 0 && g.as_before(1) == AsBefore{} && g.kept_since == since(300));
	CHECK(g.keep(n, 1, { 0, 4 }, 200, Class::step, false) == w && !w->stored && g.kept[true] == 0 && g.kept[false] == 1);
	CHECK(g.as_before(1) == (AsBefore{ 1, name_digest(n) }) && g.kept_since == since(200));
}

// The asks kept are looked at name by name, asker by asker: one said to go is kept no more, and a name with none left is
// none. All of them are looked at when what the holding will have is other than they were last looked at by, or when
// the earliest may have waited as long as an ask is kept; with nothing done, the first name of which one would go is
// said. What an asker wants no more of goes, each said first
TEST(give_looks_at_the_asks_it_keeps)
{
	Give g(Give::Most{ 4, 4 });
	const Name part = part_name(r1, 0, 0, 3), sum = sum_name(r1, 0, 0, 3), stored = handed_name(r1, 0, 1);
	g.keep(part, 1, { 0, 8 }, 100, Class::step, false);
	g.keep(part, 2, { 0, 8 }, 200, Class::step, false);
	g.keep(sum, 1, { 0, 8 }, 300, Class::step, false);
	g.keep(stored, 3, { 0, 8 }, 400, Class::bulk, true);
	const Give::WillHave will{ 1, true, true, LaneRecord{}, 0, 0 };
	const Give &has = g;
	CHECK(has.all_due(will, 450, 1000));	// (never looked at by this)
	std::vector<std::pair<Name, int32_t>> seen;
	g.settle_all(will, [&](const Name &n) { return [&](int32_t from, const Awaited &w) { seen.emplace_back(n, from); return w.at == 200; }; });
	CHECK(seen.size() == 4);	// (each asker of each name, once)
	CHECK(g.awaited.at(part).size() == 1 && g.kept[false] == 2 && g.as_before(2) == AsBefore{});
	CHECK(!has.all_due(will, 450, 1000) && has.all_due(will, 1101, 1000));	// (the earliest left came at 100)
	Give::WillHave other = will;
	other.loaded = false;
	CHECK(has.all_due(other, 450, 1000));
	// the first that would go, nothing done
	const Name *first = has.first_to_go([&](const Name &) { return [](int32_t, const Awaited &w) { return w.stored; }; });
	CHECK(first && *first == stored && g.kept[true] == 1);
	CHECK(!has.first_to_go([&](const Name &) { return [](int32_t, const Awaited &) { return false; }; }));
	// one name's: its last asker gone, the name is
	g.settle(part, [](int32_t, const Awaited &) { return true; });
	CHECK(!g.awaited.count(part) && g.kept[false] == 1);
	// what node 1 wants no more of: said first, then gone
	std::vector<Name> gone;
	g.drop(1, [&](const Name &n) { return n == sum; }, [&](const Name &n) { gone.push_back(n); });
	CHECK(gone == std::vector<Name>{ sum } && !g.awaited.count(sum) && g.kept[false] == 0 && g.awaited.count(stored) && g.kept[true] == 1);
}
