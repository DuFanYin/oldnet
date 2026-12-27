// A value asked of a node, as the asking side goes about it (Asker::ask_one): for the tests of what becomes of an ask.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/exchange/fetch.h"

namespace fetch_fixture {

using namespace protocol;

// a is asked of x at `at`: as of one that holds the value, or left with it as the one that is `maker` to it. Returns what
// is said to x.
inline std::vector<Ask> ask(Fetch &f, Asked &a, int32_t x, uint64_t at, Maker maker = Maker::no, uint32_t window = 64 * 1024)
{
	f.goes_to(a, x, maker == Maker::no, maker, at);
	return f.asks(a, x, window, {});
}
// a want as this class
inline Want as(Class of, const Name &n)
{
	Want w{ n };
	w.of = of;
	return w;
}

}	// namespace fetch_fixture
