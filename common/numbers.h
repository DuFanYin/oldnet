// A number as another type of number, where the code has to say so.
//   narrow<To>(number)   a whole number as a type that may be too small for it: it must fit (expect.h). For what goes
//                        into a field of a fixed width, and for a count that is known to be small.
//   ratio(a, b)          the quotient of two whole numbers, as a floating number
//   ns_to_s(ns), ns_to_ms(ns)   a time in nanoseconds as seconds, as milliseconds
// A conversion that loses nothing by its types needs neither; one that is meant to lose something (a floating number
// cut to a whole one, the low bits of a hash) is a static_cast where it stands. How many entries a std::vector has is
// narrow<int>(x.size()) where an int is made of it, and std::ssize(x) where it is only compared with a signed number.
#pragma once
#include <concepts>
#include <source_location>
#include <utility>

#include "common/expect.h"

namespace common {

template <std::integral To, std::integral From>
constexpr To narrow(From number, const std::source_location &where = std::source_location::current())
{
	expect(std::in_range<To>(number), where);
	return static_cast<To>(number);
}

template <std::integral Numerator, std::integral Denominator>
constexpr double ratio(Numerator numerator, Denominator denominator)
{
	return static_cast<double>(numerator) / static_cast<double>(denominator);
}

constexpr double ns_to_s(std::integral auto ns) { return ratio(ns, 1'000'000'000); }
constexpr double ns_to_ms(std::integral auto ns) { return ratio(ns, 1'000'000); }

}  // namespace common
