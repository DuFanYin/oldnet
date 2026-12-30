// A number as another type of number, where the code has to say so.
//   narrow<To>(number)   a whole number as a type that may be too small for it: it must fit (expect.h). For what goes
//                        into a field of a fixed width, and for a count that is known to be small.
//   ratio(a, b)          the quotient of two whole numbers, as a floating number
//   ns_to_s(ns), ns_to_ms(ns)   a time in nanoseconds as seconds, as milliseconds
//   s_to_ns(s), ms_to_ns(ms)    and back, cut to a whole nanosecond
//   mib_to_bytes(mib)    a size in MiB, as options and tables say it, in bytes
//   make_uint64(high, low)   two numbers of 32 bits as one of 64, the first its upper half: a key of the two
// A conversion that loses nothing by its types needs neither; one that is meant to lose something (a floating number
// cut to a whole one, the low bits of a hash) is a static_cast where it stands. How many entries a std::vector has is
// narrow<int>(x.size()) where an int is made of it, and std::ssize(x) where it is only compared with a signed number.
#pragma once
#include <concepts>
#include <cstdint>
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

inline constexpr int64_t ns_per_s = 1'000'000'000;
constexpr double ns_to_s(std::integral auto ns) { return ratio(ns, ns_per_s); }
constexpr double ns_to_ms(std::integral auto ns) { return ratio(ns, 1'000'000); }
constexpr uint64_t s_to_ns(double s) { return static_cast<uint64_t>(s * 1e9); }
constexpr uint64_t ms_to_ns(double ms) { return static_cast<uint64_t>(ms * 1e6); }

constexpr uint64_t mib_to_bytes(double mib) { return static_cast<uint64_t>(mib * (1 << 20)); }

template <std::integral High, std::integral Low>
	requires(sizeof(High) == 4 && sizeof(Low) == 4)
constexpr uint64_t make_uint64(High high, Low low)
{
	return static_cast<uint64_t>(static_cast<uint32_t>(high)) << 32 | static_cast<uint32_t>(low);
}

}  // namespace common
