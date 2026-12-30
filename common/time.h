// A moment on a device's clock and a length of time, as two types: a moment and a length give a moment, two moments
// are a length apart, and neither is a bare number.
#pragma once
#include <compare>
#include <cstdint>

#include "common/numbers.h"

namespace common {

// A length of time, in ns.
class Duration {
public:
	constexpr Duration() = default;
	static constexpr Duration from_ns(uint64_t ns) { return Duration(ns); }
	static constexpr Duration from_ms(double ms) { return Duration(ms_to_ns(ms)); }  // cut to a whole ns
	static constexpr Duration from_s(double s) { return Duration(s_to_ns(s)); }
	constexpr uint64_t ns() const { return ns_; }
	constexpr auto operator<=>(const Duration &) const = default;
	constexpr Duration operator+(Duration other) const { return Duration(ns_ + other.ns_); }
	constexpr Duration operator-(Duration other) const { return Duration(ns_ - other.ns_); }
	constexpr Duration &operator+=(Duration other) { return *this = *this + other; }
	friend constexpr Duration operator*(uint64_t count, Duration each) { return Duration(count * each.ns_); }

private:
	explicit constexpr Duration(uint64_t ns)
		: ns_(ns)
	{
	}
	uint64_t ns_ = 0;
};

// A moment on one device's clock, in ns since the clock began. no_time, the clock's beginning, also stands for a
// moment that there is none of, in the two cases where the beginning is what it should count as:
// - when something last happened, and it has not: it is before every moment at which something did, and the time
//   since it is all the time the clock has run;
// - until when something lasts, and it does not: every moment is past it.
// Where none means anything else (no moment to wake at, the earliest of an empty set), the moment is a
// std::optional<Time> or has a flag beside it.
class Time {
public:
	constexpr Time() = default;  // no_time
	static constexpr Time from_ns(uint64_t ns) { return Time(ns); }
	static constexpr Time from_ms(double ms) { return Time(ms_to_ns(ms)); }
	static constexpr Time from_s(double s) { return Time(s_to_ns(s)); }
	constexpr uint64_t ns() const { return ns_; }
	constexpr bool is_set() const { return ns_ != 0; }
	constexpr auto operator<=>(const Time &) const = default;
	constexpr Time operator+(Duration length) const { return Time(ns_ + length.ns()); }
	constexpr Time operator-(Duration length) const { return Time(ns_ - length.ns()); }
	constexpr Duration operator-(Time earlier) const { return Duration::from_ns(ns_ - earlier.ns_); }
	constexpr Time &operator+=(Duration length) { return *this = *this + length; }

private:
	explicit constexpr Time(uint64_t ns)
		: ns_(ns)
	{
	}
	uint64_t ns_ = 0;
};
inline constexpr Time no_time{};

}  // namespace common
