// An item for each value of an enumeration whose values count from 0: found by the value, where a std::array is found
// by a number. count: how many values the enumeration has.
#pragma once
#include <array>
#include <cstddef>
#include <utility>

namespace common {

template <class Enum, class T, size_t count> struct EnumArray {
	std::array<T, count> items{};

	constexpr T &operator[](Enum key) { return items[static_cast<size_t>(std::to_underlying(key))]; }
	constexpr const T &operator[](Enum key) const { return items[static_cast<size_t>(std::to_underlying(key))]; }
	bool operator==(const EnumArray &) const = default;
};

}  // namespace common
