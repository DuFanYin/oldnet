// A moment and a length of time from a number of ns, for tests.
#pragma once
#include <cstdint>

#include "common/time.h"

inline constexpr common::Time at(uint64_t ns) { return common::Time::from_ns(ns); }
inline constexpr common::Duration ns(uint64_t count) { return common::Duration::from_ns(count); }
