// A moment and a length of time from a number of seconds or milliseconds, for the simulator's tests.
#pragma once
#include "common/numbers.h"
#include "common/time.h"

namespace simulator {

constexpr common::Duration seconds(double count) { return common::Duration::from_ns(common::s_to_ns(count)); }
constexpr common::Duration milliseconds(double count) { return common::Duration::from_ns(common::ms_to_ns(count)); }
constexpr common::Time at_s(double s) { return common::Time{} + seconds(s); }
constexpr common::Time at_ms(double ms) { return common::Time{} + milliseconds(ms); }

}  // namespace simulator
