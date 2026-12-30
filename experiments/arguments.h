// The numbers that a program of experiments/ is given, on its command line (common/arguments.h) and in the files that
// it reads.
#pragma once
#include <string>

namespace experiments {

// The number that the whole text is, at least `least`: none of these programs takes one below 0. Of int, uint64_t and
// double. Throws std::invalid_argument, which says of `what` that it is not that.
template <class Number> Number to_number(const std::string &text, const std::string &what, Number least = 0);

}  // namespace experiments
