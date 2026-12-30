#include "experiments/arguments.h"

#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>

#include "common/parse_number.h"

namespace experiments {

template <class Number> Number to_number(const std::string &text, const std::string &what, Number least)
{
	const std::optional<Number> number = common::parse_number<Number>(text);
	if (!number || *number < least)
		throw std::invalid_argument(std::format("{}: \"{}\" is no number from {} up", what, text, least));
	return *number;
}
template int to_number(const std::string &text, const std::string &what, int least);
template uint64_t to_number(const std::string &text, const std::string &what, uint64_t least);
template double to_number(const std::string &text, const std::string &what, double least);

}  // namespace experiments
