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

Arguments::Arguments(int argc, char **argv)
	: words_(argv + 1, argv + argc)
{
}

bool Arguments::next_option()
{
	if (next_ == words_.size())
		return false;
	option_ = words_[next_++];
	return true;
}

std::string Arguments::text()
{
	if (next_ == words_.size())
		throw std::invalid_argument(std::format("{} needs a value", option_));
	return words_[next_++];
}

std::vector<int> Arguments::rising_numbers(int least)
{
	const std::string numbers = text();
	const std::optional<std::vector<int>> rising = common::parse_rising(numbers, least);
	if (!rising)
		throw std::invalid_argument(
			std::format("{}: \"{}\" is no rising numbers from {} up", option_, numbers, least));
	return *rising;
}

}  // namespace experiments
