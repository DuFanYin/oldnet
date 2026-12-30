// A program's command line, word by word: an option, then the values that it takes.
#pragma once
#include <cstddef>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/parse_number.h"

namespace common {

// A value that is missing or is not what is asked of it throws std::invalid_argument, which names the option.
class Arguments {
public:
	Arguments(int argc, char **argv)
		: words_(argv + 1, argv + argc)
	{
	}
	explicit Arguments(std::vector<std::string> words)
		: words_(std::move(words))
	{
	}

	bool next_option()  // goes on to the next word, an option. False: there is none
	{
		if (next_ == words_.size())
			return false;
		option_ = words_[next_++];
		return true;
	}
	const std::string &option() const { return option_; }
	size_t left() const { return words_.size() - next_; }  // the words after the last one taken

	// The option's next value.
	std::string text()
	{
		if (next_ == words_.size())
			throw std::invalid_argument(std::format("{} wants a value", option_));
		return words_[next_++];
	}
	template <class Number> Number number()  // the whole of it
	{
		const std::string value = text();
		const std::optional<Number> number = parse_number<Number>(value);
		if (!number)
			throw std::invalid_argument(std::format("{} {}: not a number", option_, value));
		return *number;
	}
	std::vector<int> rising_numbers(int least)  // "a,b,..", each larger than the one before
	{
		const std::string value = text();
		const std::optional<std::vector<int>> rising = parse_rising(value, least);
		if (!rising)
			throw std::invalid_argument(
				std::format("{} {}: not rising numbers from {} up", option_, value, least));
		return *rising;
	}

private:
	std::vector<std::string> words_;
	size_t next_ = 0;
	std::string option_;
};

}  // namespace common
