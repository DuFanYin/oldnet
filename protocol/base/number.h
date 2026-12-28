// Parsing of the numbers in settings, options, profiles, plans and faults.
#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace protocol {

// nullopt unless the whole text is one finite number: "12x" and "" are not.
template <class Number> std::optional<Number> parse_number(const std::string &text)
{
	Number number{};
	const char *end = text.data() + text.size();
	const std::from_chars_result read = std::from_chars(text.data(), end, number);
	const bool is_number = read.ec == std::errc() && read.ptr == end && std::isfinite((double)number);
	return is_number ? std::optional(number) : std::nullopt;
}

// The numbers of "a,b,..", each at least `min` and larger than the one before. nullopt if the text is not that.
inline std::optional<std::vector<int>> parse_rising(std::string_view text, int min)
{
	std::vector<int> numbers;
	while (!text.empty()) {
		const size_t comma = std::min(text.find(','), text.size());
		const std::optional<int> number = parse_number<int>(std::string(text.substr(0, comma)));
		if (!number || *number < min || (!numbers.empty() && *number <= numbers.back()))
			return std::nullopt;
		numbers.push_back(*number);
		text.remove_prefix(std::min(comma + 1, text.size()));
	}
	return numbers;
}

}  // namespace protocol
