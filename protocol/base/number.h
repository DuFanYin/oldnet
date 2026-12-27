// Parsing of the numbers in settings, options, profiles and faults.
#pragma once
#include <charconv>
#include <cmath>
#include <optional>
#include <string>
#include <system_error>

namespace protocol {

// The number written in `text`. nullopt unless the whole text is one finite number: "12x" and "" are not.
template <class Number> std::optional<Number> parse_number(const std::string &text)
{
	Number number{};
	const char *end = text.data() + text.size();
	const std::from_chars_result read = std::from_chars(text.data(), end, number);
	const bool is_number = read.ec == std::errc() && read.ptr == end && std::isfinite((double)number);
	return is_number ? std::optional(number) : std::nullopt;
}

}  // namespace protocol
