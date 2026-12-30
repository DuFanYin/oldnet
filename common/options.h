// The options of a program's command line: --name value, each once at most.
#pragma once
#include <algorithm>
#include <format>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "common/arguments.h"
#include "common/parse_number.h"

namespace common {

class Options {
public:
	// Throws a std::invalid_argument for a word that is none of `names`, for an option given twice, and for one
	// that no value follows.
	Options(int argc, char **argv, std::initializer_list<std::string_view> names)
	{
		for (Arguments given(argc, argv); given.next_option();) {
			const std::string &name = given.option();
			if (std::ranges::find(names, name) == names.end())
				throw std::invalid_argument(std::format("unknown option {}", name));
			if (!values_.emplace(name, given.text()).second)
				throw std::invalid_argument(std::format("option {} is given twice", name));
		}
	}
	// "": the option was not given.
	std::string text(std::string_view name) const
	{
		const auto value = values_.find(name);
		return value != values_.end() ? value->second : "";
	}
	// `otherwise` if the option was not given. Throws a std::invalid_argument if its value is not wholly a number.
	template <class Number> Number number(std::string_view name, Number otherwise) const
	{
		const auto value = values_.find(name);
		if (value == values_.end())
			return otherwise;
		const std::optional<Number> number = parse_number<Number>(value->second);
		if (!number)
			throw std::invalid_argument(std::format("{} {}: not a number", name, value->second));
		return *number;
	}

private:
	std::map<std::string, std::string, std::less<>> values_;
};

}  // namespace common
