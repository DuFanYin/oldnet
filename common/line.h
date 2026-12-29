// The lines of a process's output that programs read, and the one place in C++ that writes them (common/line.py reads
// them):
//
//       12.345 node 3: ready shard=5
//       13.002 node 3: counts steps decode_steps=4 prompt_steps=1
//       20.000 run: off node=3
//
//   <seconds> <speaker>: <kind> <name>=<value> <name>=<value> ...
//
// seconds: since the run's origin. speaker: "node 3", "requester 20", or "run", whoever runs the experiment. A kind is
// one word for an event, which happened at that time, and "counts" and a word for counts, how many so far, all whole
// numbers. At least one name=value follows, and nothing else. A value is written by its type:
//
//   a number            5, -1, 2.125
//   a list of numbers   [3,7], [] (no blank in it)
//   a text              "between double quotes, with \" and \\ for those two, \n for a line's end"
//
// Any other line is a sentence for a person, and no program reads it.
#pragma once
#include <concepts>
#include <cstdint>
#include <format>
#include <ranges>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

namespace common {

// One more when a kind or a name comes to mean something else. common/line.py has the same number.
inline constexpr int events_version = 2;

class Line {
public:
	explicit Line(std::string_view kind)
		: text_(kind)
	{
	}
	// An event given as its kind and what it carries, each a name with a value of one of several types
	// (protocol::NodeEvent).
	template <class Event>
		requires requires(const Event &event) {
			event.kind;
			event.values;
		}
	explicit Line(const Event &event)
		: text_(event.kind)
	{
		for (const auto &[name, value] : event.values)
			std::visit([&](const auto &typed) { put(name, typed); }, value);
	}

	template <std::integral T> Line &put(std::string_view name, T number)
	{
		begin(name);
		text_ += std::format(
			"{}", static_cast<std::conditional_t<std::signed_integral<T>, int64_t, uint64_t>>(number));
		return *this;
	}
	Line &put(std::string_view name, double number)  // to the third decimal, a time to the ms
	{
		begin(name);
		text_ += std::format("{:.3f}", number);
		return *this;
	}
	template <std::ranges::range List>
		requires std::integral<std::ranges::range_value_t<List>> &&
		(!std::convertible_to<const List &, std::string_view>)
	Line &put(std::string_view name, const List &list)
	{
		begin(name);
		text_ += '[';
		bool is_first = true;
		for (const auto number : list) {
			text_ += std::format("{}{}", is_first ? "" : ",", static_cast<int64_t>(number));
			is_first = false;
		}
		text_ += ']';
		return *this;
	}
	Line &put(std::string_view name, std::string_view text)
	{
		begin(name);
		text_ += '"';
		for (const char c : text)
			if (c == '"' || c == '\\')
				text_ += { '\\', c };
			else if (c == '\n')
				text_ += "\\n";
			else
				text_ += c;
		text_ += '"';
		return *this;
	}
	// A struct's counts, each by its name there: its each() gives them. The prefix tells two structs of one kind
	// apart.
	template <class Counts> Line &add(const Counts &counts, std::string_view prefix = "")
	{
		counts.each([&](const char *name, uint64_t count) { put(std::string(prefix) + name, count); });
		return *this;
	}
	const std::string &str() const { return text_; }

private:
	void begin(std::string_view name)
	{
		text_ += ' ';
		text_ += name;
		text_ += '=';
	}

	std::string text_;
};

// Any line of a process's output.
inline std::string line_at(double seconds, std::string_view line) { return std::format("{:10.3f} {}", seconds, line); }
// A line that programs read.
inline std::string line_at(double seconds, std::string_view speaker, const Line &line)
{
	return std::format("{:10.3f} {}: {}", seconds, speaker, line.str());
}

}  // namespace common
