// The lines of a process's output that programs read, and the one place that writes one. A process writes lines, each
// after its time and whose it is:
//
//       12.345 node 3: ready shard=5
//       13.002 node 3: step_done step=4
//       13.002 node 3: counts steps decode_steps=4 prompt_steps=1
//       20.000 run: off node=3
//       20.100 node 3: request (5,1) still for 2.0 s: ...
//
//   <seconds> <speaker>: <kind> <name>=<value> <name>=<value> ...
//
// seconds: since the run's origin, to the millisecond. speaker: "node 3", "requester 20", or "run" (whoever runs the
// experiment: the simulator's cluster, experiments.run). Two sorts of line have this form, and a program reads these
// and no other:
//
//   an event   something happened at that time. Its kind is one word ("ready"); the names say what it carries.
//   counts     how many so far. Its kind is "counts" and one word more ("counts steps"); every value a whole number.
//
// A kind is one or two words of small letters and underscores; at least one name=value follows, and nothing else. A
// value is written by its type, so that a reader needs to know no kind to read a line:
//
//   a number            5, -1, 2.125
//   a list of numbers   [3,7], [] (no blank in it)
//   a text              "between double quotes, with \" and \\ for those two, \n for a line's end"
//
// Any other line is a sentence for a person, in no form: a program reads none of them.
//
// The events' kinds and names are said where each is written: a node's, which follow from its state, in
// protocol/node/state.h; those of whoever runs a node, a requester or the experiment, in simulator/ and runtime/ (and
// experiments/run/ for a real run). events_version is one more when a kind or a name comes to mean something else.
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

inline constexpr int events_version = 2;

class Line {
public:
	explicit Line(std::string_view kind)
		: text_(kind)
	{
	}
	// An event given as its kind and what it carries, each a name with a value of one of several types
	// (protocol::NodeEvent)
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
		text_ += std::format("{}", (std::conditional_t<std::signed_integral<T>, int64_t, uint64_t>)number);
		return *this;
	}
	Line &put(std::string_view name, double number)  // to the millisecond, as a time is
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
			text_ += std::format("{}{}", is_first ? "" : ",", (int64_t)number);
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
	// A struct's counts, each named once where the struct is defined: its each() gives every one with its name (its
	// X macro: NODE_COUNTS, UDP_NETWORK_COUNTS, STEP_COUNTS, GRAPH_STATS); a prefix tells apart two of one kind
	template <class Counts> Line &add(const Counts &counts, std::string_view prefix = "")
	{
		counts.each([&](const char *name, uint64_t count) { put(std::string(prefix) + name, count); });
		return *this;
	}
	const std::string &str() const { return text_; }

private:
	std::string text_;
	void begin(std::string_view name)
	{
		text_ += ' ';
		text_ += name;
		text_ += '=';
	}
};

// a line of a process's output, of any sort, after its time
inline std::string line_at(double seconds, std::string_view line) { return std::format("{:10.3f} {}", seconds, line); }
// ... one of the form above, after its time and whose it is
inline std::string line_at(double seconds, std::string_view speaker, const Line &line)
{
	return std::format("{:10.3f} {}: {}", seconds, speaker, line.str());
}

}  // namespace common
