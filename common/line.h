// The lines of a process's output that programs read, and the one place that writes one. A process writes lines, each
// after its time and whose it is:
//
//       12.345 node 3: ready shard=5
//       13.002 node 3: through step=4
//       13.002 node 3: counts steps decode_steps=4 prompt_steps=1
//       20.000 run: off node=3
//       20.100 node 3: request (5,1) still for 2.0 s: ...
//
//   <seconds> <who>: <kind> <name>=<value> <name>=<value> ...
//
// seconds: since the run's origin, to the millisecond. who: "node 3", "requester 20", or "run" (whoever runs the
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

namespace device {

inline constexpr int events_version = 2;

class Line {
public:
	explicit Line(std::string_view kind)
		: s(kind)
	{
	}
	// An event given as its kind and what it carries, each a name with a value of one of several types
	// (protocol::NodeEvent)
	template <class E>
		requires requires(const E &e) {
			e.kind;
			e.values;
		}
	explicit Line(const E &e)
		: s(e.kind)
	{
		for (const auto &[name, value] : e.values)
			std::visit([&](const auto &v) { put(name, v); }, value);
	}

	template <std::integral T> Line &put(std::string_view name, T v)
	{
		begin(name);
		s += std::format("{}", (std::conditional_t<std::signed_integral<T>, int64_t, uint64_t>)v);
		return *this;
	}
	Line &put(std::string_view name, double v)  // to the millisecond, as a time is
	{
		begin(name);
		s += std::format("{:.3f}", v);
		return *this;
	}
	template <std::ranges::range R>
		requires std::integral<std::ranges::range_value_t<R>> &&
		(!std::convertible_to<const R &, std::string_view>)
	Line &put(std::string_view name, const R &list)
	{
		begin(name);
		s += '[';
		bool first = true;
		for (const auto v : list) {
			s += std::format("{}{}", first ? "" : ",", (int64_t)v);
			first = false;
		}
		s += ']';
		return *this;
	}
	Line &put(std::string_view name, std::string_view text)
	{
		begin(name);
		s += '"';
		for (const char c : text)
			if (c == '"' || c == '\\')
				s += { '\\', c };
			else if (c == '\n')
				s += "\\n";
			else
				s += c;
		s += '"';
		return *this;
	}
	// A struct's counts, each named once where the struct is defined: its each() gives every one with its name (its
	// X macro: NODE_COUNTS, ENDPOINT_COUNTS, STEP_COUNTS, GRAPH_STATS); a prefix tells apart two of one kind
	template <class C> Line &add(const C &counts, std::string_view prefix = "")
	{
		counts.each([&](const char *name, uint64_t v) { put(std::string(prefix) + name, v); });
		return *this;
	}
	const std::string &str() const { return s; }

private:
	std::string s;
	void begin(std::string_view name)
	{
		s += ' ';
		s += name;
		s += '=';
	}
};

// a line of a process's output, of any sort, after its time
inline std::string line_at(double seconds, std::string_view line) { return std::format("{:10.3f} {}", seconds, line); }
// ... one of the form above, after its time and whose it is
inline std::string line_at(double seconds, std::string_view who, const Line &l)
{
	return std::format("{:10.3f} {}: {}", seconds, who, l.str());
}

}  // namespace device
