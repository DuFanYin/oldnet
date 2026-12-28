// The kinds of device that a run's nodes are besides the nominal one, as each --kind gives them:
// NAME:NODES:WHAT=VALUE[,WHAT=VALUE..], the nodes as 0-3,21. They are read here alone, for the simulation (simulate)
// and for a run of real nodes (experiments.run, by model-info --kinds), and here is refused what no run could go by. A
// kind is as the nominal device in all that it does not say.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <format>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "device/spec.h"

namespace device {

// What an option says of a device: its memory, MiB, and its bandwidth, GB/s; its storage's MB/s, ms an access and GB,
// each of which may be 0 (no limit, no wait, not said). The last says how many times slower the CPU, the memory and the
// core all are. Only an emulated node's plan can say that, of the host that the node runs on, so it sets nothing here.
struct DeviceOption {
	std::string_view name;
	bool may_be_zero;
	void (*set)(DeviceSpec &, double);
};
inline constexpr DeviceOption device_options[] = {
	{ "mem-mb", false, [](DeviceSpec &spec, double value) { spec.memory_bytes = (uint64_t)(value * 1048576); } },
	{ "mem-gbs", false, [](DeviceSpec &spec, double value) { spec.memory_gbs = value; } },
	{ "storage-mbs", true, [](DeviceSpec &spec, double value) { spec.storage.rate_mbs = value; } },
	{ "storage-ms", true, [](DeviceSpec &spec, double value) { spec.storage.latency_ms = value; } },
	{ "storage-gb", true, [](DeviceSpec &spec, double value) { spec.storage.size_gb = value; } },
	{ "slow", false, nullptr },
};

// The option of that name (null: there is none).
inline const DeviceOption *find_device_option(std::string_view name)
{
	const auto found = std::ranges::find(device_options, name, &DeviceOption::name);
	return found == std::end(device_options) ? nullptr : found;
}

// What is wrong with an option's value (empty: nothing).
inline std::string value_refusal(const DeviceOption &option, double value)
{
	if ((value > 0 && value < 1e9) || (value == 0 && option.may_be_zero))
		return "";
	return std::format("{}: {}", option.name, option.may_be_zero ? "0 or more" : "more than 0");
}

// A --kind.
struct KindOption {
	std::string given, name;
	std::vector<int> nodes;                                        // which are of it, ascending
	std::vector<std::pair<const DeviceOption *, double>> options;  // what it has other than the nominal device
};

// Reads one --kind of a run of N nodes, a part of it in each function. may_be_slow: the kind may be said to be slow.
// Throws a std::invalid_argument that says what is wrong, after the --kind as it was given.
class KindOptionReader {
public:
	KindOptionReader(const std::string &given, int N, bool may_be_slow)
		: given_(given),
		  N_(N),
		  may_be_slow_(may_be_slow)
	{
	}
	KindOption read() const
	{
		const std::string_view text = given_;
		const size_t name_end = text.find(':');
		const size_t nodes_end = name_end == text.npos ? text.npos : text.find(':', name_end + 1);
		if (nodes_end == text.npos)
			refuse_form();
		return { given_, given_.substr(0, name_end),
			read_nodes(text.substr(name_end + 1, nodes_end - name_end - 1)),
			read_options(text.substr(nodes_end + 1)) };
	}
	[[noreturn]] void refuse(const std::string &why) const
	{
		throw std::invalid_argument(std::format("{}: {}", given_, why));
	}

private:
	[[noreturn]] void refuse_form() const { refuse("NAME:NODES:WHAT=VALUE[,WHAT=VALUE..]"); }

	template <class Number> Number read_number(std::string_view text) const
	{
		Number number{};
		const char *const end = text.data() + text.size();
		if (const auto [read_to, error] = std::from_chars(text.data(), end, number);
			error != std::errc() || read_to != end)
			refuse_form();
		return number;
	}
	// The items of a list with commas between. An empty list has one, which is empty.
	static std::vector<std::string_view> split_list(std::string_view list)
	{
		std::vector<std::string_view> items;
		for (size_t start = 0; start <= list.size();) {
			const size_t comma = std::min(list.find(',', start), list.size());
			items.push_back(list.substr(start, comma - start));
			start = comma + 1;
		}
		return items;
	}

	std::vector<int> read_nodes(std::string_view text) const
	{
		std::vector<int> nodes;
		for (const std::string_view range : split_list(text)) {
			const size_t dash = std::min(range.find('-'), range.size());
			const int first = read_number<int>(range.substr(0, dash));
			const int last = dash < range.size() ? read_number<int>(range.substr(dash + 1)) : first;
			if (last < first)
				refuse_form();
			if (last >= N_)
				refuse(std::format("nodes 0 to {}", N_ - 1));
			for (int node = first; node <= last; node++)
				nodes.push_back(node);
		}
		std::ranges::sort(nodes);
		nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
		return nodes;
	}

	std::vector<std::pair<const DeviceOption *, double>> read_options(std::string_view text) const
	{
		std::vector<std::pair<const DeviceOption *, double>> options;
		for (const std::string_view item : split_list(text)) {
			const size_t equals = item.find('=');
			if (equals == item.npos)
				refuse_form();
			const std::string_view name = item.substr(0, equals);
			const double value = read_number<double>(item.substr(equals + 1));
			const DeviceOption *option = find_device_option(name);
			if (!option || !is_allowed(*option))
				refuse(std::format("{}: not one of {}", name, option_names()));
			if (std::ranges::contains(options, option, &std::pair<const DeviceOption *, double>::first))
				refuse(std::format("{}: said twice", name));
			if (const std::string why = value_refusal(*option, value); !why.empty())
				refuse(why);
			options.push_back({ option, value });
		}
		return options;
	}
	bool is_allowed(const DeviceOption &option) const { return option.set || may_be_slow_; }
	std::string option_names() const
	{
		std::string names;
		for (const DeviceOption &option : device_options)
			if (is_allowed(option))
				names += std::format("{}{}", names.empty() ? "" : ", ", option.name);
		return names;
	}

	const std::string &given_;
	const int N_;
	const bool may_be_slow_;
};

// Whether a kind may have the name: one word that begins with a letter, and not the nominal device's.
inline bool is_kind_name(std::string_view name)
{
	const auto is_letter = [](char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z'); };
	const auto is_of_a_word = [&](char c) {
		return is_letter(c) || ('0' <= c && c <= '9') || c == '_' || c == '-';
	};
	return !name.empty() && is_letter(name[0]) && std::ranges::all_of(name, is_of_a_word) && name != "nominal";
}

// The kinds that these --kind options give a run of N nodes. Each has a name of its own, and no node is of two. Throws
// as KindOptionReader does.
inline std::vector<KindOption> parse_kinds(const std::vector<std::string> &given, int N, bool may_be_slow)
{
	std::vector<KindOption> kinds;
	std::map<int, std::string> name_by_node;
	for (const std::string &text : given) {
		const KindOptionReader reader(text, N, may_be_slow);
		KindOption kind = reader.read();
		if (!is_kind_name(kind.name) || std::ranges::contains(kinds, kind.name, &KindOption::name))
			reader.refuse("a name of its own, one word (nominal is the device's every other node is)");
		for (const int node : kind.nodes)
			if (const auto [named, is_first] = name_by_node.emplace(node, kind.name); !is_first)
				reader.refuse(std::format("node {} is of {} already", node, named->second));
		kinds.push_back(std::move(kind));
	}
	return kinds;
}

}  // namespace device
