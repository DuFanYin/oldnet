#include "device/kinds.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <stdexcept>

#include "common/numbers.h"
#include "common/parse_number.h"

namespace device {

namespace {

constexpr DeviceOption device_options[] = {
	{ .name = "mem-mb",
		.may_be_zero = false,
		.set = [](DeviceSpec &spec, double value) { spec.memory_bytes = common::mib_to_bytes(value); } },
	{ .name = "mem-gbs",
		.may_be_zero = false,
		.set = [](DeviceSpec &spec, double value) { spec.memory_gbs = value; } },
	{ .name = "storage-mbs",
		.may_be_zero = true,
		.set = [](DeviceSpec &spec, double value) { spec.storage.rate_mbs = value; } },
	{ .name = "storage-ms",
		.may_be_zero = true,
		.set = [](DeviceSpec &spec, double value) { spec.storage.latency_ms = value; } },
	{ .name = "storage-gb",
		.may_be_zero = true,
		.set = [](DeviceSpec &spec, double value) { spec.storage.size_gb = value; } },
	{ .name = "slow", .may_be_zero = false, .set = nullptr },
};

// An empty list has one item, which is empty.
std::vector<std::string_view> split_list(std::string_view list)
{
	std::vector<std::string_view> items;
	for (size_t start = 0; start <= list.size();) {
		const size_t comma = std::min(list.find(',', start), list.size());
		items.push_back(list.substr(start, comma - start));
		start = comma + 1;
	}
	return items;
}

// One word that begins with a letter, and not the nominal device's name.
bool is_kind_name(std::string_view name)
{
	const auto is_letter = [](char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z'); };
	const auto is_of_a_word = [&](char c) {
		return is_letter(c) || ('0' <= c && c <= '9') || c == '_' || c == '-';
	};
	return !name.empty() && is_letter(name[0]) && std::ranges::all_of(name, is_of_a_word) && name != "nominal";
}

// Reads one --kind of a run of N nodes.
class KindOptionReader {
public:
	KindOptionReader(const std::string &given, int N, SlowOption slow)
		: given_(given),
		  N_(N),
		  slow_(slow)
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
		const std::optional<Number> number = common::parse_number<Number>(text);
		if (!number)
			refuse_form();
		return *number;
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
			if (const std::expected<void, std::string> checked = check_value(*option, value); !checked)
				refuse(checked.error());
			options.emplace_back(option, value);
		}
		return options;
	}
	bool is_allowed(const DeviceOption &option) const { return option.set || slow_ == SlowOption::allowed; }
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
	const SlowOption slow_;
};

}  // namespace

const DeviceOption *find_device_option(std::string_view name)
{
	const auto found = std::ranges::find(device_options, name, &DeviceOption::name);
	return found == std::end(device_options) ? nullptr : found;
}

std::expected<void, std::string> check_value(const DeviceOption &option, double value)
{
	if ((value > 0 && value < 1e9) || (value == 0 && option.may_be_zero))
		return {};
	return std::unexpected(std::format("{}: {}", option.name, option.may_be_zero ? "0 or more" : "more than 0"));
}

std::vector<KindOption> parse_kinds(const std::vector<std::string> &given, int N, SlowOption slow)
{
	std::vector<KindOption> kinds;
	std::map<int, std::string> name_by_node;
	for (const std::string &text : given) {
		const KindOptionReader reader(text, N, slow);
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
