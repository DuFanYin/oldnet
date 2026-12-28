// The kinds of device a run's nodes are besides the nominal one, as --kind says each:
// NAME:NODES:WHAT=VALUE[,WHAT=VALUE..], the nodes as 0-3,21. Here alone they are read and what no run could go by is
// refused, for the simulation (simulate) and for a run of real nodes (experiments.run, by model-info --kinds). A kind
// is as the nominal device in all it does not say.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <format>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "device/spec.h"

namespace device {

// What an option says of a device: its memory, MiB, and its bandwidth, GB/s; its storage's MB/s, ms an access and GB,
// each of which may be 0 (no limit, no wait, not said). And how many times slower its CPU, its memory and its core all
// are, which only an emulated node's plan can say, of the host it runs on (set: none)
struct DeviceOption {
	std::string_view name;
	bool zero;  // it may be 0
	void (*set)(DeviceSpec &, double);
};
inline constexpr DeviceOption device_options[] = {
	{ "mem-mb", false, [](DeviceSpec &d, double x) { d.memory = (uint64_t)(x * 1048576); } },
	{ "mem-gbs", false, [](DeviceSpec &d, double x) { d.memory_gbs = x; } },
	{ "storage-mbs", true, [](DeviceSpec &d, double x) { d.storage.mbs = x; } },
	{ "storage-ms", true, [](DeviceSpec &d, double x) { d.storage.ms = x; } },
	{ "storage-gb", true, [](DeviceSpec &d, double x) { d.storage.gb = x; } },
	{ "slow", false, nullptr },
};

// the option of that name, or null
inline const DeviceOption *device_option(std::string_view name)
{
	const auto of = std::find_if(std::begin(device_options), std::end(device_options),
		[&](const DeviceOption &o) { return o.name == name; });
	return of == std::end(device_options) ? nullptr : of;
}

// what is wrong with an option's value; "": nothing
inline std::string value_refused(const DeviceOption &o, double x)
{
	if ((x > 0 && x < 1e9) || (x == 0 && o.zero))
		return "";
	return std::format("{}: {}", o.name, o.zero ? "0 or more" : "more than 0");
}

struct KindSaid {
	std::string given, name;
	std::vector<int> nodes;  // which are of it, rising
	std::vector<std::pair<const DeviceOption *, double>> has;
};

// The kinds said, of a run of N nodes; slow: one may be said to be slow. std::invalid_argument, with what is wrong: one
// that is not of that form, a name that is no word or not its own, a node there is not or of two kinds, a value nothing
// has
inline std::vector<KindSaid> kinds_said(const std::vector<std::string> &said, int N, bool slow)
{
	std::vector<KindSaid> kinds;
	std::map<int, std::string> taken;  // by node: its kind's name
	for (const std::string &given : said) {
		const auto refuse = [&](const std::string &why) {
			throw std::invalid_argument(std::format("{}: {}", given, why));
		};
		const auto form = [&] { refuse("NAME:NODES:WHAT=VALUE[,WHAT=VALUE..]"); };
		const auto number = [&](std::string_view s, auto &x) {
			const auto r = std::from_chars(s.data(), s.data() + s.size(), x);
			if (r.ec != std::errc() || r.ptr != s.data() + s.size())
				form();
		};
		const auto each = [](std::string_view list, auto &&item) {  // ... of a list with commas between
			for (size_t i = 0; i <= list.size();) {
				const size_t j = std::min(list.find(',', i), list.size());
				item(list.substr(i, j - i));
				i = j + 1;
			}
		};
		const std::string_view text = given;
		const size_t a = std::min(text.find(':'), text.size()),
			     b = a == text.size() ? a : std::min(text.find(':', a + 1), text.size());
		if (b == text.size())
			form();
		KindSaid k{ given, given.substr(0, a), {}, {} };
		each(text.substr(a + 1, b - a - 1), [&](std::string_view s) {
			const size_t dash = std::min(s.find('-'), s.size());
			int from = 0, to = 0;
			number(s.substr(0, dash), from);
			to = from;
			if (dash < s.size())
				number(s.substr(dash + 1), to);
			if (to < from)
				form();
			if (to >= N)
				refuse(std::format("nodes 0 to {}", N - 1));
			for (int n = from; n <= to; n++)
				k.nodes.push_back(n);
		});
		std::sort(k.nodes.begin(), k.nodes.end());
		k.nodes.erase(std::unique(k.nodes.begin(), k.nodes.end()), k.nodes.end());
		each(text.substr(b + 1), [&](std::string_view s) {
			const size_t eq = std::min(s.find('='), s.size());
			if (eq == s.size())
				form();
			double x = 0;
			number(s.substr(eq + 1), x);
			const DeviceOption *o = device_option(s.substr(0, eq));
			if (!o || (!o->set && !slow)) {
				std::string names;
				for (const DeviceOption &of : device_options)
					if (of.set || slow)
						names += std::format("{}{}", names.empty() ? "" : ", ", of.name);
				refuse(std::format("{}: not one of {}", s.substr(0, eq), names));
			}
			if (std::any_of(k.has.begin(), k.has.end(), [&](const auto &has) { return has.first == o; }))
				refuse(std::format("{}: said twice", o->name));
			if (const std::string why = value_refused(*o, x); !why.empty())
				refuse(why);
			k.has.push_back({ o, x });
		});
		const auto letter = [](char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z'); };
		const auto of_word = [&](char c) {
			return letter(c) || ('0' <= c && c <= '9') || c == '_' || c == '-';
		};
		if (k.name.empty() || !letter(k.name[0]) || !std::all_of(k.name.begin(), k.name.end(), of_word) ||
			k.name == "nominal" || std::any_of(kinds.begin(), kinds.end(), [&](const KindSaid &other) {
			return other.name == k.name;
		}))
			refuse("a name of its own, one word (nominal is the device's every other node is)");
		for (int n : k.nodes)
			if (const auto [of, first] = taken.emplace(n, k.name); !first)
				refuse(std::format("node {} is of {} already", n, of->second));
		kinds.push_back(std::move(k));
	}
	return kinds;
}

}  // namespace device
