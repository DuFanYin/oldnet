// device-info: the devices that a run's nodes stand for, for the programs in Python. It knows no model and no protocol.
//
//   device-info --device <name> [--host-ghz G] [--no-core]
//        A device's lines of a run's plan (device/device_lines.h). --host-ghz is the clock that the run's host cores
//        hold (default: the one that the core's costs were measured at). --no-core leaves the core uncharged.
//   device-info --kinds <N> [<kind>]..
//        The kinds of device said of a run of N nodes (device/kinds.h), checked, a line each: its name, its nodes with
//        commas between, then the name and the value of each thing it has other than the nominal device.
//
// Exit status: 1 on an error.
#include <algorithm>
#include <format>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/parse_number.h"
#include "device/device_lines.h"
#include "device/kinds.h"
#include "device/spec.h"

using namespace device;

namespace {

[[noreturn]] void usage()
{
	throw std::invalid_argument("usage: device-info --device <name> [--host-ghz G] [--no-core]\n"
				    "       device-info --kinds <N> [NAME:NODES:WHAT=VALUE,..]..");
}

void print_device(const std::string &name, const std::vector<std::string> &options)
{
	DeviceLinesOptions lines_options;
	for (size_t i = 0; i < options.size(); i++) {
		if (options[i] == "--host-ghz" && i + 1 < options.size()) {
			lines_options.host_ghz = common::parse_number<double>(options[++i]).value_or(0);
			if (!(lines_options.host_ghz > 0))
				usage();
		} else if (options[i] == "--no-core")
			lines_options.is_core_charged = false;
		else
			usage();
	}
	const DeviceFacts *facts = find_device(name);
	if (!facts) {
		std::string names;
		for (const DeviceFacts &known : devices)
			names += std::format("{}{}", names.empty() ? "" : ", ", known.name);
		throw std::invalid_argument(std::format("--device {}: one of {}", name, names));
	}
	for (const std::string &line : device_lines(*facts, lines_options))
		std::println("{}", line);
}

void print_kinds(int node_count, const std::vector<std::string> &given)
{
	for (const KindOption &kind : parse_kinds(given, node_count, SlowOption::allowed)) {
		std::string line = kind.name + " ";
		for (size_t i = 0; i < kind.nodes.size(); i++)
			line += std::format("{}{}", i ? "," : "", kind.nodes[i]);
		for (const auto &[option, value] : kind.options)
			line += std::format(" {} {}", option->name, value);
		std::println("{}", line);
	}
}

}  // namespace

int main(int argc, char **argv)
try {
	const std::string mode = argc > 2 ? argv[1] : "";
	const std::vector<std::string> rest(argv + std::min(argc, 3), argv + argc);
	if (mode == "--device")
		print_device(argv[2], rest);
	else if (mode == "--kinds") {
		const std::optional<int> node_count = common::parse_number<int>(argv[2]);
		if (!node_count)
			usage();
		print_kinds(*node_count, rest);
	} else
		usage();
	return 0;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
