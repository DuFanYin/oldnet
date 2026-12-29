// The kinds of device that a run's nodes are of besides the nominal one, as each --kind gives them:
// NAME:NODES:WHAT=VALUE[,WHAT=VALUE..], the nodes as 0-3,21. The simulation (simulate) and the runs of real nodes
// (device-info --kinds) read them here. A kind is as the nominal device in all that it does not say.
#pragma once
#include <expected>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "device/spec.h"

namespace device {

// What an option says of a device: its memory, MiB, and its bandwidth, GB/s; its storage's MB/s, ms an access and GB,
// each of which may be 0 (no limit, no wait, not said). "slow" says how many times slower the CPU, the memory and the
// core all are. Only an emulated node's plan can say that, so it sets nothing here.
struct DeviceOption {
	std::string_view name;
	bool may_be_zero;
	void (*set)(DeviceSpec &, double);
};
// Null: there is none.
const DeviceOption *find_device_option(std::string_view name);
// Whether a device can have the value.
[[nodiscard]] std::expected<void, std::string> check_value(const DeviceOption &option, double value);

// A --kind.
struct KindOption {
	std::string given, name;
	std::vector<int> nodes;                                        // ascending, each once
	std::vector<std::pair<const DeviceOption *, double>> options;  // what it has other than the nominal device
};

// Whether a run's --kind may have the option "slow".
enum class SlowOption { refused, allowed };
// The kinds that these --kind options give a run of N nodes. Each has a name of its own, and no node is of two.
// Throws a std::invalid_argument that says what is wrong, after the --kind as it was given.
[[nodiscard]] std::vector<KindOption> parse_kinds(const std::vector<std::string> &given, int N, SlowOption slow);

}  // namespace device
