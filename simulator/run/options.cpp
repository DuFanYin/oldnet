// The protocol's settings are given by name, as in a plan file: --set name=value. No option here repeats one of them.
#include <cmath>
#include <cstdio>
#include <format>
#include <optional>
#include <print>
#include <stdexcept>
#include <string_view>

#include "device/kinds.h"
#include "protocol/base/number.h"
#include "simulator/run/options.h"

using namespace device;
using namespace protocol;

namespace simulator {

void use_small_layout(SimulateOptions &options, int n_gen)
{
	options.G = 3;
	options.P = 3;
	options.replication = 2;
	options.extra_nodes = 4;
	options.shards_per_node = 3;
	options.n_gen = n_gen;
}

SimulateOptions small_layout(int n_gen)
{
	SimulateOptions options;
	use_small_layout(options, n_gen);
	return options;
}

// ---- the options, by name

namespace {

struct FlagOption {
	std::string_view name;
	bool SimulateOptions::*flag;
};
constexpr FlagOption flag_options[] = {
	{ "--one-requester", &SimulateOptions::one_requester },
	{ "--verbose", &SimulateOptions::verbose },
	{ "--moments", &SimulateOptions::moments },
	{ "--account", &SimulateOptions::account },
	{ "--roster-convergence", &SimulateOptions::roster_convergence },
	{ "--liveness-ages", &SimulateOptions::liveness_ages },
	{ "--twice", &SimulateOptions::is_run_twice },
	{ "--suite", &SimulateOptions::suite },
	{ "--each", &SimulateOptions::prints_long_pauses },
	{ "--hard", &SimulateOptions::has_harsh_conditions },
	{ "--long", &SimulateOptions::is_longer_run },
	{ "--prefill", &SimulateOptions::has_long_prompt },
	{ "--chunks", &SimulateOptions::has_long_chunks },
};

struct TextOption {
	std::string_view name;
	std::string SimulateOptions::*text;
};
constexpr TextOption text_options[] = {
	{ "--events", &SimulateOptions::events },
	{ "--pace", &SimulateOptions::pace },
};

struct NumberOption {
	std::string_view name;
	void (*set)(SimulateOptions &options, double value);
};
constexpr NumberOption integer_options[] = {
	// a fraction is refused
	// the layout and the requests
	{ "--stages", [](SimulateOptions &options, double value) { options.G = (int)value; } },
	{ "--shards-per-stage", [](SimulateOptions &options, double value) { options.P = (int)value; } },
	{ "--replication", [](SimulateOptions &options, double value) { options.replication = (int)value; } },
	{ "--extra-nodes", [](SimulateOptions &options, double value) { options.extra_nodes = (int)value; } },
	{ "--shards-per-node", [](SimulateOptions &options, double value) { options.shards_per_node = (int)value; } },
	{ "--requests", [](SimulateOptions &options, double value) { options.requests = (int)value; } },
	{ "--n-gen", [](SimulateOptions &options, double value) { options.n_gen = (int)value; } },
	{ "--prompt", [](SimulateOptions &options, double value) { options.prompt = (int)value; } },
	// the compute side
	{ "--allreduces",
		[](SimulateOptions &options, double value) { options.config.model.allreduce_count = (int)value; } },
	{ "--own-bytes",
		[](SimulateOptions &options, double value) {
	options.config.model.own_bytes_per_token = (size_t)value;
} },
	{ "--slow", [](SimulateOptions &options, double value) { options.slow_nodes.push_back((int)value); } },
	// the run
	{ "--seed", [](SimulateOptions &options, double value) { options.seed = (uint64_t)value; } },
	{ "--other-seed", [](SimulateOptions &options, double value) { options.other_seed = (uint64_t)value; } },
	{ "--random", [](SimulateOptions &options, double value) { options.random = (int)value; } },
	{ "--first", [](SimulateOptions &options, double value) { options.first_seed = (int)value; } },
};
constexpr NumberOption number_options[] = {
	// the requests
	{ "--start", [](SimulateOptions &options, double value) { options.first_start_s = value; } },
	{ "--stagger", [](SimulateOptions &options, double value) { options.gap_after_done_s = value; } },
	{ "--every", [](SimulateOptions &options, double value) { options.gap_after_start_s = value; } },
	// the network
	{ "--loss", [](SimulateOptions &options, double value) { options.network.loss = value; } },
	{ "--burst-ms", [](SimulateOptions &options, double value) { options.network.burst_ms = value; } },
	{ "--jitter-ms", [](SimulateOptions &options, double value) { options.network.jitter_ms = value; } },
	{ "--delay-ms", [](SimulateOptions &options, double value) { options.network.delay_ms = value; } },
	{ "--dup", [](SimulateOptions &options, double value) { options.network.duplicate_probability = value; } },
	{ "--late", [](SimulateOptions &options, double value) { options.network.late_probability = value; } },
	{ "--late-s", [](SimulateOptions &options, double value) { options.network.max_late_s = value; } },
	{ "--up-mbit", [](SimulateOptions &options, double value) { options.network.up_mbit = value; } },
	{ "--down-mbit", [](SimulateOptions &options, double value) { options.network.down_mbit = value; } },
	// the compute side
	{ "--step-ms", [](SimulateOptions &options, double value) { options.config.model.step_ms = value; } },
	{ "--shard-mb", [](SimulateOptions &options, double value) { options.config.model.shard_mb = value; } },
	{ "--cb-ms",
		[](SimulateOptions &options, double value) { options.config.model.max_callback_delay_ms = value; } },
	{ "--late-cb",
		[](SimulateOptions &options, double value) {
	options.config.bugs.dropped_step_answer_probability = value;
} },
	// the run
	{ "--seconds", [](SimulateOptions &options, double value) { options.time_limit_s = value; } },
	{ "--protocol-cost", [](SimulateOptions &options, double value) { options.protocol_cost = value; } },
};

template <class Option, size_t count> const Option *find_option(const Option (&options)[count], std::string_view name)
{
	const Option *found =
		std::find_if(options, options + count, [&](const Option &option) { return option.name == name; });
	return found != options + count ? found : nullptr;
}

// ---- the arguments

struct Refused {
	std::string reason;
};

class Arguments {
public:
	explicit Arguments(const std::vector<std::string> &all)
		: all_(all)
	{
	}

	size_t left() const { return all_.size() - next_; }
	const std::string &take() { return all_[next_++]; }  // only if left() > 0
	std::string take_if_any() { return left() > 0 ? take() : ""; }
	const std::string &take_value_of(const std::string &option)
	{
		if (left() == 0)
			throw Refused{ std::format("{} wants a value", option) };
		return take();
	}
	double take_number_of(const std::string &option)
	{
		const std::string &text = take_value_of(option);
		const std::optional<double> number = protocol::parse_number<double>(text);
		if (!number)
			throw Refused{ std::format("{} {}: not a number", option, text) };
		return *number;
	}
	double take_integer_of(const std::string &option)
	{
		const double number = take_number_of(option);
		if (number != std::floor(number))
			throw Refused{ std::format("{} {:g}: not a whole number", option, number) };
		return number;
	}

private:
	const std::vector<std::string> &all_;
	size_t next_ = 0;
};

void take_setting(SimulateOptions &options, const std::string &text)
{
	const size_t equals = text.find('=');
	if (equals == std::string::npos ||
		!set_setting(options.settings, text.substr(0, equals), text.substr(equals + 1)))
		throw Refused{ std::format(
			"--set {}: not a setting=value of Settings (protocol/base/settings.h)", text) };
	options.given.insert("set " + text.substr(0, equals));
}

void take_model_profile(SimulateOptions &options, const std::string &file)
{
	try {
		read_model_profile(options.config.model, file);
	} catch (const std::invalid_argument &error) {
		throw Refused{ error.what() };
	}
}

void take_model_data(SimulateOptions &options, const std::string &file)
{
	try {
		options.model_data = std::make_shared<const planning::ModelData>(planning::read_model_data(file));
	} catch (const std::invalid_argument &error) {
		throw Refused{ std::format("--model-data: {}", error.what()) };
	}
}

// The device's one core (CoreCosts). What a message costs it is part of the model.
void take_core(SimulateOptions &options, const std::string &text)
{
	unsigned long long in, out, instruction_ps;
	int end = -1;
	const int read = sscanf(text.c_str(), "%llu,%llu,%llu%n", &in, &out, &instruction_ps, &end);
	if (read != 3 || end != (int)text.size())
		throw Refused{ std::format("--core {}: not in,out,instruction_ps (ns, ns, ps), 0 or more", text) };
	options.device.core = { in, out, instruction_ps };
}

// An option of the nodes' device, by its own name (device/kinds.h). The times a run is given are those of the nominal
// device, and memory speed only compares other kinds with it. So it cannot be set for all nodes alike.
void take_device_option(SimulateOptions &options, const DeviceOption &device, const std::string &option, double value)
{
	if (device.name == "mem-gbs")
		throw Refused{ std::format(
			"{}: of some of the nodes, by --kind NAME:NODES:mem-gbs=X: of every node alike it changes nothing",
			option) };
	if (const std::string why = value_refusal(device, value); !why.empty())
		throw Refused{ std::format("{}: {}", option, why) };
	device.set(options.device, value);
}

void take_account_node(SimulateOptions &options, const std::string &option, Arguments &arguments)
{
	options.account_node = (int)arguments.take_integer_of(option);
	options.account_from = arguments.take_number_of(option);
	options.account_to = arguments.take_number_of(option);
}

const DeviceOption *settable_device_option(const std::string &option)
{
	const DeviceOption *device = option.starts_with("--") ? find_device_option(option.substr(2)) : nullptr;
	return device && device->set ? device : nullptr;
}

// Applies one option, taking its values from the arguments that follow. False: there is no such option.
bool take(SimulateOptions &options, const std::string &option, Arguments &arguments)
{
	if (const FlagOption *flag = find_option(flag_options, option))
		options.*flag->flag = true;
	else if (const TextOption *text = find_option(text_options, option))
		options.*text->text = arguments.take_value_of(option);
	else if (const NumberOption *integer = find_option(integer_options, option))
		integer->set(options, arguments.take_integer_of(option));
	else if (const NumberOption *number = find_option(number_options, option))
		number->set(options, arguments.take_number_of(option));
	else if (const DeviceOption *device = settable_device_option(option))
		take_device_option(options, *device, option, arguments.take_number_of(option));
	else if (option == "--set")
		take_setting(options, arguments.take_if_any());
	else if (option == "--profile")
		take_model_profile(options, arguments.take_value_of(option));
	else if (option == "--model-data")
		take_model_data(options, arguments.take_value_of(option));
	else if (option == "--kind")
		options.kinds.push_back(arguments.take_value_of(option));
	else if (option == "--core")
		take_core(options, arguments.take_if_any());
	else if (option == "--cold")
		options.config.model.is_first_load_free = false;
	else if (option == "--only")
		options.only = arguments.take_if_any();
	else if (option == "--fault" && arguments.left() >= 1)
		options.faults.push_back(arguments.take());
	else if (option == "--account-node" && arguments.left() >= 3)
		take_account_node(options, option, arguments);
	else
		return false;
	return true;
}

}  // namespace

bool parse(SimulateOptions &options, const std::vector<std::string> &args)
{
	options.args.insert(options.args.end(), args.begin(), args.end());
	try {
		Arguments arguments(args);
		while (arguments.left() > 0) {
			const std::string &option = arguments.take();
			if (option.starts_with("--"))
				options.given.insert(option.substr(2));
			if (!take(options, option, arguments))
				throw Refused{ std::format("unknown option {}", option) };
		}
		if (!options.events.empty() && (options.suite || options.random > 1))
			throw Refused{ "--events is of one run: not of --suite or --random with more than one" };
	} catch (const Refused &refused) {
		std::println(stderr, "{}", refused.reason);
		return false;
	}
	return true;
}

// ---- the options as text: most of them only if they differ from the defaults

static std::string describe_requests(const SimulateOptions &options)
{
	if (options.requests <= 1)
		return "";
	std::string text = std::format(" requests {}", options.requests);
	if (options.one_requester)
		text += " of one requester";
	if (options.gap_after_start_s >= 0)
		text += std::format(" every {:g}", options.gap_after_start_s);
	return text;
}

static std::string describe_network(const NetworkConfig &network_config)
{
	const NetworkConfig usual;
	std::string text = std::format(" loss {:g}", network_config.loss);
	if (network_config.burst_ms > 0)
		text += std::format(" burst-ms {:g}", network_config.burst_ms);
	text += std::format(" jitter-ms {:g} dup {:g} late {:g}", network_config.jitter_ms,
		network_config.duplicate_probability, network_config.late_probability);
	if (network_config.delay_ms != usual.delay_ms || network_config.up_mbit != usual.up_mbit ||
		network_config.down_mbit != usual.down_mbit)
		text += std::format(" delay-ms {:g} up-mbit {:g} down-mbit {:g}", network_config.delay_ms,
			network_config.up_mbit, network_config.down_mbit);
	return text;
}

static std::string describe_device(const DeviceSpec &device)
{
	const DeviceSpec usual = SimulateOptions{}.device;
	std::string text;
	if (device.memory_bytes > 0)
		text += std::format(" mem-mb {}", (int)(device.memory_bytes / 1048576));
	if (device.storage.rate_mbs != usual.storage.rate_mbs)
		text += " storage-mbs " + std::to_string(device.storage.rate_mbs);
	if (device.storage.latency_ms != usual.storage.latency_ms)
		text += " storage-ms " + std::to_string(device.storage.latency_ms);
	if (device.storage.size_gb != usual.storage.size_gb)
		text += " storage-gb " + std::to_string(device.storage.size_gb);
	const CoreCosts &core = device.core;
	if (core.datagram_in_ns != usual.core.datagram_in_ns || core.datagram_out_ns != usual.core.datagram_out_ns ||
		core.instruction_ps != usual.core.instruction_ps)
		text += std::format(" core {},{},{}", core.datagram_in_ns, core.datagram_out_ns, core.instruction_ps);
	return text;
}

std::string describe(const SimulateOptions &options)
{
	std::string text = std::format("{}x{} replication {} extra-nodes {} shards-per-node {}, n-gen {}", options.G,
		options.P, options.replication, options.extra_nodes, options.shards_per_node, options.n_gen);
	text += describe_requests(options);
	text += "," + describe_network(options.network);
	text += std::format(", cb-ms {:g} late-cb {:g}", options.config.model.max_callback_delay_ms,
		options.config.bugs.dropped_step_answer_probability);
	text += describe_device(options.device);
	for (const std::string &kind : options.kinds)
		text += " kind " + kind;
	return text;
}

}  // namespace simulator
