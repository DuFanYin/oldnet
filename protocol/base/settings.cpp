#include "protocol/base/settings.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <map>
#include <optional>
#include <variant>

#include "protocol/base/number.h"

namespace protocol {

// ---- the settings, as a run is given them

bool set_setting(Settings &settings, const std::string &name, const std::string &value)
{
	using Field = std::variant<double Settings::*, int Settings::*>;
	static const std::map<std::string, Field> fields{
		{ "tick_ms", &Settings::tick_ms },
		{ "refresh_interval_ms", &Settings::refresh_interval_ms },
		{ "gossip_interval_ms", &Settings::gossip_interval_ms },
		{ "failure_timeout_ms", &Settings::failure_timeout_ms },
		{ "retry_interval_ms", &Settings::retry_interval_ms },
		{ "jitter_ms", &Settings::jitter_ms },
		{ "up_mbit", &Settings::up_mbit },
		{ "down_mbit", &Settings::down_mbit },
		{ "loss", &Settings::loss },
		{ "chunk_len", &Settings::chunk_len },
		{ "n_ctx", &Settings::n_ctx },
		{ "kept_asks", &Settings::kept_asks },
		{ "allreduce_slices", &Settings::allreduce_slices },
		{ "parity", &Settings::parity },
		{ "max_requesters", &Settings::max_requesters },
		{ "required_writers", &Settings::required_writers },
		{ "range_kb", &Settings::range_kb },
		{ "verify", &Settings::verify },
	};
	const std::optional<double> number = parse_number<double>(value);
	const auto found = fields.find(name);
	if (!number || found == fields.end())
		return false;
	if (const auto *real = std::get_if<double Settings::*>(&found->second)) {
		settings.*(*real) = *number;
		return true;
	}
	if (*number != std::floor(*number) || std::abs(*number) > INT_MAX)
		return false;
	settings.*std::get<int Settings::*>(found->second) = (int)*number;
	return true;
}

void set_from_network(Settings &settings, const device::NetworkSpec &network)
{
	settings.retry_interval_ms = 2 * network.one_way_delay_ms() + settings.tick_ms;
	settings.jitter_ms = network.one_way_delay_ms() - network.delay_ms;
	settings.up_mbit = network.up_mbit;
	settings.down_mbit = network.down_mbit;
}

// ---- the three parts the protocol keeps

GroupConfig make_group_config(const Settings &settings, const ModelShape &model)
{
	return GroupConfig{
		.n_ctx = settings.n_ctx,
		.range_bytes = (uint64_t)settings.range_kb * 1024,
		.max_requesters = settings.max_requesters,
		.link = {
			.one_way_delay_ns = ms_to_ns(one_way_delay_ms(settings)),
			.up_mbit = settings.up_mbit,
			.loss = settings.loss,
			.down_mbit = settings.down_mbit,
			.jitter_ns = ms_to_ns(settings.jitter_ms),
		},
		// A slice is asked for before it is made, so slices need kept asks.
		.allreduce_slices = settings.allreduce_slices != 0 && settings.kept_asks != 0,
		.model = model,
	};
}

OptimizationSwitches make_switches(const Settings &settings)
{
	return OptimizationSwitches{ .kept_asks = settings.kept_asks != 0, .parity = settings.parity != 0 };
}

Timing make_timing(const Settings &settings)
{
	return Timing{
		.tick_interval = ms_to_ns(settings.tick_ms),
		.refresh_interval = ms_to_ns(settings.refresh_interval_ms),
		.failure_timeout = ms_to_ns(settings.failure_timeout_ms),
		.gossip_interval = ms_to_ns(settings.gossip_interval_ms),
	};
}

Timing make_timing(const Settings &settings, int P, const GroupConfig &group_config)
{
	Timing timing = make_timing(settings);
	timing.step_uplink_time = (uint64_t)(max_step_uplink_bytes(P, group_config, settings.chunk_len) * 8e3 /
		group_config.link.up_mbit);
	return timing;
}

// How long the largest datagram that every path carries occupies the uplink, ns.
static uint64_t full_datagram_time(const Timing &timing, const Link &link)
{
	return timing.transmit_time(link, (size_t)(device::min_mtu - device::ip_udp_header_bytes));
}

uint64_t Timing::min_answer_comparison_gap(const Link &link, Priority priority) const
{
	const uint64_t wait_behind_step = priority == Priority::step ? 0 : step_uplink_time;
	return tick_interval + full_datagram_time(*this, link) + wait_behind_step;
}

uint32_t Timing::window_bytes(const Link &link) const
{
	const double uplink_kb_per_s = link.up_mbit * 1e3 / 8;
	const double round_trip_ms = 2 * ((double)link.one_way_delay_ns / 1e6);
	const double window_kb = 2 * uplink_kb_per_s * round_trip_ms / 1e3;  // two round trips
	constexpr int step_kib = 64;                                         // the window is rounded up to these
	return (uint32_t)std::max(step_kib, step_kib * (int)std::ceil(window_kb / step_kib)) * 1024;
}

uint32_t Timing::max_parity_group(const Link &link) const
{
	if (link.loss <= 0)
		return max_parity_count;
	const double piece_time = (double)full_datagram_time(*this, link);
	const double retry_time = (double)(retry_interval(link) + 2 * link.one_way_delay_ns);
	const double piece_count = std::sqrt(2 * piece_time / (link.loss * link.loss * retry_time));
	return (uint32_t)std::clamp(piece_count, 1.0, (double)max_parity_count);
}

// ---- what a step puts on an uplink

bool is_slicing_sooner(const Link &link, int P, size_t whole, size_t own, bool handoff)
{
	return device::allreduce_in_slices(link.up_mbit, (double)link.one_way_delay_ns / 1e6, P, whole, own, handoff);
}

// Of one all-reduce, whole or in slices as it would be exchanged.
static double allreduce_uplink_bytes(
	int P, const GroupConfig &group_config, const AllreduceBytes &per_token, int tokens, bool handoff)
{
	const size_t own = per_token.own * (size_t)tokens;
	const size_t whole = own + per_token.added * (size_t)tokens;
	if (whole == 0)
		return 0;
	const bool in_slices =
		group_config.allreduce_slices && is_slicing_sooner(group_config.link, P, whole, own, handoff);
	return device::allreduce_load(P, whole, in_slices, own, handoff).up;
}

double step_uplink_bytes(int P, const GroupConfig &group_config, int stage, int tokens)
{
	const ModelShape::StageShape &stage_shape = group_config.model.stages[(size_t)stage];
	double uplink_bytes = 0;
	for (const AllreduceBytes &per_token : stage_shape.allreduces)
		uplink_bytes += allreduce_uplink_bytes(P, group_config, per_token, tokens, false);
	uplink_bytes += allreduce_uplink_bytes(P, group_config, stage_shape.handoff, tokens, true);
	if (stage_shape.output_bytes_per_token == 0)
		return uplink_bytes;
	const size_t other_stages = group_config.model.stages.size() - 1;
	const bool is_last_stage = (size_t)stage == other_stages;
	if (is_last_stage) {
		// the head's input, the last token's part of the stage output, goes to a node of each other stage
		const double head_input_bytes = device::wire_bytes(stage_shape.output_bytes_per_token);
		return uplink_bytes + (double)other_stages * head_input_bytes;
	}
	return uplink_bytes + (double)device::wire_bytes(stage_shape.output_bytes_per_token * (size_t)tokens);
}

double max_step_uplink_bytes(int P, const GroupConfig &group_config, int tokens)
{
	double max_bytes = 0;
	for (int stage = 0; stage < (int)group_config.model.stages.size(); stage++)
		max_bytes = std::max(max_bytes, step_uplink_bytes(P, group_config, stage, tokens));
	return max_bytes;
}

}  // namespace protocol
