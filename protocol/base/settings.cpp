#include "protocol/base/settings.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <map>
#include <optional>
#include <variant>

#include "common/parse_number.h"
#include "protocol/base/allreduce_load.h"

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
		{ "one_way_delay_ms", &Settings::one_way_delay_ms },
		{ "max_jitter_ms", &Settings::max_jitter_ms },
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
		{ "snapshot_every", &Settings::snapshot_every },
	};
	const std::optional<double> number = common::parse_number<double>(value);
	const auto found = fields.find(name);
	if (!number || found == fields.end())
		return false;
	if (const auto *real = std::get_if<double Settings::*>(&found->second)) {
		settings.*(*real) = *number;
		return true;
	}
	if (*number != std::floor(*number) || std::abs(*number) > INT_MAX)
		return false;
	settings.*std::get<int Settings::*>(found->second) = static_cast<int>(*number);
	return true;
}

void set_from_network(Settings &settings, const device::NetworkSpec &network)
{
	settings.one_way_delay_ms = network.one_way_delay_ms();
	settings.max_jitter_ms = network.one_way_delay_ms() - network.delay_ms;
	settings.up_mbit = network.up_mbit;
	settings.down_mbit = network.down_mbit;
}

// ---- the three parts the protocol keeps

GroupConfig make_group_config(const Settings &settings, const ModelShape &model)
{
	return GroupConfig{
		.n_ctx = settings.n_ctx,
		.range_bytes = static_cast<uint64_t>(settings.range_kb) * 1024,
		.max_requesters = settings.max_requesters,
		.link = {
			.one_way_delay = Duration::from_ms(settings.one_way_delay_ms),
			.up_mbit = settings.up_mbit,
			.loss = settings.loss,
			.down_mbit = settings.down_mbit,
			.max_jitter = Duration::from_ms(settings.max_jitter_ms),
		},
		// A slice is asked for before it is produced, so slices need kept asks.
		.allreduce_slices = settings.allreduce_slices != 0 && settings.kept_asks != 0,
		.compute_threads = settings.compute_threads,
		.model = model,
		.snapshot_every = std::max(0, settings.snapshot_every),
	};
}

Optimizations make_optimizations(const Settings &settings)
{
	return Optimizations{ .kept_asks = settings.kept_asks != 0, .parity = settings.parity != 0 };
}

Timing make_timing(const Settings &settings)
{
	return Timing{
		.tick_interval = Duration::from_ms(settings.tick_ms),
		.refresh_interval = Duration::from_ms(settings.refresh_interval_ms),
		.failure_timeout = Duration::from_ms(settings.failure_timeout_ms),
		.gossip_interval = Duration::from_ms(settings.gossip_interval_ms),
	};
}

double retry_interval_ms(const Settings &settings)
{
	return common::ns_to_ms(make_timing(settings).retry_interval(make_group_config(settings, {}).link).ns());
}

// (An interval of a whole number of ticks is that many, whatever the division rounds to.)
double ticks_until_asked_again(const Settings &settings)
{
	return std::ceil(retry_interval_ms(settings) / settings.tick_ms - 1e-9);
}

Duration step_uplink_time(const Settings &settings, int P, const GroupConfig &group_config)
{
	return Duration::from_ns(static_cast<uint64_t>(
		max_step_uplink_bytes(P, group_config, settings.chunk_len) * 8e3 / group_config.link.up_mbit));
}

// How long the largest datagram that every path carries occupies the uplink.
static Duration full_datagram_time(const Timing &timing, const Link &link)
{
	return timing.transmit_time(link, static_cast<size_t>(device::min_mtu - device::ip_udp_header_bytes));
}

Duration Timing::min_answer_comparison_gap(const Link &link, Priority priority, Duration step_uplink_time) const
{
	const Duration wait_behind_step = priority == Priority::step ? Duration{} : step_uplink_time;
	return tick_interval + full_datagram_time(*this, link) + wait_behind_step;
}

Duration Timing::max_read_through_error(const Link &link) const
{
	return link.max_jitter + 2 * max_wakeup_delay + full_datagram_time(*this, link) + Duration::from_ms(1);
}

uint32_t Timing::window_bytes(const Link &link) const
{
	const double uplink_kb_per_s = link.up_mbit * 1e3 / 8;
	const double round_trip_ms = 2 * link.one_way_delay_ms();
	const double window_kb = 2 * uplink_kb_per_s * round_trip_ms / 1e3;  // two round trips
	constexpr int step_kib = 64;                                         // the window is rounded up to these
	return static_cast<uint32_t>(std::max(step_kib, step_kib * static_cast<int>(std::ceil(window_kb / step_kib)))) *
		1024;
}

uint32_t Timing::max_parity_group(const Link &link) const
{
	if (link.loss <= 0)
		return max_parity_count;
	const double piece_time = static_cast<double>(full_datagram_time(*this, link).ns());
	const double retry_time = static_cast<double>((retry_interval(link) + 2 * link.one_way_delay).ns());
	const double piece_count = std::sqrt(2 * piece_time / (link.loss * link.loss * retry_time));
	return static_cast<uint32_t>(std::clamp(piece_count, 1.0, static_cast<double>(max_parity_count)));
}

// ---- what a step puts on an uplink

AllreduceLoad step_allreduce_load(
	int P, const GroupConfig &group_config, const AllreduceBytes &per_token, int tokens, SummedBy summed_by)
{
	const AllreduceBytes bytes = per_token.of_tokens(tokens);
	const size_t own = bytes.own;
	const size_t whole = own + bytes.added;
	if (whole == 0)
		return {};
	const Link &link = group_config.link;
	const bool in_slices = group_config.allreduce_slices &&
		is_slicing_sooner(link.up_mbit, link.one_way_delay_ms(), P, whole, own, summed_by);
	const Exchange exchange = in_slices ? Exchange::in_slices : Exchange::whole;
	return allreduce_load(P, whole, exchange, own, summed_by);
}

double step_uplink_bytes(int P, const GroupConfig &group_config, int32_t stage, int tokens)
{
	const ModelShape::StageShape &stage_shape = group_config.model.stages[stage];
	double uplink_bytes = 0;
	for (const AllreduceBytes &per_token : stage_shape.allreduces)
		uplink_bytes +=
			step_allreduce_load(P, group_config, per_token, tokens, SummedBy::own_stage).uplink_bytes;
	uplink_bytes +=
		step_allreduce_load(P, group_config, stage_shape.handoff, tokens, SummedBy::next_stage).uplink_bytes;
	if (stage_shape.output_bytes_per_token == 0)
		return uplink_bytes;
	const int other_stages = group_config.model.stages.size() - 1;
	const bool is_last_stage = stage == other_stages;
	if (is_last_stage) {
		const double head_input_bytes = wire_bytes(stage_shape.output_bytes_per_token);
		return uplink_bytes + other_stages * head_input_bytes;
	}
	return uplink_bytes + wire_bytes(stage_shape.output_bytes_per_token * static_cast<size_t>(tokens));
}

double max_step_uplink_bytes(int P, const GroupConfig &group_config, int tokens)
{
	double max_bytes = 0;
	for (int32_t stage = 0; stage < group_config.model.stages.size(); stage++)
		max_bytes = std::max(max_bytes, step_uplink_bytes(P, group_config, stage, tokens));
	return max_bytes;
}

uint64_t max_step_value_bytes(const ModelShape &model, int tokens)
{
	uint64_t bytes_per_token = 0;
	for (const ModelShape::StageShape &stage_shape : model.stages) {
		bytes_per_token = std::max(bytes_per_token, stage_shape.output_bytes_per_token);
		bytes_per_token = std::max(bytes_per_token, stage_shape.handoff.own + stage_shape.handoff.added);
		for (const AllreduceBytes &allreduce : stage_shape.allreduces)
			bytes_per_token = std::max(bytes_per_token, allreduce.own + allreduce.added);
	}
	constexpr uint64_t token_bytes = sizeof(int32_t);  // a stage output starts with the tokens and their number
	return token_bytes + (token_bytes + bytes_per_token) * static_cast<uint64_t>(tokens);
}

}  // namespace protocol
