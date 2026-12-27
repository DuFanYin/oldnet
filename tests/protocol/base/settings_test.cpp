// Tests of the settings (protocol/base/settings.h): setting one by its name, and what is derived from the network.
#include "protocol/base/settings.h"

#include "device/network.h"
#include "protocol/base/allreduce_load.h"
#include "tests/check.h"

using namespace protocol;

TEST(settings_are_set_by_name)
{
	Settings settings;
	CHECK(set_setting(settings, "tick_ms", "5") && settings.tick_ms == 5);
	CHECK(set_setting(settings, "failure_timeout_ms", "1e4") && settings.failure_timeout_ms == 1e4);
	CHECK(set_setting(settings, "chunk_len", "8") && settings.chunk_len == 8);
	CHECK(!set_setting(settings, "chunk_len", "8.5") && !set_setting(settings, "chunk_len", "eight") &&
		settings.chunk_len == 8);
	CHECK(!set_setting(settings, "refresh_interval_ms", "") &&
		!set_setting(settings, "refresh_interval_ms", "5x") && settings.refresh_interval_ms == 1000);
	for (const char *not_finite : { "nan", "inf", "-inf", "1e999" })
		CHECK(!set_setting(settings, "refresh_interval_ms", not_finite) &&
				!set_setting(settings, "chunk_len", not_finite),
			not_finite);
	CHECK(!set_setting(settings, "chunk_len", "1e12") && settings.chunk_len == 8 &&
		settings.refresh_interval_ms == 1000);
	// the network's own parameters are not settings (device::NetworkSpec), nor are names of earlier versions
	CHECK(!set_setting(settings, "datagram_max", "1200"));
	CHECK(!set_setting(settings, "link_up_mbit", "20"));
	CHECK(!set_setting(settings, "relay", "1"));
	CHECK(!set_setting(settings, "no_such", "1"));
	for (const char *name :
		{ "tick_ms", "refresh_interval_ms", "gossip_interval_ms", "failure_timeout_ms", "retry_interval_ms",
			"jitter_ms", "up_mbit", "down_mbit", "loss", "chunk_len", "n_ctx", "kept_asks",
			"allreduce_slices", "parity", "max_requesters", "required_writers", "range_kb", "verify" })
		CHECK(set_setting(settings, name, "3"), name);
	CHECK(settings.gossip_interval_ms == 3 && settings.down_mbit == 3 && settings.required_writers == 3 &&
		settings.verify == 3);
}

// What follows from the network. The retry interval is a round trip at the longest delay plus a tick. The jitter is the
// most by which one datagram's delay exceeds another's. The window is what the uplink sends in two round trips, in
// whole 64 KiB.
TEST(settings_follow_from_the_network)
{
	const auto window_kb = [](const Settings &settings) {
		return make_timing(settings).window_bytes(make_group_config(settings, {}).link) / 1024;
	};
	device::NetworkSpec network;  // 20 Mbit/s up, 20 ms delay, 2 ms jitter
	CHECK(network.one_way_delay_ms() == 24);
	Settings wide_area;
	set_from_network(wide_area, network);
	CHECK(wide_area.retry_interval_ms == 2 * 24 + wide_area.tick_ms && one_way_delay_ms(wide_area) == 24);
	CHECK(wide_area.up_mbit == 20);
	CHECK(wide_area.jitter_ms == 4 && make_group_config(wide_area, {}).link.jitter_ns == ms_to_ns(4));
	CHECK(window_kb(wide_area) == 256);  // 20 Mbit/s for 96 ms: 240 KB

	network.delay_ms = network.jitter_ms = 0;  // within one host: no delay, the smallest window
	Settings one_host;
	set_from_network(one_host, network);
	CHECK(one_host.retry_interval_ms == one_host.tick_ms && one_way_delay_ms(one_host) == 0 &&
		one_host.jitter_ms == 0);
	CHECK(window_kb(one_host) == 64);

	network.up_mbit = 100;
	network.delay_ms = 40;
	Settings fast;
	set_from_network(fast, network);
	CHECK(fast.up_mbit == 100 && one_way_delay_ms(fast) == 40);
	CHECK(window_kb(fast) == 2048);  // 100 Mbit/s for 160 ms: 2000 KB
}

// The parts the protocol keeps of the settings: the group's configuration with its link, the switches, the timing.
TEST(settings_are_split_into_three_parts)
{
	Settings settings;
	set_from_network(settings, device::NetworkSpec{});  // 20 Mbit/s up, 24 ms one way
	settings.range_kb = 2;
	settings.kept_asks = 0;
	const GroupConfig group_config = make_group_config(settings, {});
	CHECK(group_config.n_ctx == settings.n_ctx && group_config.range_bytes == 2048 &&
		group_config.max_requesters == settings.max_requesters);
	CHECK(group_config.link.one_way_delay_ns == ms_to_ns(24) && group_config.link.up_mbit == 20);
	const OptimizationSwitches switches = make_switches(settings);
	CHECK(!switches.kept_asks && switches.parity);
	const Timing timing = make_timing(settings);
	CHECK(timing.tick_interval == ms_to_ns(settings.tick_ms) &&
		timing.refresh_interval == ms_to_ns(settings.refresh_interval_ms));
	CHECK(timing.failure_timeout == ms_to_ns(settings.failure_timeout_ms));

	// slices are the whole group's, and are set only with kept asks; parity is a node's own
	Settings kept = settings;
	kept.kept_asks = 1;
	Settings kept_whole = kept;
	kept_whole.allreduce_slices = 0;
	CHECK(!group_config.allreduce_slices);
	CHECK(make_group_config(kept, {}).allreduce_slices);
	CHECK(!make_group_config(kept_whole, {}).allreduce_slices);
}

// The times and sizes that depend on the link to a peer.
TEST(settings_times_depend_on_the_link)
{
	Settings settings;
	set_from_network(settings, device::NetworkSpec{});  // 20 Mbit/s up, 24 ms one way
	const Link link = make_group_config(settings, {}).link;
	const Timing timing = make_timing(settings);
	CHECK(timing.retry_interval(link) == ms_to_ns(settings.retry_interval_ms));
	CHECK(timing.unresponsive_after(link) == 4 * ms_to_ns(settings.retry_interval_ms));
	CHECK(timing.in_flight_time(link) == ms_to_ns(48));
	CHECK(timing.window_bytes(link) == 256 * 1024);
	CHECK(timing.transmit_time(link, 1000 - device::ip_udp_header_bytes) == 400000);  // 1000 bytes at 20 Mbit/s

	// twice the delay and half the rate: answers take longer, the window stays the same
	const Link far_link{ .one_way_delay_ns = 2 * link.one_way_delay_ns, .up_mbit = link.up_mbit / 2 };
	CHECK(timing.retry_interval(far_link) == ms_to_ns(96) + timing.tick_interval);
	CHECK(timing.window_bytes(far_link) == timing.window_bytes(link));
	CHECK(timing.transmit_time(far_link, 0) == 2 * timing.transmit_time(link, 0));

	// How many pieces one parity covers. A datagram of the smallest MTU takes 0.512 ms on the link, and a retry
	// takes 73 ms plus a round trip of 48 ms. With one datagram in a thousand lost that gives sqrt(2 x 0.512 /
	// (1e-6 x 121)) = 91. Ten times the loss gives a tenth of them. No loss gives the maximum. Every other datagram
	// lost gives one.
	const auto losing = [&](double loss) {
		return Link{ .one_way_delay_ns = link.one_way_delay_ns, .up_mbit = link.up_mbit, .loss = loss };
	};
	CHECK(link.loss == 0.001 &&
		timing.transmit_time(link, device::min_mtu - device::ip_udp_header_bytes) == 512000);
	CHECK(timing.max_parity_group(link) == 91);
	CHECK(timing.max_parity_group(losing(0.01)) == 9);
	CHECK(timing.max_parity_group(losing(0)) == max_parity_count);
	CHECK(timing.max_parity_group(losing(0.5)) == 1);
}

// How long the values of one step occupy an uplink at the busiest stage. Two stages of two shards, chunks of eight
// tokens, 20 Mbit/s, no slices. Per token, stage 0 sends a partial sum of 100 bytes to one node, a partial sum of the
// handoff of 400 bytes to two, and an output of 300 bytes to one. Stage 1 sends the head's input, 500 bytes for the
// step's last token alone, to one node of stage 0. Without a model it is zero.
TEST(settings_count_how_long_a_step_occupies_the_uplink)
{
	Settings settings;
	set_from_network(settings, device::NetworkSpec{});
	settings.kept_asks = 0;  // slices need kept asks
	settings.chunk_len = 8;
	ModelShape model(2);
	model.stages[0].allreduces = { AllreduceBytes{ .own = 0, .added = 100 } };
	model.stages[0].handoff = AllreduceBytes{ .own = 0, .added = 400 };
	model.stages[0].output_bytes_per_token = 300;
	model.stages[1].output_bytes_per_token = 500;
	const GroupConfig group_config = make_group_config(settings, model);
	const double up = wire_bytes(800) + 2 * wire_bytes(3200) + wire_bytes(2400);
	CHECK(step_uplink_bytes(2, group_config, 0, 8) == up);
	CHECK(step_uplink_bytes(2, group_config, 1, 8) == wire_bytes(500));
	CHECK(max_step_uplink_bytes(2, group_config, 8) == up);
	CHECK(max_step_uplink_bytes(2, make_group_config(settings, {}), 8) == 0);
	const Timing plain = make_timing(settings);
	const Timing timing = make_timing(settings, 2, group_config);
	CHECK(timing.step_uplink_time == (uint64_t)(up * 400) && timing.tick_interval == plain.tick_interval);

	// The retry interval does not depend on the priority. Two answers of a provider are compared only so far apart
	// that it has sent a datagram of the priority; behind a step's values that takes longer.
	const Link &link = group_config.link;
	CHECK(timing.retry_interval(link) == plain.retry_interval(link));
	CHECK(timing.peer_read_retention(link) == 2 * timing.retry_interval(link));
	CHECK(timing.ask_expires_after(link) == plain.ask_expires_after(link));
	const uint64_t step_sent = timing.min_answer_comparison_gap(link, Priority::step);
	const uint64_t bulk_sent = timing.min_answer_comparison_gap(link, Priority::background);
	CHECK(step_sent == plain.min_answer_comparison_gap(link, Priority::step));
	CHECK(step_sent < timing.retry_interval(link) - link.one_way_delay_ns);
	CHECK(bulk_sent == step_sent + timing.step_uplink_time);
	CHECK(timing.min_answer_comparison_gap(link, Priority::extra_copy) == bulk_sent);
}
