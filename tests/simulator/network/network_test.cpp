// Tests of the simulated network (simulator/network/network.h). The datagrams are sent by hand and no protocol runs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <functional>
#include <set>

#include "common/numbers.h"
#include "common/time.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

struct Got {
	int to;
	uint32_t tag;
	Time at;
};

// 8 nodes on the default links (20 Mbit/s up, 100 down, 20 ms one way). Only what a test sends is sent.
struct NetworkBench final : EndpointHost {
	Layout layout = make_block_layout(1, 4, 8, 1);
	EventQueue events;
	Network network;
	std::vector<Got> got;
	std::set<int> off;
	explicit NetworkBench(double jitter_ms, double loss = 0, double burst_ms = 0)
		: NetworkBench(config(jitter_ms, loss, burst_ms))
	{
	}
	explicit NetworkBench(const NetworkConfig &config)
		: network(layout, config, events, *this, 1)
	{
	}
	// Every node has a process that runs, except those that are off.
	bool has_process(int node) const override { return !off.contains(node); }
	bool is_running(int node) const override { return !off.contains(node); }
	bool can_take_datagrams(int) const override { return true; }
	bool knows_address(int, int) const override { return false; }
	void record_address(int, int) override {}
	void deliver(int to, int, std::vector<char> &&bytes) override
	{
		got.push_back({ to, tag_of(bytes), events.now });
	}
	void record_failed_check(int, const std::string &) override {}
	void run_until(Time until)
	{
		while (const std::optional<Event> event = events.take_next(until))
			if (event->kind == EventKind::callback)
				events.take_callback(event->callback_slot)();
			else
				network.on_event(*event);
		events.now = until;
	}
	static NetworkConfig config(double jitter_ms, double loss, double burst_ms)
	{
		NetworkConfig network;
		network.jitter_ms = jitter_ms;
		network.loss = loss;
		network.burst_ms = burst_ms;
		return network;
	}
	static std::vector<char> tagged(uint32_t tag, size_t bytes)
	{
		std::vector<char> datagram(std::max(bytes, sizeof tag));
		std::memcpy(datagram.data(), &tag, sizeof tag);
		return datagram;
	}
	static uint32_t tag_of(const std::vector<char> &bytes)
	{
		uint32_t tag = 0;
		std::memcpy(&tag, bytes.data(), std::min(bytes.size(), sizeof tag));
		return tag;
	}
	void send(Time at, int from, int to, uint32_t tag, size_t bytes)
	{
		events.call_at(at, [this, from, to, tag, bytes] { network.send(from, to, tagged(tag, bytes)); });
	}
	void power_off(Time at, int node)
	{
		events.call_at(at, [this, node] {
			off.insert(node);
			network.lose_unsent(node);
		});
	}
	// Sends the pieces of a value, tagged first, first + 1, ...: a datagram each, all given to the uplink at once.
	void send_pieces(Time at, int from, int to, uint32_t first, int count, size_t bytes)
	{
		events.call_at(at, [this, from, to, first, count, bytes] {
			for (int i = 0; i < count; i++)
				network.send(from, to, tagged(first + static_cast<uint32_t>(i), bytes));
		});
	}
	bool is_in_order() const  // everything was delivered in the order it was sent
	{
		return std::ranges::is_sorted(got, std::ranges::less_equal{}, &Got::tag) &&
			std::ranges::is_sorted(got, {}, &Got::at);
	}
	size_t count_delivery_times() const
	{
		std::set<Time> times;
		for (const Got &datagram : got)
			times.insert(datagram.at);
		return times.size();
	}
	// Of the datagrams tagged first, first + 1, ...: how many were lost, in how many runs of consecutive ones, and
	// the longest run.
	struct Losses {
		int lost_count = 0;
		int run_count = 0;
		int longest_run = 0;
	};
	Losses count_losses(uint32_t first, uint32_t count) const
	{
		std::vector<bool> came(count);
		for (const Got &datagram : got)
			if (datagram.tag >= first && datagram.tag - first < count)
				came[datagram.tag - first] = true;
		Losses losses;
		for (int run = 0; const bool has_come : came) {
			run = has_come ? 0 : run + 1;
			losses.lost_count += !has_come;
			losses.run_count += run == 1;
			losses.longest_run = std::max(losses.longest_run, run);
		}
		return losses;
	}
	const Got *find(uint32_t tag) const
	{
		for (const Got &datagram : got)
			if (datagram.tag == tag)
				return &datagram;
		return nullptr;
	}
};

}  // namespace

// A megabyte to node 1 keeps node 0's uplink busy for 400 ms, and datagram X to node 2 waits behind it. Datagram Y,
// which node 3 sends node 2 a millisecond later, reaches the downlink long before X.
TEST(network_downlink_takes_datagrams_in_the_order_they_reach_it)
{
	NetworkBench bench(0);
	bench.send(Time{}, 0, 1, 1, 1000000);
	bench.send(Time{}, 0, 2, 2, 100);
	bench.send(Time::from_ms(1), 3, 2, 3, 100);
	bench.run_until(Time::from_s(2));
	const Got *x = bench.find(2);
	const Got *y = bench.find(3);
	CHECK(x);
	CHECK(y);
	CHECK(y->at < x->at);
	CHECK(y->at < Time::from_ms(100), std::format("{} ns", y->at.ns()));
	CHECK(x->at > Time::from_ms(400), std::format("{} ns", x->at.ns()));
}

// 100 pieces of one packet each. The first arrives after one packet's time up, 20 ms and one packet's time down; the
// last 99 packets' time up later.
TEST(network_delivers_a_value_in_order_and_each_piece_at_its_own_time)
{
	NetworkBench bench(0);
	bench.send_pieces(Time{}, 0, 1, 1, 100, 1200);
	bench.run_until(Time::from_s(2));
	CHECK_EQ(bench.got.size(), 100);
	CHECK(bench.is_in_order());
	CHECK_EQ(bench.count_delivery_times(), 100);
	const double bits = (1200.0 + device::ip_udp_header_bytes) * 8.0;
	const double up_ms = bits / 20e3;
	const double down_ms = bits / 100e3;
	const double first_ms = common::ns_to_ms(bench.got.front().at.ns());
	const double last_ms = common::ns_to_ms(bench.got.back().at.ns());
	CHECK(std::abs(first_ms - (up_ms + 20 + down_ms)) < 0.01, std::format("{} ms", first_ms));
	CHECK(std::abs(last_ms - (100 * up_ms + 20 + down_ms)) < 0.01, std::format("{} ms", last_ms));
}

TEST(network_loses_each_packet_by_itself)
{
	NetworkBench bench(0, 0.05);
	bench.send_pieces(Time{}, 0, 1, 1, 2000, 1200);
	bench.run_until(Time::from_s(10));
	const NetworkBench::Losses losses = bench.count_losses(1, 2000);
	CHECK(losses.lost_count >= 60 && losses.lost_count <= 140, std::format("{} lost", losses.lost_count));
	const double average_run = common::ratio(losses.lost_count, losses.run_count);
	CHECK(average_run < 1.5, std::format("{} one after another", average_run));
	CHECK(bench.is_in_order());
	CHECK_EQ(bench.count_delivery_times(), bench.got.size());
}

// Bursts of 100 ms on average, 5% of the time. A node that sends once a second loses as large a share, but one at a
// time, since a burst is over before it sends again.
TEST(network_loses_packets_in_bursts)
{
	NetworkBench bench(0, 0.05, 100);
	for (uint32_t i = 0; i < 300000; i++)
		bench.send(Time::from_ms(2 * i), 0, 1, 1 + i, 100);
	for (uint32_t i = 0; i < 6000; i++)
		bench.send(Time::from_s(i), 2, 3, 1000001 + i, 100);
	bench.run_until(Time::from_s(6001));
	const NetworkBench::Losses often = bench.count_losses(1, 300000);
	const NetworkBench::Losses seldom = bench.count_losses(1000001, 6000);
	const double often_share = often.lost_count / 300000.0;
	const double seldom_share = seldom.lost_count / 6000.0;
	const double burst_ms = 2.0 * often.lost_count / often.run_count;
	CHECK(often_share > 0.038 && often_share < 0.062, std::format("{:.3f} lost", often_share));
	CHECK(burst_ms > 80 && burst_ms < 120, std::format("{:.0f} ms at a time", burst_ms));
	CHECK(seldom_share > 0.038 && seldom_share < 0.062, std::format("{:.3f} lost", seldom_share));
	CHECK(seldom.longest_run <= 3, std::format("{} one after another", seldom.longest_run));
}

// A copy comes later than the first by less than the way takes.
TEST(network_delivers_some_datagrams_twice)
{
	NetworkConfig config = NetworkBench::config(0, 0, 0);
	config.duplicate_probability = 0.1;
	NetworkBench bench(config);
	for (uint32_t i = 0; i < 2000; i++)
		bench.send(Time::from_ms(10 * i), 0, 1, 1 + i, 100);
	bench.run_until(Time::from_s(30));
	const Duration way = bench.network.unloaded_latency(100);
	std::vector<std::vector<Duration>> times_taken(2000);  // by datagram, of each time that it came
	for (const Got &datagram : bench.got)
		times_taken[datagram.tag - 1].push_back(datagram.at - Time::from_ms(10 * (datagram.tag - 1)));
	size_t twice_count = 0;
	for (const std::vector<Duration> &took : times_taken) {
		CHECK(took.size() == 1 || took.size() == 2);
		CHECK_EQ(took.front(), way);
		CHECK(took.back() <= 2 * way + Duration::from_ns(1));
		twice_count += took.size() == 2;
	}
	CHECK(twice_count > 150 && twice_count < 250, std::format("{} of 2000", twice_count));
	CHECK_EQ(bench.network.duplicated_count, twice_count);
}

TEST(network_delivers_some_datagrams_up_to_five_seconds_late)
{
	NetworkConfig config = NetworkBench::config(0, 0, 0);
	config.late_probability = 0.1;
	NetworkBench bench(config);
	for (uint32_t i = 0; i < 2000; i++)
		bench.send(Time::from_ms(10 * i), 0, 1, 1 + i, 100);
	bench.run_until(Time::from_s(30));
	const Duration way = bench.network.unloaded_latency(100);
	size_t late_count = 0;
	Duration max_late;
	for (const Got &datagram : bench.got) {
		const Duration took = datagram.at - Time::from_ms(10 * (datagram.tag - 1));
		late_count += took > way;
		max_late = std::max(max_late, took - way);
	}
	CHECK_EQ(bench.got.size(), 2000);
	CHECK_EQ(bench.count_losses(1, 2000).lost_count, 0);
	CHECK(late_count > 150 && late_count < 250, std::format("{} of 2000", late_count));
	CHECK(max_late > Duration::from_s(4) && max_late <= Duration::from_s(5), std::format("{} ns", max_late.ns()));
	CHECK(!bench.is_in_order());
}

TEST(network_cuts_one_way_or_from_all_others_until_the_cut_is_removed)
{
	NetworkBench bench(0);
	const int oneway_cut = bench.network.add_cut({ 0 }, { 1 }, { .is_oneway = true });
	bench.send(Time{}, 0, 1, 1, 100);
	bench.send(Time{}, 1, 0, 2, 100);
	bench.run_until(Time::from_s(1));
	CHECK(!bench.find(1));
	CHECK(bench.find(2));
	CHECK(!bench.network.can_reach(0, 1));
	CHECK(bench.network.can_reach(1, 0));
	bench.network.remove_cut(oneway_cut);

	const auto check_reaches = [&](bool expected) {
		for (int node = 1; node < 8; node++) {
			CHECK_EQ(bench.network.can_reach(0, node), expected, std::format("node {}", node));
			CHECK_EQ(bench.network.can_reach(node, 0), expected, std::format("node {}", node));
		}
	};
	check_reaches(true);
	const int cut_from_all = bench.network.add_cut({ 0 }, {});
	check_reaches(false);
	bench.network.remove_cut(cut_from_all);
	check_reaches(true);
}

// A datagram takes 0.05 ms on the uplink and 20 ms on the way, so it is still on its way when its sender goes off after
// 1 ms. One that is late arrives long after its sender is gone.
TEST(network_delivers_what_was_sent_before_its_sender_went_off)
{
	NetworkBench bench(0);
	bench.send(Time{}, 0, 1, 1, 100);
	bench.power_off(Time::from_ms(1), 0);
	bench.send(Time::from_ms(2), 0, 1, 2, 100);  // by nobody
	bench.run_until(Time::from_s(1));
	CHECK(bench.find(1) != nullptr);
	CHECK(bench.find(2) == nullptr);
	CHECK_EQ(bench.network.lost_count, 0);

	NetworkConfig config = NetworkBench::config(0, 0, 0);
	config.late_probability = 1;
	config.duplicate_probability = 1;
	NetworkBench late(config);
	for (uint32_t tag = 1; tag <= 20; tag++)
		late.send(Time{}, 0, 1, tag, 100);
	late.power_off(Time::from_ms(10), 0);
	late.run_until(Time::from_s(6));
	CHECK_EQ(late.count_losses(1, 20).lost_count, 0);
	CHECK_EQ(late.got.size(), 40);
	CHECK(late.got.back().at > Time::from_s(3));
}

// Node 0 sends 100 pieces, which take 49 ms on its uplink. It is off after 20 ms and on again after 30, and its uplink
// is free then.
TEST(network_loses_what_had_not_left_when_its_sender_went_off)
{
	NetworkBench bench(0);
	bench.send_pieces(Time{}, 0, 1, 1, 100, 1200);
	bench.power_off(Time::from_ms(20), 0);
	bench.events.call_at(Time::from_ms(30), [&] { bench.off.erase(0); });
	bench.send(Time::from_ms(30), 0, 2, 200, 100);
	bench.run_until(Time::from_s(1));
	const NetworkBench::Losses losses = bench.count_losses(1, 100);
	const int left = static_cast<int>(20 / ((1200.0 + device::ip_udp_header_bytes) * 8 / 20e3));
	CHECK_EQ(losses.lost_count, 100 - left);
	CHECK_EQ(losses.run_count, 1);  // the last ones
	CHECK_EQ(bench.network.lost_count, losses.lost_count);
	CHECK(bench.find(200) != nullptr);
	CHECK(bench.find(200)->at < Time::from_ms(51), std::format("{} ns", bench.find(200)->at.ns()));
}

TEST(network_delivers_nothing_to_an_endpoint_that_is_off)
{
	NetworkBench bench(0);
	bench.send(Time{}, 0, 1, 1, 100);
	bench.power_off(Time::from_ms(10), 1);
	bench.send(Time::from_ms(11), 0, 1, 2, 100);
	bench.run_until(Time::from_s(1));
	CHECK(bench.got.empty());
	CHECK_EQ(bench.network.lost_count, 2);
}

TEST(network_reports_a_datagram_to_an_endpoint_that_does_not_exist)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.requests = 0;
	const std::unique_ptr<SimulatedCluster> cluster = build(options, 1);
	cluster->run_until(Time::from_s(1));
	const std::vector<std::string> &reported = cluster->env.record.failed_checks;
	CHECK(reported.empty());
	const int past_the_last = cluster->network.endpoint_count();
	cluster->network.send(0, past_the_last, std::vector<char>(100));
	CHECK_EQ(reported.size(), 1);
	CHECK_EQ(reported[0],
		std::format("node 0: WRONG: a datagram to endpoint {}, which there is not", past_the_last));
	cluster->network.send(0, 0, std::vector<char>(100));
	CHECK_EQ(reported.size(), 2);
	CHECK_EQ(reported[1], "node 0: WRONG: a datagram to endpoint 0, which there is not");
}

}  // namespace simulator
