// Tests of the simulated network (simulator/network/network.h). The datagrams are sent by hand and no protocol runs.
// They cover the queues of the links, the loss of single packets and in bursts, duplicated and late datagrams, cuts,
// and endpoints whose power goes off.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <set>

#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

struct Got {
	int to;
	uint32_t tag;
	uint64_t at;
};

// 8 nodes on the default links (20 Mbit/s up, 100 down, 20 ms one way). No node is started, so nothing is sent but what
// a test sends.
struct NetworkBench : EndpointHost {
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
	// Every node has a process that runs, except those that are off. A datagram that arrives is recorded by the tag
	// in its first bytes.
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
	void run_until(uint64_t until)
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
	void send(uint64_t at, int from, int to, uint32_t tag, size_t bytes)
	{
		events.call_at(at, [this, from, to, tag, bytes] { network.send(from, to, tagged(tag, bytes)); });
	}
	void power_off(uint64_t at, int node)
	{
		events.call_at(at, [this, node] {
			off.insert(node);
			network.lose_unsent(node);
		});
	}
	// Sends the pieces of a value, tagged first, first + 1, ...: a datagram each, all given to the uplink at once.
	void pieces(uint64_t at, int from, int to, uint32_t first, int count, size_t bytes)
	{
		events.call_at(at, [this, from, to, first, count, bytes] {
			for (int i = 0; i < count; i++)
				network.send(from, to, tagged(first + (uint32_t)i, bytes));
		});
	}
	// Whether everything was delivered in the order it was sent. times: at how many different times.
	bool in_order(size_t *times) const
	{
		*times = 0;
		for (size_t i = 0; i < got.size(); i++) {
			if (i && (got[i].tag <= got[i - 1].tag || got[i].at < got[i - 1].at))
				return false;
			*times += !i || got[i].at != got[i - 1].at;
		}
		return true;
	}
	// Of the datagrams tagged first, first + 1, ...: how many were lost, in how many runs of consecutive ones, and
	// the longest run.
	struct Lost {
		int lost = 0, runs = 0, longest = 0;
	};
	Lost lost(uint32_t first, uint32_t count) const
	{
		std::vector<bool> came(count);
		for (const Got &datagram : got)
			if (datagram.tag >= first && datagram.tag - first < count)
				came[datagram.tag - first] = true;
		Lost lost;
		for (int run = 0; const bool has_come : came) {
			run = has_come ? 0 : run + 1;
			lost.lost += !has_come;
			lost.runs += run == 1;
			lost.longest = std::max(lost.longest, run);
		}
		return lost;
	}
	const Got *of(uint32_t tag) const
	{
		for (const Got &datagram : got)
			if (datagram.tag == tag)
				return &datagram;
		return nullptr;
	}
};

}  // namespace

TEST(network_queues_loses_repeats_delays_and_cuts_datagrams)
{
	// A downlink takes datagrams in the order they reach it, not in the order they were sent. Node 0 sends node 1 a
	// megabyte, which keeps its uplink busy for 400 ms, and then sends node 2 a small message X. 1 ms later node 3
	// sends node 2 a small message Y. Y reaches the downlink long before X and must not wait for it.
	{
		NetworkBench bench(0);
		bench.send(0, 0, 1, 1, 1000000);
		bench.send(0, 0, 2, 2, 100);
		bench.send(1000000, 3, 2, 3, 100);
		bench.run_until(2000000000ULL);
		const Got *message_x = bench.of(2), *message_y = bench.of(3);
		const bool is_overtaken = message_x && message_y && message_y->at < message_x->at &&
			message_y->at < 100000000ULL && message_x->at > 400000000ULL;
		CHECK(is_overtaken,
			std::format("a message sent later that gets to the receiver's link down first goes first "
				    "(Y at {:.2f} ms, before X at {:.2f} ms; Y before 100 ms)",
				message_y ? message_y->at / 1e6 : -1.0, message_x ? message_x->at / 1e6 : -1.0));
	}
	// Node 0 sends node 1 a value of 100 pieces of 1200 bytes. Each piece is one packet. It leaves the uplink (20
	// Mbit/s) after the one before, takes 20 ms, and passes the downlink (100 Mbit/s) as it comes. So the first
	// arrives after one packet's time up, 20 ms and one packet's time down, and the last 99 packets' time up later.
	{
		NetworkBench bench(0);
		bench.pieces(0, 0, 1, 1, 100, 1200);
		bench.run_until(2000000000ULL);
		size_t times = 0;
		const bool is_in_order = bench.in_order(&times);
		// All of these are in ms.
		const double bits = (1200.0 + device::ip_udp_header_bytes) * 8.0, up = bits / 20e3, down = bits / 100e3;
		const double first = bench.got.empty() ? -1 : bench.got.front().at / 1e6,
			     last = bench.got.empty() ? -1 : bench.got.back().at / 1e6;
		const double expected_first = up + 20 + down, expected_last = 100 * up + 20 + down;
		CHECK(bench.got.size() == 100 && is_in_order && times == 100 &&
				std::abs(first - expected_first) < 0.01 && std::abs(last - expected_last) < 0.01,
			std::format(
				"a value's 100 pieces: all in order, each at its own time, the first at {:.3f} ms, the last at {:.3f} ms "
				"({} delivered, {}, at {} times, first {:.3f} ms, last {:.3f} ms)",
				expected_first, expected_last, bench.got.size(),
				is_in_order ? "in order" : "NOT in order", times, first, last));
	}
	// 2000 pieces, with 5% of the packets lost. Each piece is one packet and is lost independently.
	{
		NetworkBench bench(0, 0.05);
		bench.pieces(0, 0, 1, 1, 2000, 1200);
		bench.run_until(10000000000ULL);
		size_t times = 0;
		const bool is_in_order = bench.in_order(&times);
		const NetworkBench::Lost lost = bench.lost(1, 2000);
		const double run = lost.runs ? (double)lost.lost / lost.runs : 0;
		CHECK(lost.lost >= 60 && lost.lost <= 140 && run < 1.5 && is_in_order && times == bench.got.size(),
			std::format(
				"2000 pieces, 5% of packets lost, each alone: 60 - 140 lost, in runs of less than 1.5 on average, the rest in order, each "
				"at its own time ({} lost, in runs of {:.2f}, {}, at {} times)",
				lost.lost, run, is_in_order ? "in order" : "NOT in order", times));
	}
	// Loss in bursts of 100 ms on average, 5% of the time. Node 0 sends every 2 ms for 600 s: 5% are lost, in runs
	// of 50. Node 2 sends once a second: 5% are lost too, but one at a time, since a burst is over before it sends
	// again.
	{
		NetworkBench bench(0, 0.05, 100);
		for (uint32_t i = 0; i < 300000; i++)
			bench.send(i * 2000000ULL, 0, 1, 1 + i, 100);
		for (uint32_t i = 0; i < 6000; i++)
			bench.send(i * 1000000000ULL, 2, 3, 1000001 + i, 100);
		bench.run_until(6001000000000ULL);
		const NetworkBench::Lost busy = bench.lost(1, 300000), seldom = bench.lost(1000001, 6000);
		const double share = busy.lost / 300000.0, burst_ms = busy.runs ? 2.0 * busy.lost / busy.runs : 0,
			     alone = seldom.lost / 6000.0;
		CHECK(share > 0.038 && share < 0.062 && burst_ms > 80 && burst_ms < 120,
			std::format("a node that always sends: {:.3f} lost, {:.0f} ms at a time", share, burst_ms));
		CHECK(alone > 0.038 && alone < 0.062 && seldom.longest <= 3,
			std::format("a node that sends once a second: {:.3f} lost, {} one after another at the most",
				alone, seldom.longest));
	}
	// 2000 datagrams, 10 ms apart. If one in ten is duplicated, every datagram comes, and some come twice, the
	// second time later by less than the way takes. If one in ten is late, every datagram comes once, and the late
	// ones come up to 5 s later, after others that were sent after them.
	{
		NetworkConfig doubled = NetworkBench::config(0, 0, 0), late = doubled;
		doubled.duplicate_probability = 0.1;
		late.late_probability = 0.1;
		NetworkBench twice(doubled), behind(late);
		for (uint32_t i = 0; i < 2000; i++)
			for (NetworkBench *bench : { &twice, &behind })
				bench->send(i * 10000000ULL, 0, 1, 1 + i, 100);
		twice.run_until(30000000000ULL);
		behind.run_until(30000000000ULL);
		const uint64_t way_ns = twice.network.unloaded_latency_ns(100);
		std::vector<std::vector<uint64_t>> came(2000);
		for (const Got &datagram : twice.got)
			came[datagram.tag - 1].push_back(datagram.at - (datagram.tag - 1) * 10000000ULL);
		size_t twice_count = 0;
		for (const std::vector<uint64_t> &times_come : came) {
			CHECK((times_come.size() == 1 || times_come.size() == 2) && times_come[0] == way_ns &&
				times_come.back() <= 2 * way_ns + 1);
			twice_count += times_come.size() == 2;
		}
		CHECK(twice_count > 150 && twice_count < 250 && twice_count == twice.network.duplicated_count,
			std::format("{} of 2000 came twice, {} counted", twice_count, twice.network.duplicated_count));
		size_t late_count = 0;
		uint64_t max_late_ns = 0;
		for (const Got &datagram : behind.got) {
			const uint64_t took = datagram.at - (datagram.tag - 1) * 10000000ULL;
			late_count += took > way_ns;
			max_late_ns = std::max(max_late_ns, took - way_ns);
		}
		size_t times = 0;
		CHECK(behind.got.size() == 2000 && behind.lost(1, 2000).lost == 0 && late_count > 150 &&
				late_count < 250 && !behind.in_order(&times) && max_late_ns > 4000000000ULL &&
				max_late_ns <= 5000000000ULL,
			std::format("{} came, {} of them late, by {:.2f} s at the most", behind.got.size(), late_count,
				max_late_ns / 1e9));
	}
	// If node 0 is cut from node 1 one way, a datagram from 1 to 0 comes and one from 0 to 1 does not. If node 0 is
	// cut from the rest it reaches nobody, and once healed it reaches everyone again.
	{
		NetworkBench bench(0);
		const int one = bench.network.add_cut({ 0 }, { 1 }, { .is_oneway = true });
		bench.send(0, 0, 1, 1, 100);
		bench.send(0, 1, 0, 2, 100);
		bench.run_until(1000000000ULL);
		const bool oneway =
			!bench.of(1) && bench.of(2) && !bench.network.can_reach(0, 1) && bench.network.can_reach(1, 0);
		bench.network.remove_cut(one);
		const bool before = bench.network.can_reach(0, 5) && bench.network.can_reach(5, 0);
		const int all = bench.network.add_cut({ 0 }, {});
		bool none = true;
		for (int node = 1; node < 8; node++)
			none = none && !bench.network.can_reach(0, node) && !bench.network.can_reach(node, 0);
		bench.network.remove_cut(all);
		const bool after = bench.network.can_reach(0, 5) && bench.network.can_reach(5, 0);
		CHECK(oneway && before && none && after,
			std::format("cuts: one way, 1 to 0 comes and 0 to 1 does not ({}); cut from the rest, "
				    "node 0 reaches nobody ({}), and all again once healed ({}, {})",
				oneway, none, before, after));
	}
}

// A datagram that has left arrives, whatever becomes of its sender. It takes 0.05 ms on the uplink, 20 ms on the way
// and some on the downlink. One that is late arrives long after its sender is gone.
TEST(network_delivers_what_was_sent_before_its_sender_went_off)
{
	NetworkBench bench(0);
	bench.send(0, 0, 1, 1, 100);
	bench.power_off(ms_to_ns(1), 0);
	bench.send(ms_to_ns(2), 0, 1, 2, 100);  // by nobody
	bench.run_until(s_to_ns(1));
	CHECK(bench.of(1) != nullptr);
	CHECK(bench.of(2) == nullptr);
	CHECK(bench.network.lost_count == 0);

	NetworkConfig config = NetworkBench::config(0, 0, 0);
	config.late_probability = 1;
	config.duplicate_probability = 1;
	NetworkBench late(config);
	for (uint32_t tag = 1; tag <= 20; tag++)
		late.send(0, 0, 1, tag, 100);
	late.power_off(ms_to_ns(10), 0);
	late.run_until(s_to_ns(6));
	CHECK(late.lost(1, 20).lost == 0);
	CHECK(late.got.size() == 40);
	CHECK(late.got.back().at > s_to_ns(3));
}

// What still waits for the uplink when the power goes off is lost, and the uplink is free for the next process. Node 0
// sends 100 pieces, which take 49 ms on its uplink. It is off after 20 ms, and on again after 30.
TEST(network_loses_what_had_not_left_when_its_sender_went_off)
{
	NetworkBench bench(0);
	bench.pieces(0, 0, 1, 1, 100, 1200);
	bench.power_off(ms_to_ns(20), 0);
	bench.events.call_at(ms_to_ns(30), [&] { bench.off.erase(0); });
	bench.send(ms_to_ns(30), 0, 2, 200, 100);
	bench.run_until(s_to_ns(1));
	const NetworkBench::Lost lost = bench.lost(1, 100);
	const int left = (int)(20 / ((1200.0 + device::ip_udp_header_bytes) * 8 / 20e3));
	CHECK(lost.lost == 100 - left, std::format("{} lost, {} had left", lost.lost, left));
	CHECK(lost.runs == 1);  // the last ones
	CHECK(bench.network.lost_count == (uint64_t)lost.lost);
	CHECK(bench.of(200) != nullptr);
	CHECK(bench.of(200)->at < ms_to_ns(51), std::format("{} ns", bench.of(200)->at));
}

// A receiver that is off gets nothing, whether it went off before or after the datagram was sent.
TEST(network_delivers_nothing_to_an_endpoint_that_is_off)
{
	NetworkBench bench(0);
	bench.send(0, 0, 1, 1, 100);
	bench.power_off(ms_to_ns(10), 1);
	bench.send(ms_to_ns(11), 0, 1, 2, 100);
	bench.run_until(s_to_ns(1));
	CHECK(bench.got.empty());
	CHECK(bench.network.lost_count == 2);
}

// A datagram to an endpoint that does not exist, or to its own sender, is reported and not sent.
TEST(network_reports_a_datagram_to_an_endpoint_that_does_not_exist)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.requests = 0;
	const std::unique_ptr<SimulatedCluster> cluster = build(options, 1);
	cluster->run_until(s_to_ns(1));
	const std::vector<std::string> &reported = cluster->env.record.failed_checks;
	CHECK(reported.empty());
	const int past_the_last = cluster->network.endpoint_count();
	cluster->network.send(0, past_the_last, std::vector<char>(100));
	CHECK(reported.size() == 1);
	CHECK(reported[0] ==
		std::format("node 0: WRONG: a datagram to endpoint {}, which there is not", past_the_last));
	cluster->network.send(0, 0, std::vector<char>(100));
	CHECK(reported.size() == 2);
	CHECK(reported[1] == "node 0: WRONG: a datagram to endpoint 0, which there is not");
}

}  // namespace simulator
