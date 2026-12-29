// Tests of how long a step takes on a layout (planning/step_time.h), on made-up data.
#include "planning/step_time.h"

#include <cmath>
#include <cstdint>
#include <format>
#include <vector>

#include "common/indexed_vector.h"
#include "tests/check.h"
#include "tests/planning/harness.h"

using namespace planning;
using namespace protocol;

// Each all-reduce of a stage's layers is counted once. The last one of a stage with a handoff is the handoff, at which
// the stage does not wait. The last stage has no handoff.
TEST(step_time_counts_each_allreduce_once)
{
	ModelData data = make_made_up_data(4, 7);
	data.handoff_bytes_per_token = 9;
	// Layers 0 and 1, the PLE layer, have two and three all-reduces.
	const common::IndexedVector<int> first_layers{ 0, 2, data.n_layer() };
	const Demands demands = demands_of(data, make_block_layout(2, 2, 8, 2), first_layers, 1e-6);
	CHECK(demands.shape.stages[0].allreduces.size() == 4 && demands.shape.stages[0].handoff.added == 9);
	CHECK(demands.shape.stages[1].allreduces.size() == 4 && demands.shape.stages[1].handoff == AllreduceBytes{});
}

// Each condition follows from the kind of device that it is hardest on, however few nodes are of it.
TEST(step_time_gives_the_conditions_of_the_slowest_kind_of_device)
{
	const Layout layout = make_block_layout(2, 2, 8, 2);
	const Settings settings;
	const device::NetworkSpec network;
	device::DeviceSpec device;
	device.memory_gbs = 1e-6;
	device.storage = { 20, 0.5, 0 };
	const Demands demands = demands_of(make_made_up_data(4, 7), layout, { 0, 2, 4 }, device.memory_gbs);
	const auto conditions_with = [&](const device::DeviceSpec &other) {
		device::Devices devices(device);
		devices.add("other", other, { 5 });
		return conditions(demands, layout, network, settings, devices);
	};
	const Conditions same = conditions_with(device);
	// A storage half as fast doubles the load. A memory half as fast makes a step longer.
	device::DeviceSpec slow = device, fast = device;
	slow.storage.rate_mbs = 10, slow.storage.latency_ms = 1, slow.memory_gbs /= 2;
	fast.storage.rate_mbs = 40, fast.memory_gbs *= 2;
	const Conditions slower = conditions_with(slow), faster = conditions_with(fast);
	CHECK(std::abs(slower.load_s - 2 * same.load_s) < 1e-8 && slower.step_s > same.step_s &&
		slower.one_way_delay_s == same.one_way_delay_s && slower.pull_s == same.pull_s);
	CHECK(faster.load_s == same.load_s && faster.step_s == same.step_s);
	// a core slower at each datagram makes the all-reduces, and so a step, take longer
	device::DeviceSpec busy = device;
	busy.core.datagram_in_ns = busy.core.datagram_out_ns = 1000000;
	CHECK(conditions_with(busy).step_s > same.step_s && conditions_with(busy).load_s == same.load_s);
}

// Worked out by hand: a memory of 1 GB/s reads a million bytes in 1 ms; an uplink of 8 Mbit/s sends 1000 bytes in 1 ms.
TEST(step_time_adds_up_a_decode_step)
{
	Speeds speeds;
	speeds.memory_gbs = 1;
	speeds.network.delay_ms = 10;
	speeds.network.up_mbit = 8;
	ModelShape shape(3);
	for (ModelShape::StageShape &stage : shape.stages)
		stage.output_bytes_per_token = 1000;
	const common::IndexedVector<uint64_t> read_bytes = { 1000000, 2000000, 3000000 };
	const auto is_near = [](double ms, double expected_ms) { return std::abs(ms - expected_ms) < 1e-9; };
	// One node a stage: the reads, two outputs with their ways, and the head's three ways.
	const double alone_ms = decode_step_ms(shape, 1, read_bytes, speeds);
	CHECK(is_near(alone_ms, (1 + 2 + 3) + 2 * (1 + 10) + 3 * 10), std::format("{} ms", alone_ms));
	// Two nodes a stage: an all-reduce adds its wait, and a handoff's stands in place of the output's way.
	const AllreduceBytes allreduce{ 0, 400 };
	shape.stages[1].allreduces.push_back(allreduce);
	const double wait_ms = allreduce_ms(speeds.network, 2, allreduce, 1);
	CHECK(is_near(decode_step_ms(shape, 2, read_bytes, speeds), alone_ms + wait_ms));
	shape.stages[0].handoff = allreduce;
	const double handoff_ms = allreduce_ms(speeds.network, 2, allreduce, 1, { .is_handoff = true });
	CHECK(is_near(decode_step_ms(shape, 2, read_bytes, speeds), alone_ms + wait_ms + handoff_ms - 10));
}

// A split pays once the reads that it saves take longer than the all-reduce that it adds.
TEST(step_time_weighs_the_reads_a_split_saves_against_the_waits_it_adds)
{
	Speeds speeds;
	speeds.memory_gbs = 1;
	const AllreduceBytes kept{ 0, 400 }, added{ 0, 800 };
	const double added_ms = allreduce_ms(speeds.network, 2, added, 1);
	const auto is_faster = [&](double saved_ms) {
		return is_split_faster({ .saved_bytes = static_cast<uint64_t>(saved_ms * 1e6),
					       .allreduces_whole = { kept },
					       .allreduces_split = { kept, added } },
			2, speeds);
	};
	CHECK(added_ms > 0 && !is_faster(added_ms * 0.99) && is_faster(added_ms * 1.01));
	// Where the memory's bandwidth is unknown, reads are free and nothing pays.
	speeds.memory_gbs = 0;
	CHECK(!is_faster(added_ms * 2));
}
