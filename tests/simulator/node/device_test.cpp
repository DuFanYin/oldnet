// Tests of a node's simulated device (simulator/node/device.h).
#include <memory>
#include <vector>

#include "common/numbers.h"
#include "protocol/base/names.h"
#include "protocol/transport/datagram.h"
#include "simulator/run/build.h"
#include "tests/check.h"
#include "tests/simulator/harness.h"

using namespace protocol;
using namespace simulator;

// The kernel's work on a datagram is the same for all, the protocol's is not. For a message the run's plan reckons with
// the cost that the core is charged.
TEST(device_charges_a_datagram_by_its_content)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.requests = 0;
	options.device.core = {
		.datagram_in_ns = 1000, .datagram_out_ns = 70, .instruction_ps = 1000
	};  // 1 ns an instruction
	options.config.model.input_instructions = { .message = 500000,
		.tick = 10,
		.answer = 20,
		.piece = 40000,
		.bulk_piece = 3000,
		.sent_piece = 200,
		.noted_answer = 30 };
	const auto sim = build(options, 1);
	SimulatedNode &node = sim->nodes[0];
	const uint32_t group_id = sim->env.model.group_id;
	const auto piece = [&](const ValueName &name) {
		return encode_piece(Piece{ name, 0, 100, std::vector<char>(100, 'x') }, 1, group_id);
	};
	const std::vector<char> message(100, 'x');
	const std::vector<char> value = piece(stage_output_name(RequestId{ 77, 1 }, 0, 3));
	const std::vector<char> weights = piece(weights_name(1, 0));
	const std::vector<char> tables = piece(tables_name(0, 0));
	sim->run_until(Time::from_s(2));
	const auto charge_of = [&](auto &&work) {
		sim->run_until(Time::from_s(60), [&] { return node.device.is_core_free(); });
		const uint64_t before = node.device.core_charged_ns;
		work();
		return node.device.core_charged_ns - before;
	};
	const auto receive_charge = [&](const std::vector<char> &bytes) {
		return charge_of([&] { node.receive(1, std::vector<char>(bytes)); });
	};
	const auto send_charge = [&](const std::vector<char> &bytes) {
		return charge_of([&] { node.device.io->send(1, std::vector<char>(bytes)); });
	};
	CHECK_EQ(receive_charge(message), 1000 + 500000);
	CHECK_EQ(receive_charge(value), 1000 + 40000);
	CHECK_EQ(receive_charge(weights), 1000 + 3000);
	CHECK_EQ(receive_charge(tables), 1000 + 3000);
	CHECK_EQ(send_charge(message), 70);
	CHECK_EQ(send_charge(value), 70 + 200);
	CHECK_EQ(send_charge(weights), 70 + 200);
	CHECK_EQ(RunFacts(options).devices.nominal().core.message_in_ns(), 1000 + 500000);
}

// With one shard a stage a step waits for nothing once it has begun, and the core has no other work here.
TEST(device_ends_a_step_later_by_the_work_charged_during_it)
{
	const auto step_end_with = [](uint64_t work_ns) {
		SimulateOptions options;
		options.G = 2;
		options.P = 1;
		options.replication = 1;
		options.extra_nodes = 0;
		options.shards_per_node = 1;
		options.n_gen = 8;
		options.device.core = {};
		const auto sim = build(options, 1);
		SimulatedNode &node = sim->nodes[0];
		sim->run_until(
			Time::from_s(60), [&] { return node.compute.stretch && node.compute.stretch->step == 4; });
		CHECK(node.compute.stretch);
		sim->run_until(sim->env.queue.now + Duration::from_ms(5));
		node.device.charge_core(work_ns);
		const uint64_t steps = node.compute.counts.step_count();
		sim->run_until(Time::from_s(60), [&] { return node.compute.counts.step_count() > steps; });
		CHECK_EQ(node.compute.counts.step_count(), steps + 1);
		return sim->env.queue.now;
	};
	CHECK_EQ(step_end_with(common::ms_to_ns(50)), step_end_with(0) + Duration::from_ms(50));
}
