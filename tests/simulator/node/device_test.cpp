// Tests of a node's simulated device (simulator/node/device.h): what its core is charged for a datagram, by what the
// datagram carries, and that the compute waits for that work.
#include <format>
#include <memory>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/transport/datagram.h"
#include "simulator/run/build.h"
#include "tests/check.h"

using namespace protocol;
using namespace simulator;

// A datagram costs the core the kernel's work and the protocol's. The protocol's work depends on what it carries: a
// message, a piece of a value that a step takes, or a piece of weights or tables. For a message the run's plan reckons
// with the same cost that the core is charged.
TEST(device_charges_a_datagram_by_its_content)
{
	SimulateOptions options;
	options.G = 2, options.P = 1, options.requests = 0;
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
	const std::vector<char> says(100, 'x'), value = piece(stage_output_name(RequestId{ 77, 1 }, 0, 3)),
						weights = piece(weights_name(1, 0)), tables = piece(tables_name(0, 0));
	sim->run_until(s_to_ns(2));
	const auto charged = [&](auto &&does) {
		sim->run_until(s_to_ns(60), [&] { return node.device.is_core_free(); });
		const uint64_t before = node.device.core_charged_ns;
		does();
		return node.device.core_charged_ns - before;
	};
	const auto receiving = [&](const std::vector<char> &bytes) {
		return charged([&] { node.receive(1, std::vector<char>(bytes)); });
	};
	const auto sending = [&](const std::vector<char> &bytes) {
		return charged([&] { node.device.io->send(1, std::vector<char>(bytes)); });
	};
	CHECK(receiving(says) == 1000 + 500000 && receiving(value) == 1000 + 40000 &&
			receiving(weights) == 1000 + 3000 && receiving(tables) == 1000 + 3000,
		std::format("{} {} {} {}", receiving(says), receiving(value), receiving(weights), receiving(tables)));
	CHECK(sending(says) == 70 && sending(value) == 70 + 200 && sending(weights) == 70 + 200);
	CHECK(devices_of(options).nominal().core.message_in_ns() == 1000 + 500000);
}

// Work that the core is charged during a step makes the step end that much later. With one shard a stage a step waits
// for nothing once it has begun, and the core has no other work here.
TEST(device_ends_a_step_later_by_the_work_charged_during_it)
{
	const auto step_ends = [](uint64_t work) {
		SimulateOptions options;
		options.G = 2, options.P = 1, options.replication = 1, options.extra_nodes = 0,
		options.shards_per_node = 1, options.n_gen = 8;
		options.device.core = {};
		const auto sim = build(options, 1);
		SimulatedNode &node = sim->nodes[0];
		sim->run_until(s_to_ns(60), [&] { return node.compute.is_busy && node.compute.running_step == 4; });
		CHECK(node.compute.is_busy);
		sim->run_until(sim->env.queue.now + ms_to_ns(5));
		node.device.charge_core(work);
		const uint64_t steps = node.compute.counts.step_count;
		sim->run_until(s_to_ns(60), [&] { return node.compute.counts.step_count > steps; });
		CHECK(node.compute.counts.step_count == steps + 1);
		return sim->env.queue.now;
	};
	const uint64_t alone = step_ends(0), after = step_ends(ms_to_ns(50));
	CHECK(after == alone + ms_to_ns(50), std::format("{:.3f} ms later", ((double)after - (double)alone) / 1e6));
}
