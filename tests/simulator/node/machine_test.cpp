// Tests of a node's machine (simulator/node/machine.h): what its one core is charged for a datagram, by what the datagram
// is, and that the compute waits for that work.
#include <format>
#include <memory>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/transport/datagram.h"
#include "simulator/run/build.h"
#include "tests/check.h"

using namespace protocol;
using namespace simulator;

// A datagram costs the core the kernel's work on it and the protocol's, by what it is: one that says something, a piece of
// a value a request's steps take, or a piece of a shard's weights or a stage's tables. The plan of the run reckons one
// that says something at what the core is charged for it
TEST(core_charged_by_what_a_datagram_is)
{
	SimulateOptions o;
	o.G = 2, o.P = 1, o.requests = 0;
	o.device.core = { .in = 1000, .out = 70, .instruction_ps = 1000 };	// (an instruction a ns)
	o.config.model.work = { .message = 500000, .tick = 10, .call = 20, .piece_in = 40000, .bulk_in = 3000, .bulk_out = 200, .noted = 30 };
	const auto sim = build(o, 1);
	SimulatedNode &node = sim->nodes[0];
	const uint32_t group = sim->env.model.group;
	const auto piece = [&](const Name &n) { return encode_piece(Piece{ n, 0, 100, std::vector<char>(100, 'x') }, 1, group); };
	const std::vector<char> says(100, 'x'), value = piece(handed_name(RequestId{ 77, 1 }, 0, 3)), weights = piece(weights_name(1, 0)), tables = piece(tables_name(0, 0));
	sim->run_until(s_ns(2));
	const auto charged = [&](auto &&does) {
		sim->run_until(s_ns(60), [&] { return node.machine.core_free(); });
		const uint64_t before = node.machine.core_charged;
		does();
		return node.machine.core_charged - before;
	};
	const auto taking = [&](const std::vector<char> &d) { return charged([&] { node.take(1, std::vector<char>(d)); }); };
	const auto sending = [&](const std::vector<char> &d) { return charged([&] { node.machine.io->send(1, std::vector<char>(d)); }); };
	CHECK(taking(says) == 1000 + 500000 && taking(value) == 1000 + 40000 && taking(weights) == 1000 + 3000 && taking(tables) == 1000 + 3000,
	      std::format("{} {} {} {}", taking(says), taking(value), taking(weights), taking(tables)));
	CHECK(sending(says) == 70 && sending(value) == 70 + 200 && sending(weights) == 70 + 200);
	CHECK(devices_of(o).nominal().core.message_in() == 1000 + 500000);
}

// Work charged to the core in the midst of a step puts the step's end as much later: on a stage of one shard, a step waits for
// nothing once it is begun, and there is no work but what is charged here
TEST(compute_waits_for_the_core)
{
	const auto step_ends = [](uint64_t work) {
		SimulateOptions o;
		o.G = 2, o.P = 1, o.replication = 1, o.spares = 0, o.store = 1, o.n_gen = 8;
		o.device.core = {};
		const auto sim = build(o, 1);
		SimulatedNode &node = sim->nodes[0];
		sim->run_until(s_ns(60), [&] { return node.compute.busy && node.compute.running_step == 4; });
		CHECK(node.compute.busy);
		sim->run_until(sim->env.queue.now + ms_ns(5));
		node.machine.charge(work);
		const uint64_t steps = node.compute.counts.steps;
		sim->run_until(s_ns(60), [&] { return node.compute.counts.steps > steps; });
		CHECK(node.compute.counts.steps == steps + 1);
		return sim->env.queue.now;
	};
	const uint64_t alone = step_ends(0), after = step_ends(ms_ns(50));
	CHECK(after == alone + ms_ns(50), std::format("{:.3f} ms later", ((double)after - (double)alone) / 1e6));
}
