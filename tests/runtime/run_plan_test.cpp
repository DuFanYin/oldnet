// Tests of the plan of a run (runtime/run_plan.h): what its lines say, what follows from them, and what is refused.
#include "runtime/run_plan.h"

#include <string>
#include <vector>

#include "device/device_lines.h"
#include "device/devices.h"
#include "device/spec.h"
#include "protocol/base/settings.h"
#include "tests/runtime/harness.h"

namespace {

// The plan of one node, or of a node for each kind of device named, with these lines.
RunPlan plan_from(const std::string &lines, const std::vector<std::string> &kinds = { "" })
{
	return take_plan(plan_with(lines, kinds));
}
bool refuses(const std::string &lines, const std::vector<std::string> &kinds = { "" })
{
	return plan_refused(plan_with(lines, kinds));
}

const std::string stage_0 = "stage 0 weights 1 tables 0 history 0 handoff 0 0 handed 0 allreduces";

}  // namespace

// The lines of the nominal device: its CPU and its memory's bandwidth, its cache, its storage, its core, its sockets'
// limits. A CPU needs a bandwidth, a cache and one thread, and a core needs a CPU.
TEST(plan_says_the_nominal_device)
{
	const std::string pad = "pad 21.4 22.4 0.4\n", cache = "cache_kib 512\n", core = "core 23926 10536 3080 7500\n";
	const device::DeviceSpec cpu = plan_from(pad + cache).devices.at(0);
	CHECK(cpu.extra_ns_per_op_ns == 21.4 && cpu.extra_ns_per_other_ns == 22.4 && cpu.memory_gbs == 0.4 &&
		cpu.cache_bytes == 512 * 1024);
	CHECK(!cpu.storage.has_duration() && !cpu.core.is_charged() && !cpu.socket_limits.is_given());
	CHECK(refuses("pad 21.4 21.4 0.4 sleep\n" + cache) && refuses("pad 21.4 21.4\n" + cache));
	CHECK(refuses(pad) && refuses("pad 21.4 21.4 0\n" + cache) && refuses("threads 2\n" + pad + cache));
	CHECK(!refuses("threads 2\n"));
	// The threads are part of what the nodes must agree on.
	CHECK(plan_from("threads 2\n").settings.compute_threads == 2 && plan_from("").settings.compute_threads == 1);

	const device::StorageSpec storage = plan_from("storage_mbs 20\nstorage_ms 0.5\n").devices.at(0).storage;
	CHECK(storage.rate_mbs == 20 && storage.latency_ms == 0.5);
	const uint64_t rows_ns = storage.duration_ns(17, 3328);  // a decode step's rows on shard 0 of 14 x 16
	CHECK(rows_ns + 1 >= 8500000 + 166400 && rows_ns <= 8500000 + 166400);
	CHECK(refuses("storage_ms -1\n") && refuses("storage_gb -1\n"));

	const device::CoreCosts costs = plan_from(pad + cache + core).devices.at(0).core;
	CHECK(costs.datagram_in_ns == 23926 && costs.datagram_out_ns == 10536 && costs.instruction_ps == 3080 &&
		costs.message_instructions == 7500 && costs.message_in_ns() == 23926 + 23100 && costs.is_charged());
	CHECK(refuses(core) && refuses(pad + cache + "core 23926 10536 3080\n") &&
		refuses(pad + cache + "core 23926 10536 3080 7500 1\n"));

	const device::SocketLimits limits = plan_from("socket_max 4194304 212992\n").devices.at(0).socket_limits;
	CHECK(limits.max_receive_bytes == 4194304 && limits.max_send_bytes == 212992 && limits.is_given());
	CHECK(refuses("socket_max 4194304\n") && refuses("socket_max 4194304 0\n") && refuses("socket_max 1 1 1\n"));
	CHECK(refuses("host_gbs 40\n"));  // no line of a plan
	const auto node_at = [](const char *port) { return std::format("node 0 127.0.0.1 {}\n", port); };
	CHECK(plan_from(node_at("65535")).node_addresses[0].port == 65535);
	CHECK(refuses(node_at("65536")) && refuses(node_at("0")) && refuses(node_at("-1")));
}

// Each kind of device is the nominal one but for the lines that name the kind, wherever these are. A node is of the
// kind that its own line names. The network's core is the nominal device's, and so are the limits of a requester's
// socket.
TEST(plan_gives_each_node_its_kind_of_device)
{
	const std::string nominal =
		"pad 21.4 21.4 0.4\ncache_kib 512\ncore 23926 10536 3080 7500\nstorage_mbs 20\nstorage_ms 0.5\nmemory 200\n"
		"socket_max 4194304 4194304\n";
	const RunPlan plan = plan_from(
		"device slow pad 21.4 21.4 0.2\ndevice card storage_mbs 10\ndevice slow memory 150\n" + nominal,
		{ "", "slow", "card" });
	CHECK(plan.devices.kinds.size() == 3 && plan.devices.kind_or_nominal(0) == 0 &&
		plan.devices.kinds[plan.devices.kind_or_nominal(1)].name == "slow" &&
		plan.devices.kinds[plan.devices.kind_or_nominal(2)].name == "card");
	const device::DeviceSpec &every = plan.devices.at(0), &slow = plan.devices.at(1), &card = plan.devices.at(2);
	CHECK(every.memory_gbs == 0.4 && every.memory_bytes == 200ull << 20 && every.storage.rate_mbs == 20);
	CHECK(slow.memory_gbs == 0.2 && slow.memory_bytes == 150ull << 20 && slow.storage.rate_mbs == 20 &&
		slow.core.datagram_in_ns == 23926 && slow.cache_bytes == 512 * 1024);
	CHECK(card.memory_gbs == 0.4 && card.memory_bytes == 200ull << 20 && card.storage.rate_mbs == 10 &&
		card.storage.latency_ms == 0.5);
	CHECK(plan.network.core.datagram_in_ns == 23926 && plan.devices.nominal().memory_gbs == 0.4 &&
		plan.devices.nominal().socket_limits.max_receive_bytes == 4194304);

	const device::Devices alone = plan_from(nominal).devices;
	CHECK(alone.kinds.size() == 1 && alone.kind_by_node.empty() && &alone.at(0) == &alone.kinds[0].spec);

	CHECK(refuses(nominal, { "slow" }));  // no line says what it is
	CHECK(refuses("device slow\n" + nominal) && refuses("device slow graph_cap 8\n" + nominal) &&
		refuses("device slow link_up_mbit 8\n" + nominal));  // not a line of a device's
	CHECK(refuses("device nominal memory 100\n" + nominal));     // the nominal device's lines have no name
	CHECK(refuses("device slow pad 21.4 21.4 0\n" + nominal) && refuses("device slow storage_ms -1\n" + nominal));
	CHECK(refuses("device slow memory 100\n" + nominal, { "slow more" }));
}

// A line says what its name is for, and no word after that.
TEST(plan_refuses_a_line_with_a_word_too_many)
{
	CHECK(!refuses("threads 1\nstorage_ms 1\nset chunk_len 8\nlink_loss 0\ncalibrated on a host, in words\n"));
	CHECK(refuses("threads 1 2\n") && refuses("storage_ms 1 1\n") && refuses("set chunk_len 8 9\n"));
	CHECK(refuses("link_loss 0 0\n") && refuses("dir /tmp /var\n") &&
		refuses("device slow memory 100 200\n", { "slow" }));
}

// Every node has an address, which its line says. A plan that leaves a node out, or names one that the layout does not
// have, is refused.
TEST(plan_says_an_address_for_each_node)
{
	const RunPlan plan = plan_from("", { "", "" });
	CHECK(plan.node_addresses.size() == 2 && plan.node_addresses[1].ip == loopback &&
		plan.node_addresses[1].port == 9001);
	CHECK(refuses("layout 1 1 2\n") && refuses("node 1 127.0.0.1 9001\n"));
	CHECK(refuses("node 0 127.0.0.1\n") && refuses("node 0 127.0.0.1 0\n"));
}

// A plan of a device's lines has the device, and the default network.
TEST(device_lines_in_a_plan_are_the_device)
{
	std::string text;
	for (const std::string &line : device::device_lines(*device::find_device("duo256m"), {}))
		text += line + "\n";
	const RunPlan plan = plan_from(text);
	const device::DeviceSpec &read = plan.devices.at(0), spec = device::make_duo256m();
	CHECK(read.memory_gbs == spec.memory_gbs && read.cache_bytes == spec.cache_bytes &&
		read.memory_bytes == 200ull << 20 && read.socket_limits.max_receive_bytes == 4194304);
	CHECK(read.storage.rate_mbs == spec.storage.rate_mbs && read.storage.latency_ms == spec.storage.latency_ms &&
		read.storage.size_gb == spec.storage.size_gb && read.storage.size_bytes() == 32000000000ull);
	CHECK(read.core.datagram_in_ns == spec.core.datagram_in_ns &&
		read.core.datagram_out_ns == spec.core.datagram_out_ns &&
		read.core.instruction_ps == spec.core.instruction_ps &&
		read.core.message_instructions == spec.core.message_instructions);
	CHECK(plan.graph_cap == 16ull << 20 && plan.network.loss == 0.001);
}

// The network's lines, and their defaults. They are no settings. The settings that follow from them do so unless a set
// line says otherwise: a value is asked for again after two of the longest one-way delays and a tick, the uplink has
// the link's rate, and the window is two round trips of it.
TEST(plan_says_the_network_and_what_follows_from_it)
{
	const auto window_bytes = [](const RunPlan &plan) {
		return make_timing(plan.settings).window_bytes(make_group_config(plan.settings, {}).link);
	};
	const RunPlan slow =
		plan_from("link_up_mbit 2.5\nlink_down_mbit 7\nlink_delay_ms 5\nlink_jitter_ms 1\nlink_loss 0.01\n");
	CHECK(slow.network.up_mbit == 2.5 && slow.network.down_mbit == 7 && slow.network.delay_ms == 5 &&
		slow.network.jitter_ms == 1 && slow.network.loss == 0.01);
	CHECK(slow.settings.one_way_delay_ms == 5 + 2 && slow.settings.up_mbit == 2.5 &&
		window_bytes(slow) == 64 * 1024);
	const RunPlan unsaid = plan_from("");
	CHECK(unsaid.network.up_mbit == 20 && unsaid.network.down_mbit == 100 && unsaid.network.delay_ms == 20 &&
		unsaid.network.jitter_ms == 2 && unsaid.network.loss == 0.001);
	CHECK(unsaid.settings.one_way_delay_ms == 20 + 4 && unsaid.settings.up_mbit == 20 &&
		window_bytes(unsaid) == 256 * 1024);
	CHECK(plan_from("link_delay_ms 5\nset one_way_delay_ms 100\n").settings.one_way_delay_ms == 100);
	CHECK(refuses("link_up_mbit 0\n") && refuses("link_down_mbit 0\n") && refuses("link_mbit 100\n"));
	CHECK(refuses("set link_up_mbit 10\n"));
}

// What a plan says of its model, which a requester does not open: the stages whose layers read a table (stage 0 if no
// line says), how many tokens there are, and the shape of each stage, once a stage.
TEST(plan_says_its_models_tables_tokens_and_shape)
{
	CHECK(plan_from("").layout.table_stages == std::vector<int>{ 0 } &&
		plan_from("tables 0\n").layout.table_stages == std::vector<int>{ 0 } &&
		plan_from("tables none\n").layout.table_stages.empty());
	CHECK(refuses("tables 1\n") && refuses("tables 0,0\n") && refuses("tables x\n"));  // (the layout has one stage)

	const RunPlan counted = plan_from("vocab 1000\n"), uncounted = plan_from("");
	CHECK(counted.has_tokens({ 0, 999 }) && !counted.has_tokens({ 0, 1000 }) && !counted.has_tokens({ -1 }));
	CHECK(uncounted.has_tokens({ 0, 1000 }) && !uncounted.has_tokens({ -1 }));
	CHECK(refuses("vocab 0\n") && refuses("vocab x\n"));

	CHECK(plan_from("").shape == ModelShape(1));
	const ModelShape shape =
		plan_from("stage 0 weights 1 tables 2 history 3 handoff 4 5 handed 6 allreduces 7 8 9 10\n").shape;
	const ModelShape::StageShape said{ .allreduces = { { 7, 8 }, { 9, 10 } },
		.handoff = { 4, 5 },
		.output_bytes_per_token = 6,
		.row_history_tokens = 3,
		.weights_bytes = 1,
		.tables_bytes = 2 };
	CHECK(shape.stages.entries() == std::vector{ said });
	// a plan of a group that takes snapshots says their bytes, at any position and a position
	const ModelShape::StageShape with_snapshots =
		plan_from("stage 0 weights 1 tables 2 history 3 handoff 4 5 handed 6 snapshot 11 12 allreduces 7 8\n")
			.shape.stages[0];
	CHECK(with_snapshots.snapshot_bytes == 11 && with_snapshots.snapshot_position_bytes == 12 &&
		with_snapshots.allreduces.size() == 1 && with_snapshots.output_bytes_per_token == 6);
	CHECK(refuses("stage 0 weights 1 tables 2 history 3 handoff 4 5 handed 6 snapshot 11 allreduces\n"));
	CHECK(!refuses(stage_0 + "\n") && refuses(stage_0 + "\n" + stage_0 + "\n"));
	CHECK(refuses("stage 1" + stage_0.substr(7) + "\n"));  // no stage of the layout
	CHECK(refuses(stage_0 + " 8\n") && refuses(stage_0.substr(0, stage_0.rfind(' ')) + "\n"));
}

// The first layers of the stages after the first rise, and there is one for each of these stages.
TEST(plan_says_a_division_of_the_layers)
{
	const std::string three_stages = "layout 3 1 1\n";
	CHECK(plan_from(three_stages + "division 4,9\n").division == std::vector<int>({ 4, 9 }));
	CHECK(plan_from(three_stages).division.empty());
	for (const char *first_layers : { "4", "4,9,12", "9,4", "4,4", "0,4", "4,x", "4,,9" })
		CHECK(refuses(three_stages + "division " + first_layers + "\n"), first_layers);
}

TEST(plan_with_a_dilation_needs_the_time_that_the_clocks_agree_at)
{
	const RunPlan plan = plan_from("log_t0 5\ndilation 2\n");
	CHECK(plan.dilation == 2 && plan.log_t0 == 5);
	CHECK(refuses("dilation 2\n") && refuses("log_t0 5\ndilation 0.5\n") && !refuses("dilation 1\n"));
}
