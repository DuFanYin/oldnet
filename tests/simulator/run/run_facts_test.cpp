// Tests of a run's facts (simulator/run/run_facts.h).
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

#include "planning/numbers.h"
#include "simulator/run/run_facts.h"
#include "tests/check.h"
#include "tests/simulator/harness.h"

using namespace protocol;
using namespace simulator;

// The settings' own if that is enough, else the least that the layout allows, here when nodes gossip half as often.
TEST(run_facts_choose_a_failure_timeout_that_the_layout_allows)
{
	SimulateOptions options;  // 20 stages of 16 shards, five nodes on each and one more
	options.G = 20;
	options.P = 16;
	options.replication = 5;
	options.extra_nodes = 1;
	options.shards_per_node = 5;
	const auto broken_premises = [](const RunFacts &facts) {
		return planning::numbers(facts.conditions, planning::chosen_in(facts.settings)).broken_premises;
	};
	const RunFacts usual(options);
	CHECK_EQ(usual.layout.N, 1601);
	CHECK_EQ(usual.settings.failure_timeout_ms, options.settings.failure_timeout_ms);
	CHECK(broken_premises(usual).empty());
	SimulateOptions slower_gossip = options;
	slower_gossip.settings.gossip_interval_ms *= 2;
	const RunFacts slower(slower_gossip);
	CHECK(slower.settings.failure_timeout_ms > options.settings.failure_timeout_ms &&
			broken_premises(slower).empty(),
		std::format("{} ms", slower.settings.failure_timeout_ms));
	slower_gossip.given.insert("set failure_timeout_ms");
	CHECK(!broken_premises(RunFacts(slower_gossip)).empty());
}

// Nodes of other kinds of device (--kind, --slow) are like the others in all that their options do not say.
TEST(run_facts_give_each_node_the_device_of_its_kind)
{
	const SimulateOptions options = with_arguments({},
		{ "--stages", "2", "--shards-per-stage", "2", "--replication", "2", "--extra-nodes", "0",
			"--shards-per-node", "2", "--kind", "old:1,4-5:mem-gbs=0.25,storage-mbs=10", "--storage-ms",
			"2", "--slow", "7", "--mem-mb", "200" });
	const RunFacts facts(options);
	const device::Devices &devices = facts.devices;
	CHECK_EQ(devices.kinds.size(), 3);
	CHECK_EQ(devices.at(0).memory_gbs, 0.5);
	CHECK_EQ(devices.at(0).storage.rate_mbs, 20);
	CHECK_EQ(devices.at(0).storage.latency_ms, 2);
	for (int node : { 1, 4, 5 })
		CHECK(devices.kinds[devices.kind_or_nominal(node)].name == "old" &&
			devices.at(node).storage.rate_mbs == 10 && devices.at(node).storage.latency_ms == 2 &&
			devices.at(node).memory_bytes == 200ull << 20 &&
			devices.slowdown_of(devices.kind_or_nominal(node)).read_ratio == 2 &&
			devices.slowdown_of(devices.kind_or_nominal(node)).op_ratio == 1);
	CHECK_EQ(devices.kinds[devices.kind_or_nominal(7)].name, "slow");
	CHECK_EQ(devices.slowdown_of(devices.kind_or_nominal(7)).read_ratio, 3);
	CHECK_EQ(devices.slowdown_of(devices.kind_or_nominal(7)).op_ratio, 3);
	CHECK_EQ(devices.at(7).storage.rate_mbs, 20);
	const device::CoreCosts &nominal_core = devices.at(0).core, &slow_core = devices.at(7).core;
	CHECK(nominal_core.is_charged());
	CHECK_EQ(slow_core.datagram_in_ns, 3 * nominal_core.datagram_in_ns);
	CHECK_EQ(slow_core.datagram_out_ns, 3 * nominal_core.datagram_out_ns);
	CHECK_EQ(slow_core.instruction_ps, 3 * nominal_core.instruction_ps);
	CHECK_EQ(slow_core.message_instructions, nominal_core.message_instructions);
	for (int node : { 0, 2, 3, 6 })
		CHECK_EQ(devices.kind_or_nominal(node), 0);
	CHECK(describe(options).contains(" kind old:1,4-5:mem-gbs=0.25,storage-mbs=10"), describe(options));
}

// They refuse what no run could use: a bad kind (device/kinds.h), a node of two kinds, a slow node that
// does not exist. Parsing refuses bad values for the nominal device, and its memory speed alone, which would change
// nothing.
TEST(run_facts_refuse_a_kind_of_device_that_no_run_could_use)
{
	const SimulateOptions options = with_arguments({},
		{ "--stages", "2", "--shards-per-stage", "2", "--replication", "2", "--extra-nodes", "0",
			"--shards-per-node", "2" });
	for (const std::vector<std::string> &bad : std::vector<std::vector<std::string>>{ { "--kind", "old:1" },
		     { "--kind", "old:8:mem-mb=100" }, { "--kind", "old:1:slow=2" }, { "--kind", "old:1:mem-gbs=0" },
		     { "--kind", "old:1:mem-mb=100", "--slow", "1" }, { "--slow", "8" } }) {
		const SimulateOptions refused = with_arguments(options, bad);
		CHECK_THROWS(RunFacts{ refused }, std::invalid_argument);
	}
	for (const std::vector<std::string> &bad : std::vector<std::vector<std::string>>{
		     { "--mem-gbs", "0.25" }, { "--storage-mbs", "-1" }, { "--mem-mb", "0" }, { "--kind" } }) {
		SimulateOptions refused = options;
		CHECK(!parse(refused, bad), bad[0]);
	}
}
