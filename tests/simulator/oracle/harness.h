// A small cluster whose state a test sets by hand, to ask the oracle about it.
#pragma once
#include <algorithm>
#include <cmath>
#include <format>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common/indexed_vector.h"
#include "protocol/base/graph.h"
#include "protocol/serving/log.h"
#include "simulator/oracle/oracle.h"
#include "simulator/oracle/recovery_pace.h"
#include "simulator/oracle/recovery_rates.h"
#include "simulator/run/build.h"
#include "tests/simulator/harness.h"

namespace simulator {

inline bool is_near(double a, double b, double by = 1e-9) { return std::abs(a - b) < by; }

// What these tests call slow. A part due at a bound is slow beyond it, as the oracle judges it. Of the others the
// oracle judges no single one. Here one of them is slow that took more than 1.4 times its due time for steps, or 1.5
// times for copies and cores, and what it may take besides: far enough to tell a due time that follows the rates from
// one that does not.
inline bool is_slow(const MeasuredPart &part)
{
	if (is_due_at_bound(part.part))
		return part.is_over_bound();
	const bool is_of_steps = part.part == RecoveryPart::resumed || part.part == RecoveryPart::prompt ||
		part.part == RecoveryPart::steady;
	return part.has_expected_time() && part.took_s > (is_of_steps ? 1.4 : 1.5) * part.expected_s + part.besides_s;
}

// A line for each slow part: those that are over, those under way, and a shard that is still without a node.
inline std::vector<std::string> find_slow_parts(const RecoveryPace &pace)
{
	std::vector<std::string> slow = pace.find_parts_over_bound();
	for (const MeasuredPart &part : pace.measured_parts())
		if (!is_due_at_bound(part.part) && is_slow(part))
			slow.push_back(describe(part));
	for (const MeasuredPart &part : pace.parts_under_way())
		if (is_slow(part))
			slow.push_back(describe(part));
	return slow;
}

inline std::vector<MeasuredPart> parts_of(const RecoveryPace &pace, RecoveryPart part)
{
	std::vector<MeasuredPart> out;
	for (const MeasuredPart &took : pace.measured_parts())
		if (took.part == part)
			out.push_back(took);
	return out;
}

inline std::string str(const RecoveryPace &pace)
{
	std::string out;
	for (const MeasuredPart &took : pace.measured_parts())
		out += std::format("{} node {} shard {}: {:.2f} s of {:.2f}; ", name_of(took.part), took.node,
			took.shard, took.took_s, took.expected_s);
	return out;
}

inline SimulateOptions with(std::vector<std::string> faults)
{
	SimulateOptions options;
	options.G = 3;
	options.P = 3;
	options.replication = 2;
	options.extra_nodes = 4;
	options.shards_per_node = 3;
	options.n_gen = 40;
	options.device.storage.rate_mbs = 20;
	options.faults = std::move(faults);
	return options;
}

// Rates in round numbers. A node is missed after 4 s, its news reaches all in 1 s, and an ask is answered in 0.5 s. A
// shard has 100 bytes, in ranges of 10. A link sends 10 bytes a second and receives 25. A storage loads a shard in 2 s,
// and has no other limit. A step takes a second on each of the three stages, a quarter of one when it is replayed, and
// nothing else takes time. A node's core is due to be at work a tenth of the time.
inline RecoveryRates round_rates()
{
	RecoveryRates rates;
	rates.timeout_s = 4;
	rates.spread_s = 1;
	rates.first_answer_s = 0.5;
	rates.shard_bytes = 100;
	rates.range_bytes = 10;
	rates.uplink_bytes_per_s = 10;
	rates.downlink_bytes_per_s = 25;
	rates.storage_by_device_kind = { { .bytes_per_s = 0, .load_s = 2 } };
	rates.stage_count = 3;
	rates.token_step.stages.assign(3, { .compute_s = { 1 }, .replay_s = { 0.25 } });
	rates.token_step.head_s = { 0 };
	rates.core_work.always_share = 0.1;
	rates.core_work.asks_share = rates.core_work.asked_share = { 0, 0, 0 };
	rates.chunk_step = rates.token_step;
	return rates;
}

// A cluster in which no event runs. At first every node runs with its home shard loaded and its storage as the layout
// has it, and no step is made. After that the test sets what is true and lets time pass. There are two requests, of 40
// steps of one token each, and one of them goes on.
struct HandSetCluster {
	std::unique_ptr<SimulatedCluster> sim;
	GroundTruth truth;
	RecoveryPace pace;
	std::set<uint32_t> unfinished_requests{ 1 };  // that should make progress

	explicit HandSetCluster(
		const RecoveryRates &rates = round_rates(), const SimulateOptions &options = one_token_a_step({}))
		: sim(build(options, 1)),
		  truth(*sim),
		  pace(truth, rates)
	{
		for (int node = 0; node < sim->env.layout.N; node++) {
			restart(node);
			finish_loading(node);
		}
		look();
	}
	static SimulateOptions one_token_a_step(const std::vector<int> &slow_nodes)
	{
		SimulateOptions options = with({});
		options.slow_nodes = slow_nodes;
		options.requests = 2;
		options.prompt = 1;
		return options;
	}

	// ---- what is true
	void finish_loading(int node)
	{
		FakeCompute &compute = sim->nodes[node].compute;
		compute.shard = sim->env.layout.home_shard(node);
		compute.is_loaded = true;
		compute.is_loading = false;
		pace.on_input_handled(node, false);
	}
	void kill(const std::set<int> &nodes)
	{
		for (int node : nodes)
			sim->power_off(node);
	}
	void restart(int node)  // at once, its storage unchanged
	{
		sim->power_off(node);
		sim->restart(node);
		sim->nodes[node].device.drop_storage_jobs();  // what a start writes, as no event runs
		pace.on_input_handled(node, false);
	}
	void restart_wiped(int node)
	{
		sim->power_off(node);
		sim->wipe_storage(node);
		sim->restart(node);
		sim->nodes[node].device.drop_storage_jobs();
		pace.on_input_handled(node, false);
	}
	void stores(int node, const std::set<int> &shards)
	{
		sim->nodes[node].storage.shards = shards;
		pace.on_input_handled(node, false);
	}
	void is_assigned(int node, const std::set<int> &shards)  // by the layout, and it stores just these
	{
		sim->env.layout.assigned_shards_by_node[node] = shards;
		stores(node, shards);
	}
	// These nodes' KV caches of request 1, all at once, where a step has one token.
	void reach_step(const std::vector<int> &nodes, int32_t step) { reach_position(nodes, step + 1); }
	void reach_position(const std::vector<int> &nodes, int32_t position_count)
	{
		const protocol::RequestId id{ .requester = sim->env.layout.N, .number = 1 };
		sim->env.numbers_in_run[id] = 1;
		const FakeComputeState::FakeKvCache kv_cache{ .position_count = position_count, .request = id };
		for (int node : nodes)
			sim->nodes[node].compute.kv_caches[1] = kv_cache;
		for (int node : nodes)
			pace.on_input_handled(node, true);
	}

	// These nodes' logs hold all that the steps of request 1 up to this one take and give on the node's own stage.
	void log_through(const std::vector<int> &nodes, int32_t last_step)
	{
		const protocol::Layout &layout = sim->env.layout;
		const protocol::RequestId id{ .requester = layout.N, .number = 1 };
		for (int node : nodes) {
			const int shard = layout.home_shard(node);
			for (int32_t step = 0; step <= last_step; step++)
				for (const protocol::ValueName &name : protocol::logged_values(layout, shard,
					     sim->env.graph.step_inputs_outputs(
						     id, sim->env.references.at(1).steps, shard, node, {}, step)))
					sim->nodes[node].storage.logs[{ id, layout.stage(shard) }][name] =
						std::make_shared<const std::vector<char>>();
		}
	}

	// ---- time
	void look(bool feasible = true) { pace.on_second(truth.connected_nodes(), feasible, unfinished_requests); }
	void pass(int second_count, bool feasible = true)
	{
		for (int i = 0; i < second_count; i++) {
			sim->env.queue.now += protocol::Duration::from_s(1);
			look(feasible);
		}
	}

	std::vector<MeasuredPart> measured(RecoveryPart part) const { return parts_of(pace, part); }
	// Exactly one part of this kind was measured, with these times.
	bool measured_once(RecoveryPart part, double took_s, double expected_s) const
	{
		const std::vector<MeasuredPart> said = measured(part);
		return said.size() == 1 && is_near(said[0].took_s, took_s) && is_near(said[0].expected_s, expected_s);
	}
	// Exactly one part is slow, and its report has these words.
	bool only_slow_is(const std::string &said) const
	{
		const std::vector<std::string> all = find_slow_parts(pace);
		return all.size() == 1 && all[0].contains(said);
	}
	std::string str() const
	{
		std::string out = simulator::str(pace);
		for (const std::string &said : find_slow_parts(pace))
			out += "slow: " + said + "; ";
		return out;
	}
};

}  // namespace simulator
