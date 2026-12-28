// Tests of GroundTruth (simulator/oracle/ground_truth.h) on runs that are stopped midway: how far the request and each
// KV cache are, and which things show it; which nodes are connected under which cuts; and which request is to be
// computed.
#include <format>
#include <memory>
#include <vector>

#include "simulator/oracle/ground_truth.h"
#include "simulator/run/build.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// The small layout: nodes 4 and 13 are on shard 4, nodes 8 and 17 on shard 8. The prompt has 20 tokens (steps 0 to 2),
// and n_gen more are produced.
std::unique_ptr<SimulatedCluster> cluster(int n_gen) { return build(small_layout(n_gen), 1); }

const RequestId request_1{ 22, 1 };

}  // namespace

// At 12 s some seven tokens are produced.
TEST(ground_truth_follows_a_request_as_it_is_computed)
{
	const std::unique_ptr<SimulatedCluster> sim = cluster(40);
	const GroundTruth truth(*sim);
	CHECK(truth.connected_nodes().empty());  // no node has started
	sim->run_until(500000000ULL);
	CHECK(truth.connected_nodes().size() == 22, std::format("{} nodes", truth.connected_nodes().size()));
	CHECK(!truth.is_known_to(1, truth.connected_nodes()) &&
			truth.last_step_replayable(1, truth.connected_nodes()) == no_step,
		std::format("step {}", truth.last_step_replayable(1, truth.connected_nodes())));
	// Every node was told the request, and none has computed a chunk of its prompt: known, but no step made.
	sim->run_until(2300000000ULL);
	CHECK(sim->nodes[6].device.node->lane().record().has_request &&
			truth.kv_cache_step(6, 1) == before_first_step &&
			truth.last_step_replayable(1, truth.connected_nodes()) == before_first_step,
		std::format("step {}", truth.last_step_replayable(1, truth.connected_nodes())));
	sim->run_until(12000000000ULL);
	const std::vector<int> all = truth.connected_nodes();
	// Node 21 is the third on shard 3, with nodes 3 and 12.
	CHECK(truth.loaded_shard(21) == 3 && truth.current_shard(21) == 3 && truth.loaded_shard(3) == 3 &&
		truth.loaded_shard(12) == 3 && truth.loaded_shard(13) == 4 && truth.current_shard(13) == 4);
	const int32_t token_count = (int32_t)sim->process_of_request(1)->tokens().tokens.size(),
		      last_step = truth.last_produced_step(1, all);
	CHECK(all.size() == 22 && truth.is_known_to(1, all) && token_count > 3 && last_step >= token_count + 1 &&
			last_step <= token_count + 3,
		std::format("step {}, {} tokens", last_step, token_count));
	CHECK(truth.kv_cache_step(4, 1) >= last_step - 1 && truth.kv_cache_step(4, 2) == before_first_step);
	// Without the last stage's nodes, the others' tokens show the steps made. The last stage's nodes alone show
	// them too. No nodes show nothing.
	std::vector<int> others;
	for (int node : all)
		if (node % 9 < 6)
			others.push_back(node);
	CHECK(truth.is_known_to(1, others) && truth.last_step_replayable(1, others) <= last_step &&
		truth.last_step_replayable(1, { 6, 7, 8 }) >= last_step - 1);
	CHECK(truth.last_step_replayable(1, {}) == no_step);
}

// Only one node is left, on the last stage. Each thing it has shows on its own how far the request is made: its KV
// cache; its stage's log, but only to last_step_replayable; and a token in the header's log, written or being written.
TEST(ground_truth_finds_the_last_step_from_each_source_alone)
{
	const std::unique_ptr<SimulatedCluster> sim = cluster(40);
	const GroundTruth truth(*sim);
	sim->run_until(20000000000ULL);
	SimulatedNode &node = sim->nodes[6];
	FakeStorage &storage = node.storage;
	storage.unwritten_logs.clear();
	const int32_t step = truth.kv_cache_step(6, 1);
	auto stage_log = storage.logs.extract(LogId{ request_1, 2 });
	std::erase_if(storage.logs.at(header_log_id(request_1)),
		[](const auto &value) { return value.first.kind != ValueKind::request; });
	CHECK(step > 5 && truth.last_produced_step(1, { 6 }) == step);
	node.compute.kv_caches.clear();
	CHECK(truth.last_produced_step(1, { 6 }) == before_first_step);
	CHECK(truth.last_step_replayable(1, { 6 }) == before_first_step);
	storage.logs.insert(std::move(stage_log));
	CHECK(truth.last_produced_step(1, { 6 }) == before_first_step);
	CHECK(truth.last_step_replayable(1, { 6 }) >= step - 1);
	storage.unwritten_logs[header_log_id(request_1)][token_name(request_1, 5)] = {};
	CHECK(truth.last_produced_step(1, { 6 }) == 5);
}

// The connected nodes: all; the larger side of a cut; all but one that is stopped; and none, when two running nodes are
// cut from each other but both reach the rest.
TEST(ground_truth_connects_nodes_by_cuts_and_stops)
{
	const std::unique_ptr<SimulatedCluster> sim = cluster(40);
	const GroundTruth truth(*sim);
	sim->run_until(1000000000ULL);
	CHECK(truth.connected_nodes().size() == 22 && truth.is_connected_to(22, truth.connected_nodes()));
	const int half_cut = sim->add_cut({ 0, 1, 2, 3, 22 }, {});
	CHECK(truth.connected_nodes().size() == 18 && truth.connected_nodes().front() == 4 &&
		!truth.is_connected_to(22, truth.connected_nodes()) && truth.is_connected_to(22, { 0, 1 }));
	sim->remove_cut(half_cut);
	sim->stop(5);
	CHECK(truth.connected_nodes().size() == 21);
	sim->resume(5);
	const int pair_cut = sim->add_cut({ 0 }, { 1 });
	CHECK(truth.connected_nodes().empty());
	sim->stop(1);
	CHECK(truth.connected_nodes().size() == 21);
	sim->resume(1);
	sim->remove_cut(pair_cut);
	const int one_way_cut = sim->add_cut({ 0 }, { 1 }, { .is_oneway = true });
	CHECK(truth.connected_nodes().empty());
	sim->remove_cut(one_way_cut);
	CHECK(truth.connected_nodes().size() == 22);
}

// An endpoint is connected to nodes only if they reach each other both ways.
TEST(ground_truth_connects_only_what_reaches_each_other_both_ways)
{
	const std::unique_ptr<SimulatedCluster> sim = cluster(40);
	const GroundTruth truth(*sim);
	sim->run_until(1000000000ULL);
	CHECK(truth.is_connected_to(22, { 0, 1 }));
	const int from_node = sim->add_cut({ 0 }, { 22 }, { .is_oneway = true });
	CHECK(!truth.is_connected_to(22, { 0, 1 }));
	CHECK(truth.is_connected_to(22, { 1 }));
	sim->remove_cut(from_node);
	sim->add_cut({ 22 }, { 0 }, { .is_oneway = true });
	CHECK(!truth.is_connected_to(22, { 0, 1 }));
}

// Nothing is to be computed before a storage has the request. Then it is that request, until a node has every token.
// Then it is nothing again, and once the requester has the tokens too, every storage says that the request ended.
TEST(ground_truth_next_request_lasts_until_a_node_has_every_token)
{
	const std::unique_ptr<SimulatedCluster> sim = cluster(4);
	const GroundTruth truth(*sim);
	sim->run_until(500000000ULL);
	CHECK(truth.request_to_compute(truth.connected_nodes()) == 0 && !truth.is_open_on(0, 1) &&
		!truth.is_ended_on(0, 1));
	sim->run_until(60000000000ULL, [&] { return truth.request_to_compute(truth.connected_nodes()) != 0; });
	CHECK(truth.request_to_compute(truth.connected_nodes()) == 1 && truth.is_known_to(1, truth.connected_nodes()));
	sim->run_until(60000000000ULL, [&] { return truth.request_to_compute(truth.connected_nodes()) == 0; });
	for (int node : truth.connected_nodes())
		CHECK(truth.is_open_on(node, 1) && !truth.is_ended_on(node, 1), std::format("node {}", node));
	sim->run_until(60000000000ULL, [&] { return sim->process_of_request(1)->has_all_tokens(); });
	CHECK(sim->process_of_request(1)->has_all_tokens(), "the request is not done in a minute");
	sim->run_until(sim->env.queue.now + 10000000000ULL);
	for (int node = 0; node < sim->env.layout.N; node++)
		CHECK(truth.is_ended_on(node, 1) && !truth.is_open_on(node, 1), std::format("node {}", node));
	CHECK(!truth.is_known_to(1, truth.connected_nodes()));
}

// A requester's latest request counts, whichever storage knows of it. It is to be computed if one of them has the
// request itself, even if another has only its number.
TEST(ground_truth_next_request_goes_by_the_latest_mark_in_any_storage)
{
	SimulateOptions options = small_layout();
	options.requests = 2;
	options.one_requester = true;
	options.gap_after_start_s = 10;
	const std::unique_ptr<SimulatedCluster> sim = build(options, 1);
	const GroundTruth truth(*sim);
	sim->run_until(12000000000ULL);
	const RequestId request_2{ 22, 2 };
	const auto set_mark = [&](int node, const RequestMark &mark) {
		sim->nodes[(size_t)node].storage.logs.clear();
		sim->nodes[(size_t)node].storage.marks = {};
		sim->nodes[(size_t)node].storage.marks.put(mark);
	};
	set_mark(0, { .request = request_1, .first_token_step = 2, .n_gen = 40 });
	set_mark(1, { .request = request_2, .first_token_step = 2, .n_gen = 40 });
	CHECK(truth.request_to_compute({ 0 }) == 1);
	CHECK(truth.request_to_compute({ 0, 1 }) == 2);
	CHECK(truth.request_to_compute({ 1, 0 }) == 2);
	set_mark(0, { .request = request_2 });
	CHECK(truth.request_to_compute({ 0 }) == 0);
	CHECK(truth.request_to_compute({ 0, 1 }) == 2);
	CHECK(truth.request_to_compute({ 1, 0 }) == 2);
}

}  // namespace simulator
