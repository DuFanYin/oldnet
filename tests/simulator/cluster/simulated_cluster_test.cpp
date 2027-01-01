// Tests of the cluster (simulator/cluster/simulated_cluster.h).
#include <algorithm>
#include <format>
#include <memory>
#include <set>

#include "common/numbers.h"
#include "common/time.h"
#include "simulator/oracle/ground_truth.h"
#include "simulator/oracle/oracle.h"
#include "simulator/run/build.h"
#include "simulator/run/run.h"
#include "simulator/run/run_rates.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// 3 stages of 3 shards and 22 nodes, with one request at 1 s.
SimulateOptions one_request(const char *fault)
{
	SimulateOptions options = small_layout(20);
	options.requests = 1;
	options.gap_after_start_s = -1;
	options.faults = { fault };
	return options;
}

// The same with a second request at 6 s.
SimulateOptions two_requests(const char *fault)
{
	SimulateOptions options = one_request(fault);
	options.requests = 2;
	options.gap_after_start_s = 5;
	return options;
}

// The most that any node had after an input.
struct MaxSeen final : ClusterWatcher {
	explicit MaxSeen(const SimulatedCluster &run)
		: cluster(run)
	{
	}
	void on_input_handled(int node, const NodeState &) override
	{
		const Node &protocol_node = *cluster.nodes[node].device.node;
		max_asked_names = std::max(max_asked_names, protocol_node.fetcher().asked_name_count());
		max_unwritten_steps = std::max(max_unwritten_steps, protocol_node.logs().count_unwritten_steps());
	}
	void on_second() override {}

	const SimulatedCluster &cluster;
	size_t max_asked_names = 0;
	int max_unwritten_steps = 0;
};

}  // namespace

// Two stages of one shard, with three nodes each (0, 2, 4 and 1, 3, 5). Each storage holds the shard of its own node.
// Nodes 1 and 3 are killed while node 5 is stopped. Then a node of shard 0 goes to shard 1, and pulls the weights from
// node 5, the only storage that has them, once that is back.
TEST(simulated_cluster_is_feasible_by_what_the_storages_hold)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.replication = 3;
	options.extra_nodes = 0;
	options.shards_per_node = 1;
	options.n_gen = 60;
	options.faults = { "stop:5@10-30" };
	const std::unique_ptr<SimulatedCluster> sim = build(options, 1);
	const GroundTruth truth(*sim);
	sim->run_until(Time::from_s(10));
	CHECK_EQ(sim->present_nodes(), (std::set<int>{ 0, 1, 2, 3, 4, 5 }));
	CHECK(sim->is_feasible(sim->present_nodes()));
	CHECK(sim->is_feasible({ 0, 5 }));      // as few as possible
	CHECK(!sim->is_feasible({ 0, 2 }));     // as many, but shard 1 is in no storage
	CHECK(!sim->is_feasible({ 0, 2, 4 }));  // more nodes, but shard 1 is in no storage
	CHECK_EQ(sim->count_unstored_shards({ 0, 2, 4 }), 1);
	sim->power_off(1);
	sim->power_off(3);
	CHECK_EQ(sim->present_nodes(), (std::set<int>{ 0, 2, 4, 5 }));
	sim->run_until(Time::from_s(80));
	int moved = no_node;
	for (int node : { 0, 2, 4 })
		if (truth.loaded_shard(node) == 1)
			moved = node;
	CHECK(moved != no_node, "no node went to shard 1");
	// The last copy of shard 1 is now the one that was pulled, by a node whose home is shard 0. The three nodes can
	// compute.
	sim->power_off(5);
	CHECK_EQ(sim->present_nodes(), (std::set<int>{ 0, 2, 4 }));
	CHECK(sim->is_feasible(sim->present_nodes()));
	// Among these three nodes, the last copy of shard 0 is on the node that has left it. They can compute.
	sim->restart(3);
	CHECK(sim->is_feasible({ moved, 3, 5 }));
	// Without the tables that stage 0 reads they cannot, though every shard is stored.
	sim->nodes[moved].storage.tables.clear();
	CHECK(!sim->is_feasible({ moved, 3, 5 }));
	CHECK_EQ(sim->count_unstored_shards({ moved, 3, 5 }), 0);
	CHECK(sim->is_feasible(sim->present_nodes()));  // the others of shard 0 hold the tables
}

// There are two stages of one shard, with nodes 0 and 2 on the first and 1 and 3 on the second. Each storage holds its
// own shard.
TEST(simulated_cluster_can_lose_a_node_or_only_its_storage_or_memory)
{
	using Loss = SimulatedCluster::LossKind;
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.replication = 2;
	options.extra_nodes = 0;
	options.shards_per_node = 1;
	const std::unique_ptr<SimulatedCluster> cluster = build(options, 1);
	cluster->run_until(Time::from_s(0.5));
	const std::set<int> one_of_each{ 0, 1 }, both_of_one{ 0, 2 }, all{ 0, 1, 2, 3 };
	for (const Loss loss : { Loss::node, Loss::storage, Loss::memory }) {
		CHECK(cluster->can_lose({}, loss));
		CHECK(cluster->can_lose({ 4 }, loss));  // a requester, which computes nothing
		CHECK(cluster->can_lose(one_of_each, loss));
	}
	CHECK(!cluster->can_lose(both_of_one, Loss::node));
	CHECK(!cluster->can_lose(both_of_one, Loss::storage));
	CHECK(cluster->can_lose(all, Loss::memory));

	// What is not written is lost with the memory.
	FakeStorage &first = cluster->nodes[0].storage, &third = cluster->nodes[2].storage;
	first.unwritten_weights = { 0 };
	CHECK(cluster->can_lose({ 0 }, Loss::memory));
	CHECK(cluster->can_lose({ 2 }, Loss::memory));
	CHECK(!cluster->can_lose({ 0, 2 }, Loss::storage));
	third.unwritten_weights = { 0 };
	CHECK(!cluster->can_lose({ 0, 2 }, Loss::memory));
	first.unwritten_weights = third.unwritten_weights = {};

	// The same for the tables.
	third.tables.clear();
	CHECK(!cluster->can_lose({ 0 }, Loss::node));
	CHECK(!cluster->can_lose({ 0 }, Loss::storage));
	CHECK(cluster->can_lose({ 0 }, Loss::memory));
	first.unwritten_tables = { 0 };
	CHECK(!cluster->can_lose({ 0 }, Loss::memory));

	// One storage holds everything that is needed. Its node alone is too few. With the others back it is enough,
	// though their storages are empty.
	FakeStorage &fourth = cluster->nodes[3].storage;
	fourth.shards = { 0, 1 };
	fourth.tables = { 0, 1 };
	CHECK(!cluster->can_lose({ 0, 1, 2 }, Loss::node));
	CHECK(cluster->can_lose({ 0, 1, 2 }, Loss::storage));
}

// Nodes 0 and 2 of the same cluster are on shard 0.
TEST(simulated_cluster_can_lose_a_node_while_another_will_come_back)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.replication = 2;
	options.extra_nodes = 0;
	options.shards_per_node = 1;
	const auto can_lose_after = [&](const char *fault) {
		options.faults = { fault };
		const std::unique_ptr<SimulatedCluster> cluster = build(options, 1);
		cluster->run_until(Time::from_s(3));
		CHECK(cluster->will_be_there(1));
		CHECK_EQ(cluster->will_be_there(0), cluster->can_lose({ 2 }, SimulatedCluster::LossKind::node), fault);
		return cluster->will_be_there(0);
	};
	for (const char *ends : { "restart:0@2-9", "cut:0@2-9", "stop:0@2-9", "freeze:0@2-9" })
		CHECK(can_lose_after(ends), ends);
	for (const char *never_ends : { "kill:0@2", "cut:0@2" })
		CHECK(!can_lose_after(never_ends), never_ends);
}

TEST(simulated_cluster_requester_stopped_briefly_goes_on_with_its_request)
{
	// It stops between two tokens and has asked for the next one by then. So that token arrives while it is
	// stopped.
	const std::unique_ptr<SimulatedCluster> sim = build(one_request("stop:r0@10.5-12.5"), 1);
	const Requester &requester = *sim->process_of_request(1);
	sim->run_until(Time::from_s(10.5));
	const int had = requester.tokens().tokens.size();
	CHECK(had > 2);
	CHECK(sim->has_process(22));
	CHECK(!sim->is_running(22));
	sim->run_until(Time::from_s(12.4));
	CHECK_EQ(requester.tokens().tokens.size(), had);
	CHECK(!sim->requester(22).waiting_datagrams.empty());
	// It was stopped for less than the failure timeout, so its request goes on.
	sim->run_until(Time::from_s(16.5));
	CHECK(sim->is_running(22));
	CHECK(sim->requester(22).waiting_datagrams.empty());
	CHECK(requester.tokens().tokens.size() > had + 1);
	CHECK_EQ(sim->moments.count_of(Decision::begin), 1);
}

// What waits for a stopped endpoint was delivered when it arrived. What arrives for a frozen node is lost.
TEST(simulated_cluster_counts_a_datagram_once)
{
	for (const int stopped : { 4, 22 }) {
		const char *fault = stopped == 22 ? "stop:r0@10.5-60" : "stop:4@3-60";
		const std::unique_ptr<SimulatedCluster> sim = build(one_request(fault), 1);
		sim->run_until(Time::from_s(12.4));
		const bool has_waiting = stopped == 22 ? !sim->requester(22).waiting_datagrams.empty()
						       : !sim->nodes[4].device.waiting_datagrams.empty();
		CHECK(has_waiting, fault);
		const uint64_t delivered = sim->delivered_count;
		sim->resume(stopped);
		CHECK_EQ(sim->delivered_count, delivered, fault);
	}
	const std::unique_ptr<SimulatedCluster> frozen = build(one_request("freeze:4@3-60"), 1);
	frozen->run_until(Time::from_s(12));
	const uint64_t lost = frozen->network.lost_count;
	CHECK(frozen->nodes[4].device.waiting_datagrams.empty() && lost > 0);
}

TEST(simulated_cluster_requester_stopped_before_its_request_starts_it_later)
{
	const std::unique_ptr<SimulatedCluster> sim = build(one_request("stop:r0@0.5-10"), 1);
	const Requester &requester = *sim->process_of_request(1);
	sim->run_until(Time::from_s(9.9));
	CHECK(!requester.has_started());
	CHECK_EQ(sim->moments.count_of(Decision::begin), 0);
	for (const SimulatedNode &node : sim->nodes)
		CHECK(!node.device.knows_requester(22), node.device.name());
	sim->run_until(Time::from_s(80), [&] { return requester.has_all_tokens(); });
	CHECK(requester.has_all_tokens());
	CHECK_EQ(requester.started_at().ns(), common::s_to_ns(10));
}

// The first requester is stopped before its request starts, and killed while it is. The second request starts
// gap_after_done_s after the first is over, or at its own time.
TEST(simulated_cluster_starts_the_next_request_after_one_that_never_started)
{
	for (const bool is_at_a_fixed_time : { true, false }) {
		SimulateOptions options = two_requests("stop:r0@0.5-20");
		options.faults.push_back("kill:r0@7");
		if (!is_at_a_fixed_time)
			options.gap_after_start_s = -1;
		const std::unique_ptr<SimulatedCluster> sim = build(options, 1);
		sim->run_until(Time::from_s(80), [&] { return sim->process_of_request(2)->has_all_tokens(); });
		CHECK(!sim->process_of_request(1)->has_started());
		CHECK(sim->process_of_request(2)->has_all_tokens());
		const double starts_s = is_at_a_fixed_time ? 6 : 7 + options.gap_after_done_s;
		CHECK_EQ(sim->process_of_request(2)->started_at().ns(), common::s_to_ns(starts_s));
	}
}

// A requester is cut off together with 8 of the 22 nodes, but it counts on 9 to write its request:
// min(required_writers, S).
TEST(simulated_cluster_requester_is_accepted_only_by_enough_writers)
{
	const std::unique_ptr<SimulatedCluster> sim = build(one_request("cut:0-7,r0@0.5-20"), 1);
	const Requester &requester = *sim->process_of_request(1);
	sim->run_until(Time::from_s(19));
	int writer_count = 0;
	for (const SimulatedNode &node : sim->nodes)
		writer_count += node.device.node->request_headers().report_for(requester.request_id().requester) ==
			RequestReport{ requester.request_id(), 0 };
	CHECK(requester.request_id());
	CHECK_EQ(writer_count, 8);
	CHECK(!requester.is_accepted());
	CHECK(requester.tokens().tokens.empty());
	sim->run_until(Time::from_s(80), [&] { return requester.has_all_tokens(); });
	CHECK(requester.is_accepted());
	CHECK(requester.has_all_tokens());
}

TEST(simulated_cluster_requester_asks_a_second_request_under_a_new_number)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 1;
	options.replication = 2;
	options.extra_nodes = 1;
	options.shards_per_node = 2;
	options.n_gen = 4;
	options.requests = 2;
	options.one_requester = true;
	const std::unique_ptr<SimulatedCluster> sim = build(options, 1);
	const int endpoint = sim->env.layout.N;
	CHECK_EQ(sim->requesters.size(), 1);
	CHECK_EQ(sim->network.endpoint_count(), endpoint + 1);
	sim->run_until(Time::from_s(120), [&] { return sim->process_of_request(2)->has_all_tokens(); });
	// It used number 2 to say that it had every token of the first.
	const Requester &first = *sim->process_of_request(1), &second = *sim->process_of_request(2);
	CHECK_EQ(first.request_id(), (RequestId{ endpoint, 1 }));
	CHECK_EQ(second.request_id(), (RequestId{ endpoint, 3 }));
	CHECK_EQ(sim->env.number_in_run({ endpoint, 3 }), 2);
	CHECK_EQ(sim->env.number_in_run({ endpoint, 2 }), 0);
	for (const uint32_t request : { 1u, 2u }) {
		CHECK_EQ(sim->process_of_request(request)->tokens().tokens, sim->env.references.at(request).tokens,
			std::format("request {}", request));
		CHECK(!sim->is_given_up(request), std::format("request {}", request));
	}
	CHECK(second.started_at() >= first.tokens().arrived_at.back() + Duration::from_s(options.gap_after_done_s));
	CHECK_EQ(sim->moments.count_of(Decision::begin), 2);
}

// The second request begins before the first is done.
TEST(simulated_cluster_requester_gives_up_the_first_request_for_the_second)
{
	SimulateOptions options = small_layout(20);
	options.requests = 2;
	options.one_requester = true;
	options.gap_after_start_s = 8;
	const std::unique_ptr<SimulatedCluster> sim = build(options, 1);
	sim->run_until(Time::from_s(8.9));
	const Requester &first = *sim->process_of_request(1), &second = *sim->process_of_request(2);
	const int had = first.tokens().tokens.size();
	CHECK(had > 0);
	CHECK(had < 20);
	CHECK(!sim->is_given_up(1));
	CHECK(!second.has_started());
	sim->run_until(Time::from_s(30));
	CHECK(sim->is_given_up(1));
	CHECK(!sim->is_given_up(2));
	CHECK(second.has_started());
	CHECK_EQ(sim->requester(22).current_request_index, 1);
	CHECK(first.tokens().tokens.size() <= had + 1);
}

// A requester is killed 10 ms after its first words left, while they are on their way. A node that takes them knows its
// address from then on.
TEST(simulated_cluster_hears_the_last_words_of_a_requester_that_is_gone)
{
	const std::unique_ptr<SimulatedCluster> sim = build(one_request("kill:r0@1.01"), 1);
	const auto count_that_know_it = [&] {
		return std::ranges::count_if(
			sim->nodes, [](const SimulatedNode &node) { return node.device.knows_requester(22); });
	};
	sim->run_until(Time::from_s(1.015));
	CHECK(!sim->has_process(22));
	CHECK_EQ(count_that_know_it(), 0);
	sim->run_until(Time::from_s(1.05));
	CHECK(count_that_know_it() > 0);
}

// The nodes compute that request to its last token, keep it, and go on to the next one. The oracle asks for no end of a
// request that nobody will report as ended.
TEST(simulated_cluster_finishes_the_request_of_a_requester_that_is_killed)
{
	const SimulateOptions options = two_requests("kill:r0@10");
	const RunFacts facts(options);
	const std::unique_ptr<SimulatedCluster> sim = build(facts, 1);
	const RecoveryRates rates = rates_of(facts);
	Oracle oracle(*sim, recovery_bound_of(facts, rates), rates);
	sim->watcher = &oracle;
	sim->run_until(Time::from_s(100));
	CHECK(!sim->has_process(22));
	CHECK(sim->process_of_request(2)->has_all_tokens());
	CHECK(!sim->process_of_request(1)->has_all_tokens());
	CHECK_EQ(sim->moments.count_of(Decision::begin), 2);
	CHECK_EQ(sim->moments.count_of(Decision::put_off), 0);
	CHECK(oracle.find_unreleased_state().empty());
	CHECK(oracle.verify().problems.empty());
	const RequestId first = sim->process_of_request(1)->request_id();
	for (const SimulatedNode &node : sim->nodes) {
		const RequestHeaders &headers = node.device.node->request_headers();
		CHECK(headers.is_in_storage(request_name(first)), node.device.name());
		// Every token is written.
		CHECK(!headers.is_unfinished(first), node.device.name());
		CHECK(!oracle.truth.is_known_to(2, { node.device.id }), node.device.name());
	}
}

// A run is held to its budget by this maximum and the next (run.cpp). If one were not kept, that check would always
// pass.
TEST(simulated_cluster_keeps_the_max_of_names_a_node_asked_for)
{
	const std::unique_ptr<SimulatedCluster> cluster = build(one_request("kill:4@10"), 1);
	MaxSeen seen(*cluster);
	cluster->watcher = &seen;
	cluster->run_until(Time::from_s(80), [&] { return cluster->process_of_request(1)->has_all_tokens(); });
	CHECK(cluster->process_of_request(1)->has_all_tokens());
	CHECK(seen.max_asked_names > 1);
	CHECK_EQ(cluster->max_asked_names, seen.max_asked_names);
	size_t asked_name_count_at_the_end = 0;
	for (const SimulatedNode &node : cluster->nodes)
		asked_name_count_at_the_end =
			std::max(asked_name_count_at_the_end, node.device.node->fetcher().asked_name_count());
	CHECK(asked_name_count_at_the_end < seen.max_asked_names);
}

// The storages here are so slow that a node goes on before the step it made is written.
TEST(simulated_cluster_keeps_the_max_of_unwritten_steps_of_a_node)
{
	SimulateOptions options = one_request("kill:4@10");
	options.device.storage.rate_mbs = 1;
	const std::unique_ptr<SimulatedCluster> cluster = build(options, 1);
	MaxSeen seen(*cluster);
	cluster->watcher = &seen;
	cluster->run_until(Time::from_s(200), [&] { return cluster->process_of_request(1)->has_all_tokens(); });
	CHECK(cluster->process_of_request(1)->has_all_tokens());
	CHECK(seen.max_unwritten_steps > 1);
	CHECK_EQ(cluster->max_unwritten_steps, seen.max_unwritten_steps);
	cluster->run_until(cluster->env.queue.now + Duration::from_s(20));
	for (const SimulatedNode &node : cluster->nodes)
		CHECK_EQ(node.device.node->logs().count_unwritten_steps(), 0, node.device.name());
}

}  // namespace simulator
