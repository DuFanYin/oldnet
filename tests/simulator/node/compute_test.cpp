// Tests of the made-up compute side (simulator/node/compute.h). If it stopped looking for breaches of the contract of
// ComputeSide (protocol/io/compute.h), no run would show it.
#include <format>
#include <functional>
#include <memory>
#include <print>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/time.h"
#include "simulator/model/fake_values.h"
#include "simulator/run/build.h"
#include "tests/simulator/harness.h"

using namespace protocol;
using namespace simulator;

namespace {

// The compute sides of a small cluster, asked by hand in the protocol's place. There are 2 stages of 2 shards, and node
// N is alone on shard N. Request 1 is the cluster's own, which its requester asks only long after the test is over.
struct DrivenCompute {
	static constexpr uint32_t run_number = 77;
	static constexpr uint32_t request = 1;

	DrivenCompute()
	{
		SimulateOptions options;
		options.G = 2;
		options.P = 2;
		options.replication = 1;
		options.extra_nodes = 0;
		options.shards_per_node = 1;
		options.first_start_s = 1000;
		cluster = build(options, 1);
		cluster->env.numbers_in_run[run.request] = request;
		run_for_ms(1000);
		for (const SimulatedNode &node : cluster->nodes)
			CHECK(node.compute.weights == FakeCompute::Weights::loaded);
	}

	SimulatedNode &node(int id) { return cluster->nodes[id]; }
	void run_for_ms(double ms) { cluster->run_until(cluster->env.queue.now + Duration::from_ms(ms)); }
	void run_until(const std::function<bool()> &is_reached)
	{
		cluster->run_until(cluster->env.queue.now + Duration::from_s(20), is_reached);
		CHECK(is_reached());
	}
	void restart(SimulatedNode &restarted)
	{
		restarted.power_off();
		restarted.start();
	}

	// A step of the request, as the protocol asks it of a node of stage 0.
	StepJob make_job(int32_t step) const
	{
		const RequestSteps &steps = cluster->env.references.at(request).steps;
		StepJob job;
		job.run = run;
		job.step = step;
		job.first_position = steps.first_position(step);
		job.token_count = steps.token_count(step);
		job.yields_token = steps.yields_token(step);
		const std::vector<int32_t> &prompt = cluster->requests[0].process->request().prompt;
		for (int32_t at = job.first_position; at < job.first_position + job.token_count; at++)
			job.tokens.push_back(at < std::ssize(prompt) ? prompt[common::narrow<size_t>(at)] : 0);
		return job;
	}
	// Node 0 computes step 0 up to its first all-reduce.
	void wait_at_first_allreduce()
	{
		node(0).compute.compute_step(make_job(0));
		run_until([&] { return node(0).compute.steps.at(run_number).wait.has_value(); });
	}
	// The partial sums of both shards of stage 0 at that all-reduce.
	std::vector<std::vector<char>> first_partial_sums() const
	{
		const StepJob job = make_job(0);
		const AllreduceBytes &bytes = cluster->env.model.shape.stages[0].allreduces[0];
		const uint64_t running_hash = step_input_hash(job.first_position, job.tokens, 0);
		const size_t tokens = common::narrow<size_t>(job.token_count);
		std::vector<std::vector<char>> partial_sums;
		for (int shard : { 0, 1 })
			partial_sums.push_back(
				make_partial_sum(partial_sum_hash(empty_kv_cache_hash(shard, request), running_hash, 0),
					(bytes.own + bytes.added) * tokens, bytes.own * tokens, 2));
		return partial_sums;
	}
	void give(AllreduceInput &&input)
	{
		node(0).compute.give_allreduce_input(run_number, 0, 0, 0, std::move(input));
	}

	const std::vector<std::string> &reported() const { return cluster->env.record.failed_checks; }
	// This is the only failure reported since the test began.
	void check_reported(const std::string &what) const
	{
		CHECK_EQ(reported().size(), 1, what);
		CHECK_EQ(reported()[0], what);
	}

	const RunId run{ .number = run_number, .request = { .requester = 4, .number = 1 } };
	std::unique_ptr<SimulatedCluster> cluster;
};

}  // namespace

// ---- what it reports of the protocol

TEST(compute_reports_nothing_for_a_correct_step)
{
	DrivenCompute driven;
	driven.wait_at_first_allreduce();
	driven.give(PartialSums(driven.first_partial_sums()));
	driven.run_until([&] { return driven.node(0).compute.steps.empty(); });
	CHECK_EQ(driven.node(0).compute.kv_caches.at(DrivenCompute::run_number).position_count, 8);
	CHECK(driven.reported().empty());
}

// As on a real node, partial sums are added behind the work of the protocol and the kernel.
TEST(compute_adds_partial_sums_once_the_core_is_free)
{
	DrivenCompute driven;
	driven.wait_at_first_allreduce();
	driven.node(0).device.charge_core(common::ms_to_ns(50));
	driven.give(PartialSums(driven.first_partial_sums()));
	driven.run_for_ms(40);
	CHECK(driven.node(0).compute.steps.at(DrivenCompute::run_number).wait);
	driven.run_until([&] { return driven.node(0).compute.steps.empty(); });
	CHECK(driven.reported().empty());
}

TEST(compute_reports_a_kv_cache_that_is_not_the_references)
{
	DrivenCompute driven;
	driven.wait_at_first_allreduce();
	std::vector<std::vector<char>> partial_sums = driven.first_partial_sums();
	partial_sums[1][0] ^= 1;
	driven.give(PartialSums(std::move(partial_sums)));
	driven.run_until([&] { return driven.node(0).compute.steps.empty(); });
	driven.check_reported("node 0: WRONG: request 1 step 0 on shard 0: the KV cache is not the reference's");
}

TEST(compute_reports_a_step_asked_while_its_shard_loads)
{
	DrivenCompute driven;
	driven.restart(driven.node(0));
	CHECK(driven.node(0).compute.weights == FakeCompute::Weights::loading);
	driven.node(0).compute.compute_step(driven.make_job(0));
	driven.check_reported("node 0: WRONG: request 1 step 0 asked of the compute side without its shard loaded");
}

TEST(compute_reports_a_second_step_of_a_run_at_once)
{
	DrivenCompute driven;
	driven.node(0).compute.compute_step(driven.make_job(0));
	CHECK(driven.reported().empty());
	driven.node(0).compute.compute_step(driven.make_job(0));
	driven.check_reported(
		"node 0: WRONG: request 1 step 0 asked of the compute side while a step of it is being computed");
}

TEST(compute_reports_a_step_past_the_last)
{
	DrivenCompute driven;
	const int32_t past_the_last = driven.cluster->env.references.at(DrivenCompute::request).last_step() + 1;
	StepJob job = driven.make_job(past_the_last);
	// Where the KV cache is. Another position would be a second breach.
	job.first_position = 0;
	driven.node(0).compute.compute_step(std::move(job));
	driven.check_reported(std::format(
		"node 0: WRONG: request 1 step {} asked of the compute side beyond its last step", past_the_last));
}

TEST(compute_reports_a_step_that_does_not_go_on_from_its_kv_cache)
{
	DrivenCompute driven;
	StepJob job = driven.make_job(0);
	job.first_position = 5;
	driven.node(0).compute.compute_step(std::move(job));
	driven.run_until([&] { return driven.node(0).compute.steps.at(DrivenCompute::run_number).has_begun; });
	driven.check_reported("node 0: WRONG: request 1 step 0 begins at position 5, the KV cache holds 0");
}

TEST(compute_reports_table_rows_given_to_a_node_that_has_the_tables)
{
	DrivenCompute driven;
	StepJob job = driven.make_job(0);
	job.table_rows.resize(5);
	driven.node(0).compute.compute_step(std::move(job));
	driven.check_reported("node 0: WRONG: request 1 step 0: 5 bytes of table rows given, the step needs 0");
}

TEST(compute_reports_no_table_rows_given_to_a_node_without_the_tables)
{
	DrivenCompute driven;
	SimulatedNode &node = driven.node(0);
	node.storage.tables.clear();
	driven.restart(node);
	driven.run_until([&] { return node.compute.weights == FakeCompute::Weights::loaded; });
	CHECK(!node.compute.are_tables_loaded);
	const StepJob job = driven.make_job(0);
	const uint64_t rows_bytes = driven.cluster->env.config.model.rows_bytes(job.token_count);
	node.compute.compute_step(StepJob(job));
	driven.check_reported(std::format(
		"node 0: WRONG: request 1 step 0: 0 bytes of table rows given, the step needs {}", rows_bytes));
}

TEST(compute_reports_head_rows_asked_while_its_shard_loads)
{
	DrivenCompute driven;
	driven.restart(driven.node(0));
	driven.node(0).compute.compute_head(driven.run, 3, std::vector<char>(8192));
	driven.check_reported(
		"node 0: WRONG: request 1 step 3: the head's rows asked of the compute side without its shard loaded");
}

TEST(compute_reports_head_rows_asked_twice_at_once)
{
	DrivenCompute driven;
	driven.node(0).compute.compute_head(driven.run, 3, std::vector<char>(8192));
	CHECK(driven.reported().empty());
	driven.node(0).compute.compute_head(driven.run, 3, std::vector<char>(8192));
	driven.check_reported(
		"node 0: WRONG: request 1 step 3: the head's rows asked of the compute side while the head of it is being computed");
}

// The nodes of the last stage compute their head rows in their own steps.
TEST(compute_reports_head_rows_asked_of_the_last_stage)
{
	DrivenCompute driven;
	driven.node(2).compute.compute_head(driven.run, 3, std::vector<char>(8192));
	driven.check_reported(
		"node 2: WRONG: request 1 step 3: the head's rows asked of the compute side on the last stage");
}

TEST(compute_reports_partial_sums_of_two_sizes)
{
	DrivenCompute driven;
	driven.wait_at_first_allreduce();
	driven.give(PartialSums({ std::vector<char>(64), std::vector<char>(72) }));
	driven.check_reported(
		"node 0: WRONG: request 1 step 0 all-reduce 0: the partial sums given cannot be added, their sizes are "
		"64, 72");
}

TEST(compute_reports_slices_of_two_sizes)
{
	DrivenCompute driven;
	driven.wait_at_first_allreduce();
	driven.node(0).compute.add_slices(
		driven.run_number, 0, 0, 0, 0, { std::vector<char>(64), std::vector<char>(72) });
	driven.check_reported(
		"node 0: WRONG: request 1 step 0 all-reduce 0: the slices given cannot be slice 0 of one sum, their sizes are "
		"64, 72 and 0 bytes of it are the rank's own");
}

// ---- what it produces

// What the nodes' logs hold of step 2, the prompt's last, and of step 3. A run checks its nodes only against the
// reference, which uses the same functions.
TEST(compute_produces_the_values_written_down)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 2;
	options.replication = 1;
	options.extra_nodes = 0;
	options.shards_per_node = 1;
	options.n_gen = 9;
	FakeModel &model = options.config.model;
	model.allreduce_count = 2;
	model.output_bytes_per_token = 4096;
	model.output_bytes_per_token_with_handoff = 4100;
	model.partial_sum_bytes_per_token = 1024;
	model.own_bytes_per_token = 64;
	model.vocab_size = 1000;
	model.head_input_bytes_per_token = 1024;
	const std::unique_ptr<SimulatedCluster> cluster = build(options, 1);
	const Requester &requester = *cluster->process_of_request(1);
	cluster->run_until(Time::from_s(60), [&] { return requester.tokens().tokens.size() == 6; });
	CHECK_EQ(requester.tokens().tokens, (IndexedVector<int32_t>{ 966, 708, 979, 652, 243, 30 }));

	const RequestId request = requester.request_id();
	struct Written {
		int node;  // a node that has it in its log
		int stage;
		ValueName name;
		uint64_t hash;
	};
	const std::vector<Written> all = {
		{ 0, 0, sum_name(request, 0, 0, 2), 0x84aa5bc0ff43dcc9ULL },
		{ 0, 0, sum_name(request, 0, 0, 3), 0xb06dd63e574cb09dULL },
		{ 0, 0, stage_output_name(request, 0, 2), 0xa604e4426fbbe2c6ULL },
		{ 0, 0, stage_output_name(request, 0, 3), 0x0f7fc9bfffdc7d32ULL },
		{ 0, 0, partial_sum_name(request, 0, handoff_allreduce, 3), 0xe6cbc7ed8feecb2aULL },
		{ 1, 0, partial_sum_name(request, 1, handoff_allreduce, 3), 0x838db6d72d289dc0ULL },
		{ 2, 1, sum_name(request, 0, handoff_allreduce, 3), 0x05182606b92724a5ULL },
		{ 2, 1, sum_name(request, 1, 0, 2), 0x91d559846a2c5305ULL },
		{ 2, 1, sum_name(request, 1, 1, 3), 0xf9eaa70905820fdcULL },
		{ 2, 1, stage_output_name(request, 1, 3), 0xb0fb274a5c1bc7efULL },
		{ 2, 1, sum_name(request, 1, head_allreduce, 3), 0x26f647be4f7c3b14ULL },
	};
	for (const Written &written : all) {
		const auto &log = cluster->nodes[written.node].storage.logs.at(LogId{ request, written.stage });
		CHECK(log.contains(written.name), written.name.str());
		CHECK_EQ(hash_of_bytes(*log.at(written.name)), written.hash, written.name.str());
	}
}

// ---- how long it takes

// As on a real node. The storage is in the first of the snapshot's turns, of 26 ms, when the run ends. The job after it
// takes 200 ms, and would take turns with a read that goes on.
TEST(compute_gives_up_the_read_of_a_snapshot_for_a_run_that_is_over)
{
	DrivenCompute driven;
	SimulatedNode &node = driven.node(0);
	const ValueName snapshot = snapshot_name(driven.run.request, 0, 0, 0);
	node.storage.snapshots[snapshot] = { .bytes = 100 << 20 };
	node.compute.load_kv_cache(driven.run, 1, snapshot);
	driven.run_for_ms(1);
	node.compute.end_run(DrivenCompute::run_number);
	const Time over_at = driven.cluster->env.queue.now;
	Time done_at;
	node.device.add_storage_job(Priority::background, [] { return common::ms_to_ns(200); },
		[&] { done_at = driven.cluster->env.queue.now; });
	driven.run_until([&] { return done_at.is_set(); });
	CHECK(done_at - over_at < Duration::from_ms(230),
		std::format("{:.1f} ms", common::ns_to_ms((done_at - over_at).ns())));
	driven.run_for_ms(6000);
	CHECK(node.compute.kv_caches.empty());
	CHECK(driven.reported().empty());
}

// So a shard asked for while another is read is there after its own read, and at most a turn of the one before.
TEST(compute_gives_up_a_load_for_a_later_one)
{
	DrivenCompute driven;
	SimulatedNode &node = driven.node(0);
	const uint64_t alone_ns =
		node.device.spec.storage.duration_ns(1, driven.cluster->env.model.shape.stages[0].weights_bytes);
	CHECK(alone_ns > common::ms_to_ns(1000));
	node.compute.load_shard(0, 100);
	driven.run_for_ms(200);
	CHECK(node.compute.weights == FakeCompute::Weights::loading);
	const Time asked_at = driven.cluster->env.queue.now;
	node.compute.load_shard(0, 101);
	driven.run_until([&] { return node.compute.weights != FakeCompute::Weights::loading; });
	const uint64_t took_ns = (driven.cluster->env.queue.now - asked_at).ns();
	CHECK(node.compute.weights == FakeCompute::Weights::loaded);
	CHECK(took_ns >= alone_ns && took_ns < alone_ns + common::ms_to_ns(30),
		std::format("{:.1f} ms, alone {:.1f}", common::ns_to_ms(took_ns), common::ns_to_ms(alone_ns)));
	CHECK(driven.reported().empty());
}

// The storage is free of it after at most a turn, and nothing is answered.
TEST(compute_drops_a_load_that_nobody_wants)
{
	DrivenCompute driven;
	SimulatedNode &node = driven.node(0);
	node.compute.load_shard(0, 100);
	driven.run_for_ms(200);
	node.compute.drop_load();
	CHECK(node.compute.weights == FakeCompute::Weights::none);
	const Time dropped_at = driven.cluster->env.queue.now;
	Time done_at;
	node.device.add_storage_job(Priority::extra_copy, [] { return common::ms_to_ns(1); },
		[&] { done_at = driven.cluster->env.queue.now; });
	driven.run_until([&] { return done_at.is_set(); });
	CHECK(done_at - dropped_at < Duration::from_ms(31));
	driven.run_for_ms(6000);
	CHECK(node.compute.weights != FakeCompute::Weights::loaded && driven.reported().empty());
}

// The last stage computes its head rows at the same time as the other shards do, not before them. So with head rows of
// 200 ms a token takes 200 ms more than with none, not 400.
TEST(compute_takes_the_time_the_profile_gives_a_step)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 2;
	FakeModel &model = options.config.model;
	CHECK_EQ(model.step_duration_ms(0), 260);
	CHECK_EQ(model.step_duration_ms(1, 8), 260 + 7 * 13);
	model.stage_read_ms = { 100, 80 };
	model.stage_ops_ms = { 10, 5 };
	model.stage_token_ms = { 8, 7 };
	CHECK_EQ(model.step_duration_ms(0), 110);
	CHECK_EQ(model.step_duration_ms(0, 8), 166);
	CHECK_EQ(model.step_duration_ms(1, 2), 92);
	CHECK_EQ(model.step_duration_ms(0, 8, { .read_ratio = 2 }), 266);
	CHECK_EQ(model.step_duration_ms(0, 8, { .read_ratio = 2, .op_ratio = 3 }), 200 + 3 * 66);
	auto total = [&](double head_ms) {
		SimulateOptions with_head_ms = options;
		with_head_ms.config.model.head_ms = head_ms;
		with_head_ms.n_gen = 9;
		const auto sim = build(with_head_ms, 1);
		sim->run_until(Time::from_s(60),
			[&] { return sim->process_of_request(1) && sim->process_of_request(1)->has_all_tokens(); });
		return common::ns_to_ms(sim->env.queue.now.ns());
	};
	const double more = (total(200) - total(0)) / 9;
	CHECK(more > 190);
	CHECK(more < 230);
}

// Whichever of the two comes last. If a step began with one of them alone, its KV cache would not be the reference's.
// Both stages read tables here, and node 2 has lost those of its own stage and takes the rows of another node.
TEST(compute_begins_a_step_with_both_its_table_rows_and_the_handoff)
{
	SimulateOptions options;
	options.G = 2;
	options.P = 2;
	options.replication = 2;
	options.extra_nodes = 0;
	options.shards_per_node = 4;
	const Settings settings = RunFacts(options).settings;
	Layout layout = RunFacts(options).layout;
	layout.table_stages = { 0, 1 };
	for (const double storage_mbs : { 100.0, 0.5 }) {
		device::DeviceSpec device = options.device;
		device.storage.rate_mbs = storage_mbs;
		SimulatedCluster cluster(layout, settings, device::Devices(device), options.network, options.config, 1);
		SimulatedNode &without_tables = cluster.nodes[2];
		without_tables.storage.tables.erase(1);
		cluster.add_request({ .prompt = { 3, 1, 4, 1, 5 }, .n_gen = 6, .start_s = 1 });
		cluster.run_until(Time::from_s(1));
		CHECK_EQ(without_tables.storage_diff_at_load().missing_tables, layout.table_bit(2, 1));
		CHECK_EQ(cluster.nodes[3].storage_diff_at_load().missing_tables, 0);

		cluster.run_until(Time::from_s(60), [&] { return cluster.process_of_request(1)->has_all_tokens(); });
		CHECK_EQ(cluster.process_of_request(1)->tokens().tokens, cluster.env.references.at(1).tokens);
		CHECK(cluster.env.record.failed_checks.empty(), cluster.env.record.failed_checks[0]);
		CHECK(without_tables.compute.counts.remote_row_step_count > 0);
		CHECK_EQ(cluster.nodes[3].compute.counts.remote_row_step_count, 0);
	}
}

// The next stage has the output while the partial sum of the handoff is computed, so a token comes sooner, by at most
// the time that this takes. With one shard a stage there is no handoff, and nothing changes.
TEST(compute_gives_the_stage_output_before_the_step_ends)
{
	const auto token_ms = [](int P, double tail_ms) {
		SimulateOptions options;
		options.G = 2;
		options.P = P;
		options.n_gen = 9;
		options.config.model.stage_after_output_ms = { tail_ms, 0 };
		const auto sim = build(options, 1);
		sim->run_until(Time::from_s(60),
			[&] { return sim->process_of_request(1) && sim->process_of_request(1)->has_all_tokens(); });
		CHECK(sim->process_of_request(1));
		CHECK(sim->process_of_request(1)->has_all_tokens());
		return static_cast<double>(sim->env.queue.now.ns()) / 9 / 1e6;
	};
	const double sooner = token_ms(2, 0) - token_ms(2, 40);
	std::println("a token is {:.1f} ms sooner of 40", sooner);
	CHECK(sooner > 1);
	CHECK(sooner <= 40);
	CHECK_EQ(token_ms(1, 40), token_ms(1, 0));
}
