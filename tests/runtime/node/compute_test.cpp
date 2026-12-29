// Tests of a node's compute side (runtime/node/compute.h) on a made-up model: a KV cache saved as a snapshot in the
// node's storage, and one made from a snapshot. A failed write of the storage is in disk_storage_test.cpp.
#include "runtime/node/compute.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "device/clock.h"
#include "device/spec.h"
#include "model/run/compute_device.h"
#include "protocol/io/network.h"
#include "protocol/node/node.h"
#include "runtime/input_gate.h"
#include "runtime/loop.h"
#include "runtime/node/budget.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/storage_thread.h"
#include "tests/check.h"
#include "tests/model/tiny_model.h"
#include "tests/protocol/serving/lane_fixture.h"
#include "tests/runtime/harness.h"
#include "tests/waiting.h"

using device::device_ns;

namespace {

using BetweenOps = std::function<void()>;

// The host, which also counts the bytes that the work outside steps says it went over, and says which graph it is about
// to compute.
struct WatchedDevice final : model::ComputeDevice {
	WatchedDevice(std::atomic<uint64_t> &bytes, const std::function<void(int, const BetweenOps &)> &before_graph)
		: bytes_(bytes),
		  before_graph_(before_graph)
	{
	}
	void work_outside_step(const std::function<uint64_t()> &work) override { bytes_ += work(); }
	void compute(
		ggml_backend_t backend, ggml_cgraph *graph, int token_count, const BetweenOps &between_ops) override
	{
		if (before_graph_)
			before_graph_(token_count, between_ops);
		ComputeDevice::compute(backend, graph, token_count, between_ops);
	}

private:
	std::atomic<uint64_t> &bytes_;
	const std::function<void(int, const BetweenOps &)> &before_graph_;
};

struct NoNetwork : NodeNetwork {
	void send(int, std::vector<char> &&) override {}
};

// A prompt of 21 tokens in chunks of 8, then a token a step. The prompt ends in the middle of a block of the indexer's
// keys.
constexpr int step_tokens[] = { 8, 8, 5, 1, 1, 1, 1, 1 };
constexpr int32_t prompt_end = 2, last_step = 7;
int first_position(int32_t step)
{
	int position = 0;
	for (int32_t before = 0; before < step; before++)
		position += step_tokens[before];
	return position;
}

const RequestId request{ 7, 3 };
ValueName snapshot(int32_t step) { return snapshot_name(request, 0, step, 0); }

// One stage, with a node a shard.
RunPlan one_stage_plan(const std::string &model_path, int shard_count)
{
	RunPlan plan = take_plan(plan_with(
		std::format("layout 1 {0} {0}\n", shard_count), std::vector<std::string>((size_t)shard_count)));
	plan.model = model_path;
	plan.settings.n_ctx = 64;
	return plan;
}

// The compute side and the storage of the node of shard 0, as its process has them. The test asks them in the
// protocol's place: the Node that is told the compute side's answers has asked for nothing and ignores them.
struct ComputeNode {
	static constexpr uint64_t range_bytes = 4096;

	const RunPlan plan;
	const ModelBudget model_budget;
	Loop loop;
	InputGate gate{ loop };
	StorageThread storage_thread, host_speed;  // the storage's; the shard's load takes only what the host takes
	std::atomic<uint64_t> bytes_gone_over{ 0 };
	std::function<void(int token_count, const BetweenOps &)> before_graph;  // set while nothing is computed
	DiskStorage storage;
	RealCompute compute;
	NoNetwork no_network;
	lane_fixture::Compute no_compute;
	lane_fixture::Storage no_storage;
	Node node;
	uint32_t load_epoch = 0, kv_cache_version = 0;
	int asked_count = 0, answer_count = 0;
	std::vector<char> range_read;  // the last

	ComputeNode(const std::string &model_path, const RunDir &dir, const device::StorageSpec &storage_spec = {},
		int shard_count = 1)
		: plan(one_stage_plan(model_path, shard_count)),
		  model_budget(plan_budget(plan)),
		  storage_thread(storage_spec),
		  storage(dir.path, 0, { 0 }, { 0 }, storage_thread),
		  compute(plan, 0, gate, storage, host_speed,
			  [this](const model::Model &) {
				  return std::make_unique<WatchedDevice>(bytes_gone_over, before_graph);
			  }),
		  node(plan.layout, model_budget.shape, plan.settings, 0, no_network, no_compute, no_storage)
	{
		compute.start(node);
		storage.start({ .answer = [this](StorageAnswer &&answer) {
			gate.post([this, answer = std::move(answer)]() mutable {
				if (RangeRead *read = std::get_if<RangeRead>(&answer); read && read->ok)
					range_read = std::move(read->data);
			});
		} });
		gate.after_input = [this] { answer_count++; };
		load_shard();
		wait_for_answers();
	}

	// Every answer is an input at the gate.
	void wait_for_answers()
	{
		CHECK(run_until(loop, [&] { return answer_count >= asked_count; }));
		CHECK_EQ(answer_count, asked_count);
	}
	void load_shard()
	{
		compute.load_shard(0, ++load_epoch);
		asked_count++;
	}
	void ask_step(const RunId &run, int32_t step, int first_position, int token_count)
	{
		StepJob job;
		job.run = run;
		job.kv_cache_version = kv_cache_version;
		job.step = step;
		job.first_position = first_position;
		job.token_count = token_count;
		job.yields_token = false;
		for (int i = 0; i < token_count; i++)
			job.tokens.push_back((first_position + i) * 7 % 61 + 1);
		compute.compute_step(std::move(job));
		asked_count++;
	}
	void compute_steps(int32_t first, int32_t last)
	{
		for (int32_t step = first; step <= last; step++) {
			ask_step({ .number = 1, .request = request }, step, first_position(step), step_tokens[step]);
			wait_for_answers();
		}
	}
	uint64_t snapshot_bytes(int32_t step) const
	{
		return model_budget.shape.stages[0].snapshot_bytes_at(first_position(step + 1));
	}
	void save(int32_t step)
	{
		compute.save_kv_cache(1, snapshot(step), snapshot_bytes(step));
		asked_count++;
	}
	// In place of the KV cache that it has.
	void load(int32_t step)
	{
		compute.drop_kv_cache(1);
		compute.load_kv_cache({ .number = 1, .request = request }, ++kv_cache_version, snapshot(step));
		asked_count++;
	}
	// The storage takes the snapshot of another node's, a range at a time.
	void pull(ComputeNode &from, int32_t step)
	{
		const uint64_t bytes = from.snapshot_bytes(step);
		CHECK(bytes > 2 * range_bytes);
		for (uint64_t at = 0; at < bytes; at += range_bytes) {
			const ValueName range = range_name(snapshot(step), (int32_t)(at / range_bytes));
			from.storage.read_range(range, at, std::min(range_bytes, bytes - at));
			from.asked_count++;
			from.wait_for_answers();
			storage.write_range(range, at, std::move(from.range_read), 1);
			asked_count++;
		}
		wait_for_answers();
		storage.record_object_stored(snapshot(step));
	}
};

}  // namespace

// The node saves its KV cache as the prompt ends and goes on at once. Another node pulls that snapshot and goes on from
// it. So does the node itself, once it has dropped its KV cache.
TEST(compute_goes_on_from_a_snapshot_with_the_bits_of_a_node_that_never_stopped)
{
	const TinyModelOfAllKinds tiny;
	const RunDir dir, other_dir;
	ComputeNode node(tiny.path, dir), other(tiny.path, other_dir);
	node.compute_steps(0, prompt_end);
	node.save(prompt_end);
	node.compute_steps(prompt_end + 1, last_step);
	node.wait_for_answers();
	node.save(last_step);
	node.wait_for_answers();
	const std::optional<std::vector<char>> never_stopped = node.storage.read_snapshot(snapshot(last_step));
	CHECK(never_stopped.has_value());
	other.pull(node, prompt_end);
	for (ComputeNode *resumed : { &other, &node }) {
		resumed->storage.drop_object(snapshot(last_step));
		resumed->load(prompt_end);
		resumed->compute_steps(prompt_end + 1, last_step);
		resumed->save(last_step);
		resumed->wait_for_answers();
		CHECK(resumed->storage.read_snapshot(snapshot(last_step)) == never_stopped,
			resumed == &other ? "another node" : "the same node");
	}
}

// Each copies the state once, which reads its bytes and writes them.
TEST(compute_says_of_a_snapshot_saved_and_of_one_loaded_that_it_went_over_the_state_twice)
{
	const TinyModelOfAllKinds tiny;
	const RunDir dir;
	ComputeNode node(tiny.path, dir);
	node.compute_steps(0, 0);
	const uint64_t before = node.bytes_gone_over;
	node.save(0);
	node.wait_for_answers();
	const uint64_t state_bytes = node.storage.read_snapshot(snapshot(0)).value().size();
	CHECK_EQ(node.bytes_gone_over - before, 2 * state_bytes);
	node.load(0);
	node.wait_for_answers();
	CHECK_EQ(node.bytes_gone_over - before, 4 * state_bytes);
}

// Else the next request, and a load of the shard, would wait for a read that nobody wants: here it takes a minute.
TEST(compute_gives_up_the_read_of_a_snapshot_for_a_request_that_is_over)
{
	const TinyModelOfAllKinds tiny;
	const RunDir dir;
	{
		ComputeNode node(tiny.path, dir);
		node.compute_steps(0, 0);
		node.save(0);
		node.wait_for_answers();
	}
	constexpr device::StorageSpec slow{ .latency_ms = 60000 };
	ComputeNode node(tiny.path, dir, slow);
	node.compute.load_kv_cache({ .number = 1, .request = request }, 1, snapshot(0));  // it is not answered
	CHECK(tests::wait_until([&] { return node.storage_thread.counts().turns == 1; }));
	const uint64_t over_at = device_ns();
	node.compute.end_run(1);
	node.load_shard();
	node.wait_for_answers();
	CHECK(device_ns() - over_at < slow.duration_ns(1, 0) / 2);
}

// A run ends while its step of 8 tokens is being computed, and the next one's step of 1 token is asked for. A step
// yields the CPU between two ops to one of fewer tokens. If it did so here, two KV caches would be in memory at once:
// that of the graph under way and the next run's.
TEST(compute_begins_no_step_of_the_next_run_while_a_step_of_the_last_one_has_its_kv_cache)
{
	const TinyModelOfAllKinds tiny;
	const RunDir dir;
	ComputeNode node(tiny.path, dir);
	std::atomic<bool> is_first_computing{ false }, is_next_asked{ false }, has_first_gone_on{ false };
	std::atomic<bool> has_next_begun_early{ false }, has_next_computed{ false };
	node.before_graph = [&](int token_count, const BetweenOps &between_ops) {
		if (token_count == 1) {
			if (!has_first_gone_on)
				has_next_begun_early = true;
			has_next_computed = true;
			return;
		}
		if (is_first_computing.exchange(true))  // its later graphs
			return;
		tests::wait_until([&] { return is_next_asked.load(); });
		const uint64_t since = device_ns();
		while (!has_next_begun_early && device_ns() - since < 100'000'000)
			between_ops();
		has_first_gone_on = true;
	};
	node.ask_step({ .number = 1, .request = request }, 0, 0, 8);
	CHECK(tests::wait_until([&] { return is_first_computing.load(); }));
	node.compute.end_run(1);
	node.ask_step({ .number = 2, .request = { 7, 4 } }, 0, 0, 1);
	is_next_asked = true;
	node.wait_for_answers();
	CHECK(has_first_gone_on);
	CHECK(!has_next_begun_early);
	CHECK(has_next_computed);  // from an empty KV cache: from the last run's it would be refused
}

// The step waits for the other shard's partial sum, which never comes. Then the shard is loaded again, and last the
// compute side goes, each while such a step waits.
TEST(compute_goes_on_from_a_step_that_waited_at_an_allreduce_when_its_run_ended)
{
	const TinyModelOfAllKinds tiny;
	const RunDir dir;
	ComputeNode node(tiny.path, dir, {}, 2);
	const auto wait_at_allreduce = [&](uint32_t run_number) {
		node.ask_step({ .number = run_number, .request = request }, 0, 0, 8);
		node.wait_for_answers();  // its own partial sum
	};
	wait_at_allreduce(1);
	node.compute.end_run(1);
	wait_at_allreduce(2);
	node.load_shard();
	node.wait_for_answers();
	wait_at_allreduce(3);
}
