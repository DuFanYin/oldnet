// Tests of a shard's steps on a small device (runtime/emulated/compute_device.h): what a step produced leaves once the
// device has produced it, and the numbers are the host's.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <ranges>
#include <string>
#include <vector>

#include "common/numbers.h"
#include "device/clock.h"
#include "device/spec.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/cpu_backend.h"
#include "model/run/runner.h"
#include "tests/check.h"
#include "tests/model/tiny_model.h"
#include "tests/runtime/emulated/harness.h"
#include "tests/waiting.h"

namespace {

// The other nodes of the shard. They are there at once, and give nothing of their own. What the step gives them is
// noted. If the device's time is charged, each must come no sooner than the ops that produced it take the device.
struct Others final : Communicator {
	std::vector<std::string> given;  // what left, in order
	std::vector<std::vector<float>> values;
	std::vector<OpTrace> ops;  // charged so far (EmulatedComputeDevice::trace)
	bool charged = false;      // by a small device
	uint64_t since = 0;        // when the step last waited
	size_t before = 0;         // the ops that were charged by then

	void begin()
	{
		since = device_ns();
		before = ops.size();
	}
	void leaves(const std::string &what, const std::vector<float> &v)
	{
		const uint64_t took = device_ns() - since;
		uint64_t device = 0;
		for (size_t i = before; i < ops.size(); i++)
			device += ops[i].device_ns;
		if (charged)
			CHECK(device > 0 && took >= device,
				std::format("{}: {:.3f} ms after its work began, {:.3f} ms of the device's", what,
					common::ns_to_ms(took), common::ns_to_ms(device)));
		given.push_back(what);
		values.push_back(v);
	}
	bool exchange_sum(uint32_t, std::vector<float> &v, size_t) override
	{
		leaves("a partial sum", v);
		begin();
		return true;
	}
	void give_stage_output(const std::vector<float> &v) override { leaves("what the stage hands on", v); }
	void give_handoff(std::vector<float> &&v) override { leaves("the handoff's partial sum", v); }
	bool wait_for_handoff(std::vector<float> &) override
	{
		begin();
		return true;
	}
};

// Steps of one token on a KV cache of their own. Each is followed by the head's rows, on the step's own input for them
// or, if the stage is not the last, on `hidden`.
void run_steps(const Model &model, CpuBackend &cpu, Runner &runner, Others &others, const std::vector<float> &hidden,
	int steps)
{
	const int32_t token = 7;
	KvCache kv;
	kv.init(model, cpu.backend, 16);
	for (int i = 0; i < steps; i++) {
		StepInput in;
		in.tokens = &token;
		in.hidden_state = model.shard().has_embd ? nullptr : hidden.data();
		in.token_count = 1;
		in.next_has_same_size = true;
		StepOutput out;
		others.begin();
		runner.run_step(kv, in, out, &others);
		others.leaves("the step's end", out.head_input.empty() ? out.hidden_state : out.head_input);
		std::vector<float> logits;
		others.begin();
		runner.compute_head(out.head_input.empty() ? hidden.data() : out.head_input.data(), 1, logits);
		others.leaves("the head's rows", logits);
	}
}

// The costs of a shard's ops: the products', and the other ops' on a few of its steps of one token.
HostCosts measured_costs(Model &model, CpuBackend &cpu, const std::vector<float> &hidden)
{
	HostCosts costs;
	costs.matmuls = measured(model.w, cpu.backend, 1, model.hp.n_used);
	std::vector<OpSamples> samples(1);
	OpSampler sampler(model.w);
	sampler.sample_into(samples[0]);
	Runner runner(model, cpu.backend, { .device = &sampler });
	Others others;
	run_steps(model, cpu, runner, others, hidden, 3);
	costs.others = OpSamples::make_min_costs(samples, 1, costs.matmuls.single_op_ns);
	return costs;
}

// A Runner whose steps are computed on a small device.
struct ChargedRunner {
	const HostCosts costs;
	SmallDevice small;
	Runner runner;

	ChargedRunner(Model &model, CpuBackend &cpu, const DeviceSpec &spec, const std::vector<float> &hidden)
		: costs(measured_costs(model, cpu, hidden)),
		  small(model.w, spec, costs),
		  runner(model, cpu.backend, { .device = &small.device })
	{
		small.device.check_costs(1, model.hp.n_used);
	}
};

}  // namespace

// A step's partial sums, its stage's output, its end, the head's rows, and the work outside a step: of a stage's
// first layer, a middle one and the last. The values are the same as without the device.
TEST(runner_gives_nothing_before_the_device_made_it)
{
	const TinyModel tiny;
	CpuBackend cpu(1);
	const std::vector<std::vector<std::string>> want = { { "a partial sum", "what the stage hands on",
								     "the handoff's partial sum", "the step's end",
								     "the head's rows" },
		{ "a partial sum", "what the stage hands on", "the handoff's partial sum", "the step's end",
			"the head's rows" },
		{ "a partial sum", "a partial sum", "the step's end", "the head's rows" } };
	for (int layer = 0; layer < 3; layer++) {
		const std::vector<std::string> &wanted = want[common::narrow<size_t>(layer)];
		Model model;
		model.load(tiny.path,
			ShardSpec::of_layers(layer, layer).with_head_rows(0, TinyModel::vocab).split_over(2, 0));
		const std::vector<float> hidden(
			common::narrow<size_t>(stage_output_floats(model.shard().shard_hparams, model.shard().P)),
			0.01f);
		Others plain, timed;
		Runner host(model, cpu.backend);
		run_steps(model, cpu, host, plain, hidden, 3);

		DeviceSpec device = duo();
		device.extra_ns_per_op_ns =
			300;  // so slow that the host's overhead an op of so small a model is nothing beside it
		ChargedRunner charged(model, cpu, device, hidden);
		Runner &runner = charged.runner;
		charged.small.device.trace = &timed.ops;
		timed.charged = true;
		run_steps(model, cpu, runner, timed, hidden, 3);
		CHECK(timed.values == plain.values && timed.given == plain.given);
		CHECK(std::ranges::equal(timed.given | std::views::take(std::ssize(wanted)), wanted));
		CHECK(timed.given.size() == 3 * wanted.size());

		const uint64_t began_at = device_ns();
		runner.work_outside_step([] {
			retire(1000000);
			return uint64_t{ 0 };
		});
		CHECK(device_ns() - began_at >=
			static_cast<uint64_t>(device.extra_ns_per_other_ns * charged.costs.others.outside_ns * 1e6));
	}
}

namespace {

// Another request's step wants the CPU between any two ops, and does some work each time it has it.
struct AlwaysWanted final : CpuTurn {
	static constexpr uint64_t instructions = 20000;
	const std::vector<OpTrace> &ops;  // the first step's, as they are charged
	uint64_t began = 0;               // the first step
	uint64_t used_ns = 0;             // by this one
	int times = 0, early = 0;  // early: the CPU was yielded before the device had done the first step's ops so far

	explicit AlwaysWanted(const std::vector<OpTrace> &ops_)
		: ops(ops_)
	{
	}
	bool is_wanted() override { return true; }
	void yield() override
	{
		const uint64_t taken = device_ns();
		uint64_t device = 0;
		for (const OpTrace &op : ops)
			device += op.device_ns;
		early += taken - began - used_ns < device;
		times++;
		retire(instructions);
		used_ns += device_ns() - taken;
	}
};

}  // namespace

// A step yields the CPU between any two of its ops, each time only once the device has done the ops so far. It costs
// the device what the same step costs without: each op's charge is the same, and neither its ops nor the other step's
// work are charged again as work between its graphs.
TEST(runner_charges_a_step_the_same_if_it_yields_the_cpu_mid_graph)
{
	const TinyModel tiny;
	CpuBackend cpu(1);
	Model model;
	model.load(tiny.path, ShardSpec::of_layers(1, 1).with_head_rows(0, TinyModel::vocab).split_over(2, 0));
	const std::vector<float> hidden(
		common::narrow<size_t>(stage_output_floats(model.shard().shard_hparams, model.shard().P)), 0.01f);
	const DeviceSpec spec = duo();
	ChargedRunner charged(model, cpu, spec, hidden);
	Runner &runner = charged.runner;
	std::vector<OpTrace> ops;
	charged.small.device.trace = &ops;
	KvCache kv;
	kv.init(model, cpu.backend, 16);
	AlwaysWanted other(ops);
	struct Charged {
		std::vector<OpTrace> ops;
		uint64_t work_between_graphs = 0;
	};
	const auto step = [&](CpuTurn *turn) {
		const int32_t token = 7;
		StepInput in;
		in.tokens = &token;
		in.hidden_state = hidden.data();
		in.token_count = 1;
		in.next_has_same_size = true;
		in.cpu_turn = turn;
		StepOutput out;
		Others others;
		ops.clear();
		other.began = device_ns();
		runner.run_step(kv, in, out, &others);
		CHECK(out.times.gave == static_cast<uint64_t>(other.times));
		const PadCounts &counts = charged.small.device.counts();
		return Charged{ ops, counts.pad_ns - counts.pad_ops_ns };
	};
	step(nullptr);  // the first step builds the graphs that the others run again
	const Charged alone = step(nullptr), shared = step(&other);
	CHECK(other.early == 0);
	CHECK(other.times > 100 && alone.ops.size() == shared.ops.size() &&
		std::cmp_less(other.times, shared.ops.size()));
	uint64_t ops_ns = 0;
	for (size_t i = 0; i < alone.ops.size(); i++) {
		const OpTrace &a = alone.ops[i], &b = shared.ops[i];
		CHECK(a.op == b.op && a.is_product == b.is_product && a.bytes == b.bytes &&
			a.cold_bytes == b.cold_bytes);
		CHECK(!a.is_product || a.device_ns == b.device_ns);
		ops_ns += b.device_ns;
	}
	// Charged again, the ops or the other step's work would add at least this much to the work between graphs.
	const double other_ns = other.times * static_cast<double>(AlwaysWanted::instructions) *
		charged.costs.others.outside_ns * spec.extra_ns_per_other_ns;
	const double charged_again = std::min(static_cast<double>(ops_ns), other_ns);
	CHECK(static_cast<double>(shared.work_between_graphs) <
			static_cast<double>(alone.work_between_graphs) + charged_again / 2,
		std::format(
			"work between graphs: {} ns alone, {} ns letting the CPU go; charged again it would be {} ns more",
			alone.work_between_graphs, shared.work_between_graphs, charged_again));
}

// A step reads the table rows of the next step while it computes. The next step waits only for what is left of the
// read, and computes the same as if it had read its rows itself. So it is with the CPU emulated and without.
TEST(runner_reads_the_next_steps_rows_ahead)
{
	const TinyModel tiny;
	CpuBackend cpu(1);
	Model model;
	model.load(tiny.path, ShardSpec::of_layers(0, 0).with_head_rows(0, TinyModel::vocab).split_over(2, 0));
	const std::vector<int32_t> tokens = { 5, 9, 33 };
	struct Ran {
		std::vector<std::vector<float>> given;
		std::vector<StepTimes> times;
	};
	const auto run = [&](Runner &runner, bool reads_ahead) {
		KvCache kv;
		kv.init(model, cpu.backend, 16);
		Others others;
		Ran ran;
		for (size_t i = 0; i < tokens.size(); i++) {
			StepInput in;
			in.tokens = &tokens[i];
			in.token_count = 1;
			in.next_has_same_size = true;
			if (reads_ahead && i + 1 < tokens.size()) {
				in.next_tokens = &tokens[i + 1];
				in.next_token_count = 1;
			}
			StepOutput out;
			runner.run_step(kv, in, out, &others);
			ran.times.push_back(out.times);
		}
		ran.given = others.values;
		return ran;
	};
	Runner host(model, cpu.backend);
	const Ran plain = run(host, false);
	DeviceSpec emulated = duo(), storage_alone;
	emulated.storage = storage_alone.storage = StorageSpec{ .latency_ms = 100 };  // far longer than a step computes
	const uint64_t read_ns = storage_alone.storage.duration_ns(1, 0);
	// Returns whether each step came to its rows before the storage had read them.
	const auto check = [&](Runner &runner) {
		const Ran ahead = run(runner, true);
		CHECK(ahead.given == plain.given);
		// The first step reads its own row and the next one's, the second the next one's, the last none.
		const std::vector<StepTimes> &t = ahead.times;
		CHECK(t[0].storage_ops == 2 && t[1].storage_ops == 1 && t[2].storage_ops == 0);
		CHECK(t[0].ahead_ops == 1 && t[1].ahead_ops == 1 && t[2].ahead_ops == 0);
		CHECK(t[0].storage_wait_ns == 0);
		CHECK(t[1].storage_wait_ns < read_ns && t[2].storage_wait_ns < read_ns);
		return t[1].storage_wait_ns > 0 && t[2].storage_wait_ns > 0;
	};
	const std::vector<float> hidden(
		common::narrow<size_t>(stage_output_floats(model.shard().shard_hparams, model.shard().P)), 0.01f);
	ChargedRunner charged(model, cpu, emulated, hidden);
	CHECK(tests::is_once_undisturbed([&] { return check(charged.runner); }));
	SmallDevice small(model.w, storage_alone, {});
	Runner uncharged(model, cpu.backend, { .device = &small.device });
	CHECK(tests::is_once_undisturbed([&] { return check(uncharged); }));
}
