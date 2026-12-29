// Tests of a step's run (model/run/runner.h).
#include "model/run/runner.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/compute_device.h"
#include "model/run/cpu_backend.h"
#include "tests/check.h"
#include "tests/model/tiny_model.h"

using namespace model;

namespace {

// What a step does, in order: its calls of the device that it is computed on, and what it gives and waits for.
struct Noted {
	std::vector<std::string> calls;
};

struct NotedDevice final : ComputeDevice {
	Noted &noted;
	explicit NotedDevice(Noted &noted)
		: noted(noted)
	{
	}
	void begin_step() override { noted.calls.push_back("begin"); }
	void resume() override { noted.calls.push_back("resume"); }
	void compute(ggml_backend_t backend, ggml_cgraph *graph, int token_count,
		const std::function<void()> &between_ops) override
	{
		noted.calls.push_back("compute");
		ComputeDevice::compute(backend, graph, token_count, between_ops);
		noted.calls.push_back("compute");  // to the graph's end, if it yielded the CPU
	}
	Wait wait_until_done() override
	{
		noted.calls.push_back("wait");
		return {};
	}
};

struct NotedCommunicator final : Communicator {
	Noted &noted;
	explicit NotedCommunicator(Noted &noted)
		: noted(noted)
	{
	}
	bool exchange_sum(uint32_t, std::vector<float> &, size_t) override
	{
		noted.calls.push_back("sum");
		return true;
	}
	void give_stage_output(const std::vector<float> &) override { noted.calls.push_back("hand on"); }
	void give_handoff(std::vector<float> &&) override { noted.calls.push_back("give"); }
	bool wait_for_handoff(std::vector<float> &) override
	{
		noted.calls.push_back("handed sum");
		return true;
	}
};

// Another step wants the CPU once.
struct NotedTurn final : CpuTurn {
	Noted &noted;
	bool has_yielded = false;
	explicit NotedTurn(Noted &noted)
		: noted(noted)
	{
	}
	bool is_wanted() override { return !has_yielded; }
	void yield() override
	{
		has_yielded = true;
		noted.calls.push_back("let go");
	}
};

}  // namespace

// Whatever a step is computed on, it waits for that device to be done before anything that it made leaves, before it
// waits for others and before it yields the CPU. After the latter two it says that it goes on. So also the head's
// rows, and the step's end.
TEST(runner_waits_for_its_device_before_anything_leaves)
{
	const TinyModel tiny;
	CpuBackend cpu(1);
	Model model;
	CHECK(model.load(tiny.path, ShardSpec::of_layers(1, 1).with_head_rows(0, TinyModel::vocab).split_over(2, 0)));
	const std::vector<float> hidden(
		static_cast<size_t>(stage_output_floats(model.shard().shard_hparams, model.shard().P)), 0.01f);
	Noted noted;
	NotedDevice device(noted);
	NotedCommunicator others(noted);
	NotedTurn turn(noted);
	Runner runner(model, cpu.backend, { .device = &device });
	KvCache kv;
	kv.init(model, cpu.backend, 16);
	const int32_t token = 7;
	StepInput in;
	in.tokens = &token;
	in.hidden_state = hidden.data();
	in.token_count = 1;
	in.cpu_turn = &turn;
	StepOutput out;
	runner.run_step(kv, in, out, &others);
	noted.calls.push_back("the step's end");
	std::vector<float> logits;
	runner.compute_head(hidden.data(), 1, logits);
	noted.calls.push_back("the head's rows");
	std::map<std::string, int> seen;
	bool done = true;  // the device has done all that it was given
	for (size_t i = 0; i < noted.calls.size(); i++) {
		const std::string &call = noted.calls[i];
		seen[call]++;
		if (call == "compute")
			done = false;
		else if (call == "wait")
			done = true;
		else if (call != "begin" && call != "resume")
			CHECK(done, call);
		if (call == "sum" || call == "handed sum" || call == "let go")
			CHECK(noted.calls[i + 1] == "resume", call);
	}
	for (const char *call : { "begin", "sum", "handed sum", "hand on", "give", "let go" })
		CHECK(seen[call] > 0, call);
}
