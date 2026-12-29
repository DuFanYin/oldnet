// A node's steps with what each took of the other nodes and gave them, so that another node can compute them again by
// itself, as a node that replays its log does, and what the two gave can be compared bit for bit.
#pragma once
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/numbers.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/cpu_backend.h"
#include "model/run/runner.h"
#include "model/tensor_data.h"

struct LoggedStep {
	std::vector<int32_t> tokens;
	std::vector<float> stage_input;  // the stage before's output; empty in the first stage
	std::vector<std::vector<float>>
		taken;  // the handoff's sum, then each all-reduce's, as the step waited for them
	std::vector<std::vector<float>> given;  // partial sums, the stage output and the head's input, as it gave them
};

// Notes a step's exchanges with `others` into the step.
class LoggingCommunicator final : public model::Communicator {
public:
	LoggingCommunicator(model::Communicator &others, LoggedStep &step)
		: others_(others),
		  step_(step)
	{
	}
	bool exchange_sum(uint32_t number, std::vector<float> &values, size_t own_floats) override
	{
		step_.given.push_back(values);
		const bool came = others_.exchange_sum(number, values, own_floats);
		step_.taken.push_back(values);
		return came;
	}
	void give_stage_output(const std::vector<float> &stage_output) override
	{
		step_.given.push_back(stage_output);
		others_.give_stage_output(stage_output);
	}
	void give_handoff(std::vector<float> &&partial_sum) override
	{
		step_.given.push_back(partial_sum);
		others_.give_handoff(std::move(partial_sum));
	}
	bool wait_for_handoff(std::vector<float> &values) override
	{
		const bool came = others_.wait_for_handoff(values);
		step_.taken.push_back(values);
		return came;
	}

private:
	model::Communicator &others_;
	LoggedStep &step_;
};

// Gives a step the sums of a logged one.
class ReplayCommunicator final : public model::Communicator {
public:
	explicit ReplayCommunicator(const LoggedStep &log)
		: log_(log)
	{
	}
	bool exchange_sum(uint32_t, std::vector<float> &values, size_t) override
	{
		values = log_.taken.at(next_++);
		return true;
	}
	void give_stage_output(const std::vector<float> &) override {}
	void give_handoff(std::vector<float> &&) override {}
	bool wait_for_handoff(std::vector<float> &values) override
	{
		values = log_.taken.at(next_++);
		return true;
	}

private:
	const LoggedStep &log_;
	size_t next_ = 0;
};

// A shard loaded as a node loads it, with a KV cache of its own.
struct ShardNode {
	model::Model model;
	model::CpuBackend cpu;
	model::KvCache kv_cache;
	std::optional<model::Runner> runner;

	ShardNode(const std::string &model_path, const model::ShardSpec &spec, int n_ctx, int threads = 1)
		: cpu(threads)
	{
		if (!model.load(model_path, spec))
			throw std::runtime_error("shard not loaded");
		kv_cache.init(model, cpu.backend, n_ctx);
		runner.emplace(model, cpu.backend);
	}

	// Computes steps[i], whose tokens and stage input are there, with the other nodes, and notes the rest of it.
	void compute(std::vector<LoggedStep> &steps, size_t i, model::Communicator &others)
	{
		LoggedStep &step = steps[i];
		model::StepInput input;
		input.tokens = step.tokens.data();
		input.hidden_state = step.stage_input.empty() ? nullptr : step.stage_input.data();
		input.token_count = common::narrow<int>(step.tokens.size());
		if (i + 1 < steps.size()) {
			const std::vector<int32_t> &next = steps[i + 1].tokens;
			input.next_has_same_size = next.size() == step.tokens.size();
			if (next.size() > 1) {  // the prompt's next chunk
				input.next_tokens = next.data();
				input.next_token_count = common::narrow<int>(next.size());
			}
		}
		LoggingCommunicator communicator(others, step);
		model::StepOutput output;
		runner->run_step(kv_cache, input, output, &communicator);
		if (output.is_left)
			throw std::runtime_error("a step was left");
		if (!output.head_input.empty())
			step.given.push_back(std::move(output.head_input));
	}
};

// The first float in which what a step gave differs, in words. Nothing: the same bits.
inline std::optional<std::string> find_given_difference(const LoggedStep &a, const LoggedStep &b)
{
	if (a.given.size() != b.given.size())
		return std::format("{} values given and {}", a.given.size(), b.given.size());
	for (size_t i = 0; i < a.given.size(); i++) {
		const std::vector<float> &x = a.given[i], &y = b.given[i];
		if (x.size() != y.size())
			return std::format("value {}: {} floats and {}", i, x.size(), y.size());
		for (size_t j = 0; j < x.size(); j++)
			if (memcmp(&x[j], &y[j], sizeof(float)) != 0)
				return std::format("value {}, float {} of {}: {} and {}", i, j, x.size(), x[j], y[j]);
	}
	return std::nullopt;
}

// Computes logs[first, end) again on the node by the log alone. Returns the first difference of what it gives.
inline std::optional<std::string> replay(ShardNode &node, const std::vector<LoggedStep> &logs, size_t first, size_t end)
{
	std::optional<std::string> difference;
	for (size_t i = first; i < end; i++) {
		std::vector<LoggedStep> steps(i + 1 < logs.size() ? 2 : 1);  // the step, and the next one's tokens
		steps[0].tokens = logs[i].tokens;
		steps[0].stage_input = logs[i].stage_input;
		if (steps.size() > 1)
			steps[1].tokens = logs[i + 1].tokens;
		ReplayCommunicator log(logs[i]);
		node.compute(steps, 0, log);
		if (!difference)
			if (const std::optional<std::string> found = find_given_difference(logs[i], steps[0]))
				difference = std::format("step {}: {}", i, *found);
	}
	return difference;
}

// Every byte of the KV cache's tensors, those that no step has filled too. The first tensor that differs, in words.
inline std::optional<std::string> find_tensor_difference(const model::KvCache &a, const model::KvCache &b)
{
	int number = 0;
	ggml_tensor *y = ggml_get_first_tensor(b.ctx);
	for (ggml_tensor *x = ggml_get_first_tensor(a.ctx); x; x = ggml_get_next_tensor(a.ctx, x), number++) {
		const char *p = model::data_at<const char>(x), *q = model::data_at<const char>(y);
		for (size_t i = 0; i < ggml_nbytes(x); i++)
			if (p[i] != q[i])
				return std::format(
					"tensor {} ({} x {} x {}), byte {}", number, x->ne[0], x->ne[1], x->ne[2], i);
		y = ggml_get_next_tensor(b.ctx, y);
	}
	return std::nullopt;
}
