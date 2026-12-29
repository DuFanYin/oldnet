// What stands in for the other nodes where a program computes a shard's steps by itself: their partial sums of the
// all-reduces, the request's tokens, and the hidden state that is the previous stage's output. The same in every run.
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "common/numbers.h"
#include "device/clock.h"
#include "model/run/runner.h"

namespace experiments {

// The other nodes of the shard's stage. An all-reduce takes allreduce_ns, and its value is as if every node had given
// this one's partial sum: this node's own partial sum stands for each node's, and the rest for the sum. The handoff is
// given and not waited for. The stage before's sum comes after allreduce_ns too, and leaves `values` as the Runner
// filled them, with zeros.
class StandInCommunicator final : public model::Communicator {
public:
	explicit StandInCommunicator(int P, uint64_t allreduce_ns = 0)
		: P_(P),
		  allreduce_ns_(allreduce_ns)
	{
	}
	void begin_step() { stage_output_at_.reset(); }
	// When the step gave the stage output. Nothing: it did not (the last stage, or one node a stage).
	std::optional<uint64_t> stage_output_at() const { return stage_output_at_; }
	const std::vector<float> &handoff() const { return handoff_; }  // its partial sum of the handoff

	bool exchange_sum(uint32_t, std::vector<float> &values, size_t own_floats) override
	{
		wait();
		if (!own_floats)
			return true;
		// The copy is kept for the next, so that it takes no more of the heap than the largest.
		partial_sum_.assign(values.begin(), values.end());
		const std::span<const float> own = std::span(partial_sum_).first(own_floats),
					     added = std::span(partial_sum_).subspan(own_floats);
		values.resize(static_cast<size_t>(P_) * own.size() + added.size());
		auto to = values.begin();
		for (int rank = 0; rank < P_; rank++)
			to = std::ranges::copy(own, to).out;
		std::ranges::copy(added, to);
		return true;
	}
	void give_stage_output(const std::vector<float> &) override { stage_output_at_ = device::device_ns(); }
	void give_handoff(std::vector<float> &&partial_sum) override { handoff_ = std::move(partial_sum); }
	bool wait_for_handoff(std::vector<float> &) override
	{
		wait();
		return true;
	}

private:
	void wait() const
	{
		if (allreduce_ns_)
			device::sleep_ns(allreduce_ns_);
	}

	const int P_;
	const uint64_t allreduce_ns_;
	std::optional<uint64_t> stage_output_at_;
	std::vector<float> handoff_, partial_sum_;
};

inline std::vector<int32_t> stand_in_tokens(int count, int vocab)
{
	std::vector<int32_t> tokens(static_cast<size_t>(count));
	int64_t number = 13;
	for (int32_t &token : tokens) {
		token = common::narrow<int32_t>(number % vocab);
		number += 7919;
	}
	return tokens;
}

inline std::vector<float> stand_in_hidden_state(int64_t floats)
{
	std::vector<float> values(static_cast<size_t>(floats));
	uint32_t x = 12345;
	for (float &value : values) {
		x = x * 1664525u + 1013904223u;
		value = (static_cast<float>(x >> 8) / 16777216.0f - 0.5f) * 0.2f;
	}
	return values;
}

}  // namespace experiments
