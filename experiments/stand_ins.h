// What stands in for the other nodes where a program computes a shard's steps by itself: their partial sums of the
// all-reduces, the request's tokens, and the hidden state that is the previous stage's output. The same in every run.
#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "device/clock.h"
#include "model/run/runner.h"

namespace experiments {

// The other nodes of the shard's stage. An all-reduce takes allreduce_ns, and its value is as if every node had given
// this one's partial sum: this node's own partial sum stands for each node's, and the rest for the sum. The handoff is
// given and not waited for. The stage before's sum comes after allreduce_ns too, as zeros.
class StandInCommunicator final : public model::Communicator {
public:
	explicit StandInCommunicator(int P, uint64_t allreduce_ns = 0)
		: P_(P),
		  allreduce_ns_(allreduce_ns)
	{
	}
	uint64_t stage_output_at =
		0;  // when the step gave the stage output (0: it did not: the last stage, or one node a stage)
	std::vector<float> handoff;  // its partial sum of the handoff

	bool exchange_sum(uint32_t, std::vector<float> &values, size_t own_floats) override
	{
		wait();
		if (!own_floats)
			return true;
		// The copy is kept for the next, so that it takes no more of the heap than the largest.
		partial_sum_.assign(values.begin(), values.end());
		values.resize((size_t)P_ * own_floats + (partial_sum_.size() - own_floats));
		auto to = values.begin();
		for (int rank = 0; rank < P_; rank++)
			to = std::copy_n(partial_sum_.begin(), own_floats, to);
		std::copy(partial_sum_.begin() + (long)own_floats, partial_sum_.end(), to);
		return true;
	}
	void give_stage_output(const std::vector<float> &) override { stage_output_at = device::device_ns(); }
	void give_handoff(std::vector<float> &&partial_sum) override { handoff = std::move(partial_sum); }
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
	std::vector<float> partial_sum_;
};

inline std::vector<int32_t> stand_in_tokens(size_t count, int64_t vocab)
{
	std::vector<int32_t> tokens(count);
	for (size_t i = 0; i < count; i++)
		tokens[i] = (int32_t)((i * 7919 + 13) % (uint64_t)vocab);
	return tokens;
}

inline std::vector<float> stand_in_hidden_state(size_t floats)
{
	std::vector<float> values(floats);
	uint32_t x = 12345;
	for (float &value : values) {
		x = x * 1664525u + 1013904223u;
		value = ((x >> 8) / 16777216.0f - 0.5f) * 0.2f;
	}
	return values;
}

}  // namespace experiments
