// A request's step waiting at an all-reduce, between two threads.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <variant>

#include "protocol/io/compute.h"

namespace runtime {

// The step's thread waits. The loop's thread gives it what ends the wait: the sum, or the partial sums to add. Only
// what is for the wait under way is taken. What comes for another KV cache, step or all-reduce, or before the wait
// begins or after it ended, is not.
//
// It is under the lock of the ops that the step's thread is to do, and of which of them are left.
class AllreduceWait {
public:
	struct WaitedValue {
		uint32_t kv_cache_version = 0, allreduce = 0;
		int32_t step = 0;
		bool operator==(const WaitedValue &) const = default;
	};
	// changed: signals what changes under the lock. first_wanted_op: the ops before this one are left.
	AllreduceWait(std::mutex &mutex, std::condition_variable &changed, const uint64_t &first_wanted_op)
		: mutex_(mutex),
		  changed_(changed),
		  first_wanted_op_(first_wanted_op)
	{
	}

	// The step's thread, in the op of this number. False: that op is left already.
	bool begin(uint64_t op_number, const WaitedValue &value)
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		if (op_number < first_wanted_op_)
			return false;
		op_number_ = op_number;
		value_ = value;
		is_waiting_ = true;
		input_.reset();
		return true;
	}

	// The loop's thread. True: it is taken (the wait is for this value, and has nothing yet).
	bool give(const WaitedValue &value, protocol::AllreduceInput &&input)
	{
		{
			const std::lock_guard<std::mutex> lock(mutex_);
			if (!is_waiting_ || input_ || !(value_ == value))
				return false;
			input_ = std::move(input);
		}
		changed_.notify_all();
		return true;
	}

	// The step's thread. What ends the wait, or nothing as the op is left.
	std::optional<protocol::AllreduceInput> wait()
	{
		std::unique_lock<std::mutex> lock(mutex_);
		changed_.wait(lock, [&] { return input_ || op_number_ < first_wanted_op_; });
		is_waiting_ = false;
		return std::exchange(input_, std::nullopt);
	}

private:
	std::mutex &mutex_;
	std::condition_variable &changed_;
	const uint64_t &first_wanted_op_;
	uint64_t op_number_ = 0;
	WaitedValue value_;
	bool is_waiting_ = false;
	std::optional<protocol::AllreduceInput> input_;
};

}  // namespace runtime
