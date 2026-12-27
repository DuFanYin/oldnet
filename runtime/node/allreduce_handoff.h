// A request's step waiting at an all-reduce (RealCompute::wait_sum, compute.h), between the request's thread, which
// waits, and the loop's, which gives it what came (RealCompute::give_allreduce_input): the sum or the partial sums,
// which end the wait, and slices of the partial sums to add meanwhile, the step waiting on. Only what is for the wait
// under way is taken: what comes before it begins, for another KV cache, step or all-reduce, or after it ended, goes.
// An op asked after the step that leaves it (a forget, a load: cut) ends the wait with nothing. It has no lock of its
// own: the request's, which keeps its ops and what was cut, keeps this too.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>

#include "protocol/io/compute.h"

namespace runtime {

class AllreduceHandoff {
public:
	struct For {  // what a wait is for
		uint32_t kv_cache_version = 0, allreduce = 0;
		int32_t step = 0;
		bool operator==(const For &) const = default;
	};
	// the request's lock and the signal of what changes under it; the op before which what was asked is left
	AllreduceHandoff(std::mutex &mu, std::condition_variable &cv, const uint64_t &cut)
		: mu(mu),
		  cv(cv),
		  cut(cut)
	{
	}

	// the request's thread: op no's wait for w begins; false: that op is left already
	bool begin(uint64_t number, const For &w)
	{
		std::lock_guard<std::mutex> g(mu);
		if (number < cut)
			return false;
		no_ = number;
		for_ = w;
		waiting_ = true;
		given_.reset();
		slice_.reset();
		return true;
	}
	// the loop's thread: what came for w; true: taken (the wait under way is for w and has none of its kind)
	bool give(const For &w, protocol::AllreduceInput &&in)
	{
		{
			std::lock_guard<std::mutex> g(mu);
			std::optional<protocol::AllreduceInput> &to =
				in.kind == protocol::AllreduceInput::Kind::slice ? slice_ : given_;
			if (!waiting_ || given_ || !(for_ == w) || to)
				return false;
			to = std::move(in);
		}
		cv.notify_all();
		return true;
	}
	// the request's thread: what ends the wait or comes meanwhile into in: the sum or the partial sums (the wait
	// has ended), a slice to add (it goes on), or nothing (cut: it has ended)
	enum class Got : uint8_t { input, slice, cut };
	Got wait(protocol::AllreduceInput &in)
	{
		std::unique_lock<std::mutex> g(mu);
		cv.wait(g, [&] { return given_ || slice_ || no_ < cut; });
		if (given_ || no_ < cut) {
			const bool got = given_.has_value();
			if (got)
				in = std::move(*given_);
			waiting_ = false;
			given_.reset();
			slice_.reset();
			return got ? Got::input : Got::cut;
		}
		in = std::move(*slice_);
		slice_.reset();
		return Got::slice;
	}

private:
	std::mutex &mu;
	std::condition_variable &cv;
	const uint64_t &cut;
	uint64_t no_ = 0;
	For for_;
	bool waiting_ = false;
	std::optional<protocol::AllreduceInput> given_, slice_;
};

}  // namespace runtime
