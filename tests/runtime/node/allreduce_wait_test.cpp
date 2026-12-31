// Tests of a step's wait at an all-reduce (runtime/node/allreduce_wait.h), with no model.
#include "runtime/node/allreduce_wait.h"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#include "tests/check.h"
#include "tests/waiting.h"

using namespace runtime;
using protocol::AllreduceInput;
using protocol::PartialSums;
using protocol::PartialSumSlices;
using protocol::WholeSum;

namespace {

struct Request {  // whose step waits
	std::mutex mutex;
	std::condition_variable changed;
	uint64_t first_wanted_op = 0;
	AllreduceWait wait{ mutex, changed, first_wanted_op };
};

}  // namespace

// Given before the wait began, for another KV cache, step or all-reduce, or after the sum was taken, it is not taken.
// Slices to add come while the step waits and do not end the wait. A second slice before the first is taken, or a
// second sum, is not taken either.
TEST(allreduce_wait_takes_only_what_it_waits_for)
{
	Request request;
	AllreduceWait &wait = request.wait;
	const AllreduceWait::WaitedValue value{ 3, 1, 7 }, other_step{ 3, 1, 8 }, other_kv_cache{ 4, 1, 7 },
		other_allreduce{ 3, 2, 7 };
	CHECK(!wait.give(value, WholeSum{}));
	CHECK(wait.begin(5, value));
	for (const AllreduceWait::WaitedValue &other : { other_step, other_kv_cache, other_allreduce })
		CHECK(!wait.give(other, WholeSum{}));
	CHECK(wait.give(value, PartialSumSlices{ 2, {} }) && !wait.give(value, PartialSumSlices{ 3, {} }));
	std::optional<AllreduceInput> came = wait.wait();
	CHECK(came && AllreduceWait::is_slice(*came) && std::get<PartialSumSlices>(*came).slice == 2);
	CHECK(wait.give(value, WholeSum{}) && !wait.give(value, WholeSum{}));
	came = wait.wait();
	CHECK(came && std::holds_alternative<WholeSum>(*came));
	CHECK(!wait.give(value, WholeSum{}) && !wait.give(value, PartialSumSlices{ 1, {} }));
}

// A slice that was taken is given to the step's thread even if the sum came before that thread took it: the protocol
// waits for the slice's sum. If the step is left, the slice is dropped.
TEST(allreduce_wait_gives_a_slice_it_took_before_the_sum_that_came_after_it)
{
	Request request;
	AllreduceWait &wait = request.wait;
	const AllreduceWait::WaitedValue value{ 3, 1, 7 };
	CHECK(wait.begin(5, value));
	CHECK(wait.give(value, PartialSumSlices{ 2, {} }) && wait.give(value, WholeSum{}));
	std::optional<AllreduceInput> came = wait.wait();
	CHECK(came && AllreduceWait::is_slice(*came));
	came = wait.wait();
	CHECK(came && std::holds_alternative<WholeSum>(*came));

	CHECK(wait.begin(6, value) && wait.give(value, PartialSumSlices{ 2, {} }));
	{
		const std::lock_guard<std::mutex> lock(request.mutex);
		request.first_wanted_op = 7;
	}
	CHECK(!wait.wait());
}

// An op asked for later that leaves the step ends its wait with nothing, from another thread, and the wait of an
// op that is left does not begin.
TEST(allreduce_wait_ends_with_nothing_if_its_step_is_left)
{
	Request request;
	AllreduceWait &wait = request.wait;
	CHECK(wait.begin(5, { 1, 0, 2 }));
	std::optional<AllreduceInput> came = WholeSum{};
	tests::WaitingThread waits([&] { came = wait.wait(); });
	CHECK(waits.comes_to_wait());
	{
		const std::lock_guard<std::mutex> lock(request.mutex);
		request.first_wanted_op = 6;
	}
	request.changed.notify_all();
	waits.join();
	CHECK(!came);
	CHECK(!wait.begin(5, { 1, 0, 2 }) && wait.begin(6, { 1, 0, 3 }));
	CHECK(!wait.give({ 1, 0, 2 }, WholeSum{}) && wait.give({ 1, 0, 3 }, PartialSums{}));
}
