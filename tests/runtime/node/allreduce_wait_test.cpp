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

namespace {

AllreduceInput input(AllreduceInput::Kind kind, uint32_t slice = 0)
{
	AllreduceInput in;
	in.kind = kind;
	in.slice = slice;
	in.partial_sums = { std::vector<char>(4, (char)slice) };
	return in;
}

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
	using Kind = AllreduceInput::Kind;
	Request request;
	AllreduceWait &wait = request.wait;
	const AllreduceWait::WaitedValue value{ 3, 1, 7 }, other_step{ 3, 1, 8 }, other_kv_cache{ 4, 1, 7 },
		other_allreduce{ 3, 2, 7 };
	CHECK(!wait.give(value, input(Kind::sum)));
	CHECK(wait.begin(5, value));
	for (const AllreduceWait::WaitedValue &other : { other_step, other_kv_cache, other_allreduce })
		CHECK(!wait.give(other, input(Kind::sum)));
	CHECK(wait.give(value, input(Kind::slice, 2)) && !wait.give(value, input(Kind::slice, 3)));
	std::optional<AllreduceInput> came = wait.wait();
	CHECK(came && AllreduceWait::is_slice(*came) && came->slice == 2);
	CHECK(wait.give(value, input(Kind::sum)) && !wait.give(value, input(Kind::sum)));
	came = wait.wait();
	CHECK(came && came->kind == Kind::sum);
	CHECK(!wait.give(value, input(Kind::sum)) && !wait.give(value, input(Kind::slice, 1)));
}

// An op asked for later that leaves the step (cut) ends its wait with nothing, from another thread, and the wait of an
// op that is left does not begin.
TEST(allreduce_wait_ends_with_nothing_if_its_step_is_left)
{
	Request request;
	AllreduceWait &wait = request.wait;
	CHECK(wait.begin(5, { 1, 0, 2 }));
	std::optional<AllreduceInput> came = input(AllreduceInput::Kind::sum);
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
	CHECK(!wait.give({ 1, 0, 2 }, input(AllreduceInput::Kind::sum)) &&
		wait.give({ 1, 0, 3 }, input(AllreduceInput::Kind::partial_sums)));
}
