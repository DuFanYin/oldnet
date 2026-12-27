// Tests of a step's wait at an all-reduce (runtime/node/allreduce_handoff.h), with no model.
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "runtime/node/allreduce_handoff.h"
#include "tests/runtime/harness.h"

using namespace runtime;
using protocol::AllreduceInput;

namespace {

AllreduceInput input(AllreduceInput::Kind k, uint32_t slice = 0)
{
	AllreduceInput in;
	in.kind = k;
	in.slice = slice;
	in.partial_sums = { std::vector<char>(4, (char)slice) };
	return in;
}

}  // namespace

// Only what is for the wait under way is taken: given before it began, for another KV cache, step or all-reduce, or
// after it ended (the sum taken), it goes. Slices to add come while it waits and do not end it; a second slice before
// the first is taken, or a second sum, goes
TEST(allreduce_handoff_takes_its_own)
{
	std::mutex mu;
	std::condition_variable cv;
	uint64_t cut = 0;
	AllreduceHandoff h(mu, cv, cut);
	const AllreduceHandoff::For w{ 3, 1, 7 }, other_step{ 3, 1, 8 }, other_kv{ 4, 1, 7 },
		other_allreduce{ 3, 2, 7 };
	CHECK(!h.give(w, input(AllreduceInput::Kind::sum)));  // early: no wait yet
	CHECK(h.begin(5, w));
	CHECK(!h.give(other_step, input(AllreduceInput::Kind::sum)) &&
		!h.give(other_kv, input(AllreduceInput::Kind::sum)) &&
		!h.give(other_allreduce, input(AllreduceInput::Kind::sum)));
	CHECK(h.give(w, input(AllreduceInput::Kind::slice, 2)) && !h.give(w, input(AllreduceInput::Kind::slice, 3)));
	AllreduceInput in;
	CHECK(h.wait(in) == AllreduceHandoff::Got::slice && in.slice == 2);
	CHECK(h.give(w, input(AllreduceInput::Kind::sum)) && !h.give(w, input(AllreduceInput::Kind::sum)));
	CHECK(h.wait(in) == AllreduceHandoff::Got::input && in.kind == AllreduceInput::Kind::sum);
	CHECK(!h.give(w, input(AllreduceInput::Kind::sum)) &&
		!h.give(w, input(AllreduceInput::Kind::slice, 1)));  // late
}

// An op asked after the step that leaves it (cut) ends a wait under way with nothing, from another thread, and a wait
// of an op it leaves does not begin; so does the request's end (RealCompute's destructor cuts every request's steps)
TEST(allreduce_handoff_cut)
{
	std::mutex mu;
	std::condition_variable cv;
	uint64_t cut = 0;
	AllreduceHandoff h(mu, cv, cut);
	CHECK(h.begin(5, { 1, 0, 2 }));
	AllreduceHandoff::Got got = AllreduceHandoff::Got::input;
	std::thread t([&] {
		AllreduceInput in;
		got = h.wait(in);
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(20));
	{
		std::lock_guard<std::mutex> g(mu);
		cut = 6;
	}
	cv.notify_all();
	t.join();
	CHECK(got == AllreduceHandoff::Got::cut);
	CHECK(!h.begin(5, { 1, 0, 2 }) && h.begin(6, { 1, 0, 3 }));
	CHECK(!h.give({ 1, 0, 2 }, input(AllreduceInput::Kind::sum)) &&
		h.give({ 1, 0, 3 }, input(AllreduceInput::Kind::partial_sums)));
}
