// Tests of the coordinator's judgements (protocol/rules.h) on records built by hand: two stages of one shard, nodes 0
// and 2 on shard 0, nodes 1 and 3 on shard 1; a prompt of one step and four steps more (steps 0 to 4), one step kept.
#include <deque>
#include <utility>
#include <vector>

#include "protocol/graph.h"
#include "protocol/request_steps.h"
#include "protocol/rules.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct World {
	const Layout layout = block_layout(2, 1, 4, 1);
	const Graph graph{ layout };
	const RequestSteps steps{ 8, 8, 5 };
	Told told;
	World()
	{
		told.admission = Admission{ 1, RequestId{ 4, 1 } };
		told.attempt = Attempt{ 1, EMPTY };
		told.watermark = 2;
		told.collected = 3;	// the tokens of steps 0 to 2
	}
	// node n on shard q, its KV cache after step `cache`, in the attempt
	struct Says {
		int32_t node;
		Self self;
		LaneRecord lane;
	};
	Says on(int32_t n, int32_t q, int32_t cache) const
	{
		Says s{ n, {}, {} };
		s.self.shard = q;
		s.self.loaded = true;
		s.lane.attempt = told.attempt;
		s.lane.cache = cache;
		return s;
	}
	mutable std::deque<std::vector<Says>> said;	// what the views are of
	View view(std::vector<Says> nodes) const
	{
		said.push_back(std::move(nodes));
		std::vector<Believed> believed;
		for (const Says &s : said.back())
			believed.push_back(Believed{ s.node, &s.self, &s.lane });
		return View(graph, steps, told, 1, std::move(believed));
	}
};

}	// namespace

// a shard is stalled only when none of its nodes can progress toward the first step it must make
TEST(rules_stalled)
{
	const World w;
	CHECK(w.steps.M() == 1 && w.steps.L() == 5);
	// node 3 is two steps behind node 1, its next step's input gone (one step kept): node 1 goes on, nothing stalls
	const View all = w.view({ w.on(0, 0, 3), w.on(2, 0, 3), w.on(1, 1, 2), w.on(3, 1, 0) });
	CHECK(all.progress(0) == 3 && all.progress(1) == 2 && all.lowest() == 2);
	CHECK(!all.stalled(0) && !all.stalled(1));
	// node 1 gone: the requester has the tokens of steps 0 to 2, so shard 1 must make step 3, past its progress (0);
	// node 3 cannot, the step after its KV cache's input lost: stalled. So is shard 0: what shard 1 takes of it next,
	// step 1's, is out of its retention and behind its nodes' KV caches
	const View left = w.view({ w.on(0, 0, 3), w.on(2, 0, 3), w.on(3, 1, 0) });
	CHECK(left.progress(1) == 0 && left.stalled(1) && left.stalled(0));
	// ... not while a node of the shard follows another attempt (it is told the attempt first)
	auto behind = w.on(3, 1, 0);
	behind.lane.attempt = Attempt{ 0, EMPTY };
	CHECK(!w.view({ w.on(0, 0, 3), w.on(2, 0, 3), behind }).stalled(1));
	// ... nor once the request is done, nor of a shard no node serves (Assign's)
	World done;
	done.told.done = true;
	CHECK(!done.view({ w.on(0, 0, 3), w.on(2, 0, 3), w.on(3, 1, 0) }).stalled(1));
	CHECK(!w.view({ w.on(0, 0, 3), w.on(2, 0, 3) }).stalled(1));
	// a node holding the coordinator's role serves no shard
	auto role = w.on(1, 1, 2);
	role.self.role = true;
	CHECK(w.view({ w.on(0, 0, 3), w.on(2, 0, 3), role, w.on(3, 1, 0) }).stalled(1));
}

// the checkpoint the coordinator may complete: the greatest every shard's storage holds, after the completed one and
// before the tokens collected; an attempt's start, the completed checkpoint if every shard's is held
TEST(rules_checkpoints)
{
	World w;
	auto a = w.on(0, 0, 3), b = w.on(1, 1, 2);
	a.lane.stored = { { 0, 0 }, { 0, 2 } };
	b.lane.stored = { { 1, 0 } };
	CHECK(w.view({ a, b }).advance() == 0);
	b.lane.stored.push_back({ 1, 2 });
	CHECK(w.view({ a, b }).advance() == 2);
	w.told.collected = 2;	// the token of step 2 not collected yet: a checkpoint after it waits
	CHECK(w.view({ a, b }).advance() == 0);
	w.told.completed = 0;
	CHECK(!w.view({ a, b }).advance());
	CHECK(w.view({ a, b }).new_start() == 0);
	b.lane.stored = { { 1, 2 } };	// shard 1's checkpoint of step 0 gone: the attempt starts from the empty KV cache
	CHECK(w.view({ a, b }).new_start() == EMPTY);
}
