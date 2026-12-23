// Tests of the coordinator's judgements (protocol/coordinator/rules.h) on records built by hand: two stages of one shard, nodes 0
// and 2 on shard 0, nodes 1 and 3 on shard 1; a prompt of one step and four steps more (steps 0 to 4), one step kept.
#include <deque>
#include <utility>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/request_steps.h"
#include "protocol/coordinator/rules.h"
#include "tests/check.h"

using namespace protocol;

namespace {

// the group's terms with a model's shape of layout l, a step waiting at no all-reduce
Terms terms_on(const Layout &l)
{
	Terms t;
	t.model = ModelShape(l.G);
	return t;
}

struct World {
	const Layout layout = block_layout(2, 1, 4, 1);
	const Graph graph{ layout, terms_on(layout) };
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

// Whether a value will be made is asked of each node's record by itself. Node 0 took node 2's KV cache after step 3 and
// made none of the steps up to it; node 2's record is the older, and says step 2. Step 3 of stage 0, which node 1 takes
// next, is not lost: by its own record node 2 is still to make it. (By the shard's progress alone, 3, it would be lost,
// and shard 1 stalled.) Lost once every node of the shard is past it holding nothing of it, or the only one before it
// is left behind by the low watermark
TEST(rules_will_make_by_node)
{
	const World w;
	auto took = w.on(0, 0, 3);
	took.lane.since = 3;
	const View v = w.view({ took, w.on(2, 0, 2), w.on(1, 1, 2) });
	CHECK(v.progress(0) == 3 && !v.to_come(0, 3) && v.to_come(1, 3) && v.will_make(0, 3));
	CHECK(!v.stalled(0) && !v.stalled(1));
	const View made = w.view({ took, w.on(2, 0, 3), w.on(1, 1, 2) });	// node 2 heard at step 3, which it made: it holds it
	CHECK(!made.will_make(0, 3) && !made.stalled(1));
	auto took_too = w.on(2, 0, 3);
	took_too.lane.since = 3;
	const View none = w.view({ took, took_too, w.on(1, 1, 2) });
	CHECK(!none.will_make(0, 3) && none.stalled(1));
	// node 2 two steps behind the low watermark, one kept: on stage 0, of one shard, its step takes tokens alone, which
	// are kept for good; it goes on, and what it is to make is not lost
	const View behind = w.view({ took, w.on(2, 0, 0), w.on(1, 1, 2) });
	CHECK(behind.goes_on(0, w.on(2, 0, 0).lane) && behind.will_make(0, 3) && !behind.stalled(1));
	// a node of the next stage as far behind takes what stage 0 hands on, which is kept no more: it does not go on
	CHECK(!behind.goes_on(1, w.on(3, 1, 0).lane) && behind.goes_on(1, w.on(3, 1, 1).lane));
	// a shard no node serves: the node assigned to it works from the attempt's start
	CHECK(w.view({ w.on(1, 1, 2) }).will_make(0, 0) && w.view({ w.on(1, 1, 2) }).will_make(0, 3));
}

// What a node made stays with it when it lets go of its KV cache (the spec's Assign leaves a node its values), and is
// held wherever the node is now. Node 2 made steps 2 and 3 on shard 0 and was put on shard 1; node 0 took a KV cache
// after step 3 and made neither. Step 3 of stage 0, which node 1 takes next, is held, by node 2: nothing stalls. Had
// node 2 brought nothing, it would be lost, and shard 1 stalled: one recomputation more
TEST(rules_made_before_is_held)
{
	const World w;
	auto took = w.on(0, 0, 3);
	took.lane.since = 3;
	auto moved = w.on(2, 1, NONE);
	CHECK(w.view({ took, moved, w.on(1, 1, 2) }).stalled(1));
	moved.lane.made = { Made{ 0, 1, 3 } };
	const View v = w.view({ took, moved, w.on(1, 1, 2) });
	CHECK(!v.stalled(1) && !v.stalled(0));
	// ... holding the coordinator's role as well
	moved.self.role = true;
	CHECK(!w.view({ took, moved, w.on(1, 1, 2) }).stalled(1));
	// ... but a step the low watermark has left the retention behind
	World later;
	later.told.watermark = 4;
	CHECK(later.view({ took, moved, w.on(1, 1, 2) }).stalled(1));
}

// the checkpoint the coordinator names to be completed next: the latest every shard's storage holds, after the completed
// one and before the tokens collected; with no copies kept, one every shard's storage holds is complete. An attempt's
// start: the completed checkpoint if every shard's is held
TEST(rules_checkpoints)
{
	World w;
	auto a = w.on(0, 0, 3), b = w.on(1, 1, 2);
	a.lane.stored = { { 0, 0 }, { 0, 2 } };
	b.lane.stored = { { 1, 0 } };
	const auto stored = [&](bool copies = false) { return w.view({ a, b }).checkpoints(copies); };
	CHECK(stored().latest(EMPTY) == 0 && stored().of_every_shard(0) && stored().complete(0) && !stored().of_every_shard(2) && !stored().complete(2));
	b.lane.stored.push_back({ 1, 2 });
	CHECK(stored().latest(EMPTY) == 2 && stored().latest(0) == 2 && !stored().latest(2) && stored().complete(2) && stored().complete(0));
	w.told.collected = 2;	// the token of step 2 not collected yet: a checkpoint after it waits
	CHECK(stored().latest(EMPTY) == 0 && !stored().of_every_shard(2));
	w.told.completed = 0;
	CHECK(!stored().latest(EMPTY) && !stored().of_every_shard(0));
	CHECK(w.view({ a, b }).new_start() == 0);
	b.lane.stored = { { 1, 2 } };	// shard 1's checkpoint of step 0 gone: the attempt starts from the empty KV cache
	CHECK(w.view({ a, b }).new_start() == EMPTY);
}

// copies (Terms::checkpoint_copies): where a believed node whose storage holds a shard's weights is not on the shard
// (it serves another, or holds the coordinator's role), a checkpoint is completed only once such a node stores the
// shard's too: the shard goes to it once its own nodes are lost
TEST(rules_checkpoint_copies)
{
	World w;
	auto a = w.on(0, 0, 3), b = w.on(1, 1, 2), moved = w.on(2, 1, 2);	// node 2's storage holds shard 0; it serves shard 1
	a.lane.stored = { { 0, 0 } };
	b.lane.stored = { { 1, 0 } };
	// every shard's storage holds it: it may be the one being completed; complete only with no copies kept
	CHECK(w.view({ a, b, moved }).checkpoints(false).complete(0));
	CHECK(w.view({ a, b, moved }).checkpoints(true).of_every_shard(0) && w.view({ a, b, moved }).checkpoints(true).latest(EMPTY) == 0);
	CHECK(!w.view({ a, b, moved }).checkpoints(true).complete(0));
	moved.lane.stored = { { 0, 0 } };
	CHECK(w.view({ a, b, moved }).checkpoints(true).complete(0));
	// ... every shard's stored by some believed node all the same, a copy as good as the shard's own
	CHECK(w.view({ b, moved }).checkpoints(true).complete(0) && !w.view({ a, moved }).checkpoints(true).of_every_shard(0));
	// with every node on a shard its storage holds, and with none of them believed: the shards' own alone
	CHECK(w.view({ a, b }).checkpoints(true).complete(0) && w.view({ a, b, w.on(3, 1, 2) }).checkpoints(true).complete(0));
	// the coordinator's node is off its home too
	auto role = w.on(3, 1, 2);
	role.self.role = true;
	CHECK(!w.view({ a, b, role }).checkpoints(true).complete(0));
	role.lane.stored = { { 1, 0 } };
	CHECK(w.view({ a, b, role }).checkpoints(true).complete(0));
	// a later one every shard's storage holds, not copied yet: the next to be named, while the one before is complete
	a.lane.stored.push_back({ 0, 16 });
	b.lane.stored.push_back({ 1, 16 });
	w.told.collected = 17;
	const View::Checkpoints later = w.view({ a, b, role }).checkpoints(true);
	CHECK(later.latest(0) == 16 && later.of_every_shard(16) && !later.complete(16) && later.complete(0));
}
