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

// a shard is stalled once every node believed on it follows the attempt and says itself that it is stuck
TEST(rules_stalled)
{
	const World w;
	auto a = w.on(1, 1, 2), b = w.on(3, 1, 0);
	// one of the shard's two says so: the other goes on, nothing stalls
	b.lane.stuck = true;
	CHECK(!w.view({ w.on(0, 0, 3), a, b }).stalled(1));
	// both: stalled, and that shard alone
	a.lane.stuck = true;
	CHECK(w.view({ w.on(0, 0, 3), a, b }).stalled(1) && !w.view({ w.on(0, 0, 3), a, b }).stalled(0));
	// ... not while a node of the shard follows another attempt (it is told the attempt first)
	auto behind = b;
	behind.lane.attempt = Attempt{ 0, EMPTY };
	CHECK(!w.view({ a, behind }).stalled(1));
	// ... nor once the request is done, nor of a shard no node serves (Assign's)
	World done;
	done.told.done = true;
	CHECK(!done.view({ a, b }).stalled(1));
	CHECK(!w.view({ w.on(0, 0, 3) }).stalled(1));
	// a node holding the coordinator's role serves no shard
	auto role = a;
	role.lane.stuck = false;
	role.self.role = true;
	CHECK(w.view({ role, b }).stalled(1));
}

// the checkpoint the coordinator names to be completed next: the latest every shard's storage holds, after the completed
// one, whatever tokens the requester has; with no copies kept, one every shard's storage holds is complete. An attempt's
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
	w.told.collected = 2;	// the token of step 2 not collected yet: the last stage's checkpoint carries it, nothing waits
	CHECK(stored().latest(EMPTY) == 2 && stored().complete(2));
	w.told.completed = 0;
	CHECK(stored().latest(EMPTY) == 2 && !stored().of_every_shard(0));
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
