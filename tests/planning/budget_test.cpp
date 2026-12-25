// Tests of a layout's budget (planning/budget.h) on made-up data: what fits a node's memory in flight and kept, the
// settings it decides, the fullest storage against the device's, and that a data read of its text plans the same.
#include <algorithm>
#include <vector>

#include "planning/budget.h"
#include "tests/check.h"
#include "tests/planning/harness.h"

using namespace planning;
using namespace protocol;

namespace {

// made-up data of 4 layers for two stages of two nodes (four shards), of the settings' context and chunk
ModelData data_of(const Settings &set)
{
	ModelData m = made_up(4, 7);
	m.S = 4;
	m.n_ctx = set.n_ctx;
	m.tokens = set.chunk_len;
	return m;
}

// two budgets alike: the division, the steps and every stage's items
bool alike(const Budget &a, const Budget &b)
{
	bool same = a.first == b.first && a.steps_in_flight == b.steps_in_flight && a.retention_steps == b.retention_steps &&
		    a.table_stages == b.table_stages && a.checkpoint_most == b.checkpoint_most && a.node.size() == b.node.size() &&
		    a.udp.in == b.udp.in && a.udp.out == b.udp.out;
	for (size_t i = 0; same && i < a.node.size(); i++)
		same = a.node[i].first == b.node[i].first && a.node[i].last == b.node[i].last && a.node[i].running() == b.node[i].running() &&
		       a.node[i].loading() == b.node[i].loading() && a.node[i].values_kept == b.node[i].values_kept &&
		       a.node[i].values_in_flight == b.node[i].values_in_flight && a.node[i].serving == b.node[i].serving;
	return same;
}

}	// namespace

TEST(layout_budget)
{
	const Layout l = block_layout(2, 2, 8, 1);
	Settings set;	// 16 steps in flight, 16 kept, a checkpoint every 16
	set.steps_in_flight = set.retention_steps = set.checkpoint_every = 16;
	const ModelData m = data_of(set);
	const device::NetworkSpec net;
	device::DeviceSpec dev;	// no memory said: nothing is refused, the steps are the settings'
	const Budget all = layout_budget(m, l, net, set, UINT64_MAX, dev);
	CHECK(all.fits() && all.steps_in_flight == 16 && all.retention_steps == 16 && all.steps_wanted == 16 && all.kept_wanted == 16);
	CHECK(all.first.size() == 3 && all.first.front() == 0 && all.first.back() == 4 && all.node.size() == 2);
	CHECK(all.node[0].first == 0 && all.node[0].last == all.first[1] - 1 && all.node[1].last == 3);
	CHECK(all.table_stages == std::vector<int>{ 0 } || all.table_stages == (std::vector<int>{ 0, 1 }));	// layer 0's, the PLE layer 1's
	const Settings as_set = all.settings(set);
	CHECK(as_set.steps_in_flight == 16 && as_set.retention_steps == 16 && as_set.checkpoint_every == set.checkpoint_every);
	// a byte less than all of it takes: fewer steps kept, those in flight still the settings' (a prompt's speed first)
	dev.memory = all.heaviest().peak() - 1;
	const Budget less = layout_budget(m, l, net, set, UINT64_MAX, dev);
	CHECK(less.fits() && less.steps_in_flight == 16 && less.retention_steps < 16 && less.retention_steps >= 1);
	CHECK(less.heaviest().peak() <= dev.memory && less.kept_wanted == 16);
	// ... and the settings it decides keep to them, the rest as set
	const Settings fit = less.settings(set);
	CHECK(fit.steps_in_flight == 16 && fit.retention_steps == less.retention_steps && fit.checkpoint_every == set.checkpoint_every);
	CHECK(fit.chunk_len == set.chunk_len && fit.failure_timeout_ms == set.failure_timeout_ms);
	// a byte less than one step kept and all in flight take: fewer in flight, and one kept or two
	Settings one = set;
	one.retention_steps = 1;
	dev.memory = 0;
	dev.memory = layout_budget(m, l, net, one, UINT64_MAX, dev).heaviest().peak() - 1;
	const Budget few = layout_budget(m, l, net, set, UINT64_MAX, dev);
	CHECK(few.fits() && few.steps_in_flight < 16 && few.steps_in_flight >= 1 && few.retention_steps <= 2 && few.steps_wanted == 16);
	// no memory to speak of: one in flight, one kept, refused
	dev.memory = 1000;
	const Budget none = layout_budget(m, l, net, set, UINT64_MAX, dev);
	CHECK(!none.fits() && none.steps_in_flight == 1 && none.retention_steps == 1 && none.refusal().find("heaviest node") != std::string::npos);
	// the sockets' buffers against the device's limits, whatever the memory
	dev.memory = 0;
	dev.sock = { 1000, 1000 };
	CHECK(!layout_budget(m, l, net, set, UINT64_MAX, dev).fits());
	dev.sock = {};
	// a division given is taken as it is; one that is not the layout's stages of the data's layers is refused
	const std::vector<int> given = { 0, 3, 4 }, wrong = { 0, 2, 3 }, short_ = { 0, 4 };
	CHECK(layout_budget(m, l, net, set, UINT64_MAX, dev, &given).first == given);
	CHECK_THROWS(layout_budget(m, l, net, set, UINT64_MAX, dev, &wrong), std::invalid_argument);
	CHECK_THROWS(layout_budget(m, l, net, set, UINT64_MAX, dev, &short_), std::invalid_argument);
	// the graphs kept within the cap: a node no heavier
	CHECK(layout_budget(m, l, net, set, 4, dev).heaviest().peak() < all.heaviest().peak());
	// a data made for another layout, context or chunk is refused
	Settings other = set;
	other.n_ctx = set.n_ctx / 2;
	CHECK_THROWS(layout_budget(m, l, net, other, UINT64_MAX, dev), std::invalid_argument);
	other = set;
	other.chunk_len = set.chunk_len + 1;
	CHECK_THROWS(layout_budget(m, l, net, other, UINT64_MAX, dev), std::invalid_argument);
	CHECK_THROWS(layout_budget(m, block_layout(2, 1, 4, 1), net, set, UINT64_MAX, dev), std::invalid_argument);
	CHECK_THROWS(layout_budget(m, block_layout(3, 2, 8, 1), net, set, UINT64_MAX, dev), std::invalid_argument);
	// the data read of its text plans the same, with a memory and without
	const ModelData read = model_data_of(model_data_text(m));
	CHECK(alike(layout_budget(read, l, net, set, UINT64_MAX, dev), all));
	dev.memory = all.heaviest().peak() - 1;
	CHECK(alike(layout_budget(read, l, net, set, UINT64_MAX, dev), less) && !alike(less, all));
}

// The fullest storage (Budget::stored): the shards the layout has a node hold and their stages' tables, each as a node
// of its stage holds them, and of each lane a longest request's log; a device whose storage holds less refuses the plan
TEST(layout_budget_storage)
{
	const Layout l = block_layout(2, 2, 8, 2);	// two blocks of two shards: stage 0's, stage 1's
	Settings set;
	const ModelData m = data_of(set);
	const device::NetworkSpec net;
	device::DeviceSpec dev;	// no storage said: nothing is refused for it
	const Budget b = layout_budget(m, l, net, set, UINT64_MAX, dev);
	const NodeStored &s = b.stored;
	const uint64_t block0 = 2 * b.node[0].stage.held + b.node[0].stage.tables, block1 = 2 * b.node[1].stage.held + b.node[1].stage.tables;
	CHECK(b.fits() && b.storage == 0 && s.shards == 2 && s.logs > 0 && b.node[0].stage.tables > 0);
	CHECK(s.weights + s.tables == std::max(block0, block1) && s.node == (block0 >= block1 ? 0 : 2));	// node 0 is home 0's, node 2 home 2's
	// every shard in one block: its weights and every stage's tables
	const NodeStored all = layout_budget(m, block_layout(2, 2, 8, 4), net, set, UINT64_MAX, dev).stored;
	CHECK(all.shards == 4 && all.weights == 2 * (b.node[0].stage.held + b.node[1].stage.held) &&
	      all.tables == b.node[0].stage.tables + b.node[1].stage.tables && all.logs == s.logs);
	// a log each lane
	Settings two = set;
	two.requests_at_once = 2;
	CHECK(layout_budget(m, l, net, two, UINT64_MAX, dev).stored.logs == 2 * s.logs);
	// a storage that holds it fits; one that holds less refuses the plan, and says why
	dev.storage.gb = (double)s.all() * 1.001 / 1e9;
	const Budget in = layout_budget(m, l, net, set, UINT64_MAX, dev);
	CHECK(in.fits() && in.storage == dev.storage.bytes());
	dev.storage.gb = (double)s.all() * 0.999 / 1e9;
	const Budget out = layout_budget(m, l, net, set, UINT64_MAX, dev);
	CHECK(!out.fits() && out.refusal().find("storage") != std::string::npos && out.stored.all() == s.all());
}

// the copies of a checkpoint a giver gives: the storages that hold its shard and are not on it, shared among its nodes
TEST(copies_a_giver)
{
	// a node a shard and one more, each storing its home alone: the one more holds the role, and takes none but its
	// home's, which that shard's one node gives
	CHECK(copies_a_giver(block_layout(2, 2, 5, 1)) == 1);
	// two nodes a shard and none more, each storing its home alone: the last holds the role, and its home's other node
	// gives it a copy
	CHECK(copies_a_giver(block_layout(2, 2, 8, 1)) == 1);
	// 20 stages of 16 shards in blocks of five, a node a shard and one more: the four other storages of a block, and in
	// the first block the one more
	CHECK(copies_a_giver(block_layout(20, 16, 321, 5)) == 5);
	// three stages of three shards in blocks of three, 22 nodes: the blocks' shards are stored by nine, seven and six
	// nodes; a shard of the first has three nodes on it (six copies, two each), one of the second two (the last node,
	// whose home is shard 3, holds the role: five copies, three a giver at the most), one of the third two (four copies)
	CHECK(copies_a_giver(block_layout(3, 3, 22, 3)) == 3);
}

