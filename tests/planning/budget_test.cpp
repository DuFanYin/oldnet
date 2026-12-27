// Tests of a layout's budget (planning/budget.h) on made-up data: a node's memory against the
// device's, the fullest storage against the device's, and that a data read of its text plans the same.
#include <algorithm>
#include <vector>

#include "planning/budget.h"
#include "protocol/transport/datagram.h"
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

// two budgets alike: the division and every stage's items
bool alike(const Budget &a, const Budget &b)
{
	bool same = a.first == b.first && a.table_stages == b.table_stages && a.node.size() == b.node.size() &&
		    a.kinds[0].udp.in == b.kinds[0].udp.in && a.kinds[0].udp.out == b.kinds[0].udp.out;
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
	const Settings set;
	const ModelData m = data_of(set);
	const device::NetworkSpec net;
	device::DeviceSpec dev;	// no memory said: nothing is refused
	const Budget all = layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev));
	CHECK(all.fits());
	CHECK(all.first.size() == 3 && all.first.front() == 0 && all.first.back() == 4 && all.node.size() == 2);
	CHECK(all.node[0].first == 0 && all.node[0].last == all.first[1] - 1 && all.node[1].last == 3);
	CHECK(all.table_stages == std::vector<int>{ 0 } || all.table_stages == (std::vector<int>{ 0, 1 }));	// layer 0's, the PLE layer 1's
	// a memory all of it takes: the same plan; a byte less: refused, for nothing of it is less where there is less
	dev.memory = all.heaviest().peak();
	const Budget in = layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev), &all.first);
	CHECK(in.fits() && alike(in, all));
	dev.memory--;
	const Budget over = layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev), &all.first);
	CHECK(!over.fits() && alike(over, all) && over.refusal().find("heaviest node") != std::string::npos);
	// the sockets' buffers against the device's limits, whatever the memory
	dev.memory = 0;
	dev.sock = { 1000, 1000 };
	CHECK(!layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev)).fits());
	dev.sock = {};
	// a division given is taken as it is; one that is not the layout's stages of the data's layers is refused
	const std::vector<int> given = { 0, 3, 4 }, wrong = { 0, 2, 3 }, short_ = { 0, 4 };
	CHECK(layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev), &given).first == given);
	CHECK_THROWS(layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev), &wrong), std::invalid_argument);
	CHECK_THROWS(layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev), &short_), std::invalid_argument);
	// the graphs kept within the cap: a node no heavier
	CHECK(layout_budget(m, l, net, set, 4, device::Devices(dev)).heaviest().peak() < all.heaviest().peak());
	// a data made for another layout, context or chunk is refused
	Settings other = set;
	other.n_ctx = set.n_ctx / 2;
	CHECK_THROWS(layout_budget(m, l, net, other, UINT64_MAX, device::Devices(dev)), std::invalid_argument);
	other = set;
	other.chunk_len = set.chunk_len + 1;
	CHECK_THROWS(layout_budget(m, l, net, other, UINT64_MAX, device::Devices(dev)), std::invalid_argument);
	CHECK_THROWS(layout_budget(m, block_layout(2, 1, 4, 1), net, set, UINT64_MAX, device::Devices(dev)), std::invalid_argument);
	CHECK_THROWS(layout_budget(m, block_layout(3, 2, 8, 1), net, set, UINT64_MAX, device::Devices(dev)), std::invalid_argument);
	// the data read of its text plans the same, with a memory and without
	const ModelData read = model_data_of(model_data_text(m));
	CHECK(alike(layout_budget(read, l, net, set, UINT64_MAX, device::Devices(dev)), all));
	dev.memory = all.heaviest().peak() - 1;
	CHECK(alike(layout_budget(read, l, net, set, UINT64_MAX, device::Devices(dev)), layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev))));
}

// The fullest storage (Budget::stored): the shards the layout has a node hold and their stages' tables, each as a node
// of its stage holds them, and a longest request's log; a device whose storage holds less refuses the plan
TEST(layout_budget_storage)
{
	const Layout l = block_layout(2, 2, 8, 2);	// two blocks of two shards: stage 0's, stage 1's
	Settings set;
	const ModelData m = data_of(set);
	const device::NetworkSpec net;
	device::DeviceSpec dev;	// no storage said: nothing is refused for it
	const Budget b = layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev));
	const NodeStored &s = b.kinds[0].stored;
	const uint64_t block0 = 2 * b.node[0].stage.held + b.node[0].stage.tables, block1 = 2 * b.node[1].stage.held + b.node[1].stage.tables;
	CHECK(b.fits() && b.kinds[0].storage == 0 && s.shards == 2 && s.logs > 0 && b.node[0].stage.tables > 0);
	CHECK(s.logs == (uint64_t)set.n_ctx * s.logs_token);
	CHECK(s.weights + s.tables == std::max(block0, block1) && s.node == (block0 >= block1 ? 0 : 2));	// node 0 is home 0's, node 2 home 2's
	// every shard in one block: its weights and every stage's tables
	const NodeStored all = layout_budget(m, block_layout(2, 2, 8, 4), net, set, UINT64_MAX, device::Devices(dev)).kinds[0].stored;
	CHECK(all.shards == 4 && all.weights == 2 * (b.node[0].stage.held + b.node[1].stage.held) &&
	      all.tables == b.node[0].stage.tables + b.node[1].stage.tables && all.logs == s.logs);
	// a storage that holds it fits; one that holds less refuses the plan, and says why
	dev.storage.gb = (double)s.all() * 1.001 / 1e9;
	const Budget in = layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev));
	CHECK(in.fits() && in.kinds[0].storage == dev.storage.bytes());
	dev.storage.gb = (double)s.all() * 0.999 / 1e9;
	const Budget out = layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev));
	CHECK(!out.fits() && out.refusal().find("storage") != std::string::npos && out.kinds[0].stored.all() == s.all());
}

// A model on one shard is refused, however many nodes are on it, and whatever they hold; on two it is not
TEST(layout_budget_of_one_shard)
{
	const Settings set;
	const auto refusal = [&](int G, int nodes) {
		ModelData m = made_up(4, 7);
		m.P = 1;
		m.S = G;
		m.n_ctx = set.n_ctx;
		m.tokens = set.chunk_len;
		return layout_budget(m, block_layout(G, 1, nodes, 1), device::NetworkSpec{}, set, UINT64_MAX, device::Devices(device::DeviceSpec{})).refusal();
	};
	for (int nodes : { 1, 2, 5 })
		CHECK(refusal(1, nodes).starts_with("a layout of 1 shard"), refusal(1, nodes));
	CHECK(refusal(2, 2).empty(), refusal(2, 2));
}

// Nodes of several kinds of device. Each kind is to hold the heaviest stage, whatever its own nodes' stages, and its own
// nodes' storages; one that does not refuses the plan by its name and its nodes. The conditions are of the kind each
// is hardest on
TEST(layout_budget_by_kind)
{
	const Layout l = block_layout(2, 2, 8, 2);
	const Settings set;
	const ModelData m = data_of(set);
	const device::NetworkSpec net;
	device::DeviceSpec dev;
	dev.gbs = 1e-6;
	dev.storage = { 20, 0.5, 0 };
	const Budget alone = layout_budget(m, l, net, set, UINT64_MAX, device::Devices(dev));
	const uint64_t peak = alone.heaviest().peak();
	const auto with = [&](auto &&change, const std::vector<int> &nodes) {
		device::DeviceSpec other = dev;
		change(other);
		device::Devices devices(dev);
		devices.add("other", other, nodes);
		return layout_budget(m, l, net, set, UINT64_MAX, devices);
	};
	const int light = alone.heaviest().g == 0 ? 2 : 0;	// home on the lighter stage: it is to hold the heavier all the same
	const Budget small = with([&](device::DeviceSpec &d) { d.memory = peak - 1; }, { light, light + 1, light + 4 });
	const std::string why = small.refusal();
	CHECK(small.first == alone.first && small.kinds.size() == 2 && !small.kinds[0].memory && small.kinds[1].memory == peak - 1);
	CHECK(why.starts_with(std::format("device other (nodes {}-{}, {}): the plan's heaviest node takes", light, light + 1, light + 4)), why);
	CHECK(with([&](device::DeviceSpec &d) { d.memory = peak; }, { light }).fits());
	// a kind no node is of asks nothing
	CHECK(with([&](device::DeviceSpec &d) { d.memory = 1; }, {}).fits());
	// the storage: of the kind's own nodes alone. Node 0's block and node 2's hold different weights and tables
	const auto stored = [&](int node) {
		const Budget b = with([](device::DeviceSpec &) {}, { node });
		return b.kinds[1].stored.all();
	};
	const int full = stored(0) > stored(2) ? 0 : 2, less = 2 - full;
	const auto gb = [&](device::DeviceSpec &d) { d.storage.gb = (double)(stored(0) + stored(2)) / 2 / 1e9; };
	CHECK(stored(full) > stored(less) && with(gb, { less }).fits());
	const std::string over = with(gb, { less, full }).refusal();
	CHECK(over.starts_with(std::format("device other (nodes 0, 2): node {}'s storage holds", full)), over);
	// the sockets' limits, and the conditions: a storage half as fast loads a shard in twice the time, a memory half as fast
	// computes a step in as much longer as its reads
	CHECK(with([](device::DeviceSpec &d) { d.sock = { 1000, 1000 }; }, { 5 }).refusal().starts_with("device other (nodes 5): a UDP socket's"));
	const auto conditions_with = [&](const device::DeviceSpec &d) {
		device::Devices devices(dev);
		devices.add("other", d, { 5 });
		return conditions(demands_of(m, l, alone.first, dev.gbs), l, net, set, devices);
	};
	const Conditions same = conditions_with(dev);
	device::DeviceSpec slow = dev, fast = dev;
	slow.storage.mbs = 10, slow.storage.ms = 1, slow.gbs /= 2;
	fast.storage.mbs = 40, fast.gbs *= 2;
	const Conditions slower = conditions_with(slow), faster = conditions_with(fast);
	CHECK(std::abs(slower.load_s - 2 * same.load_s) < 1e-8 && slower.step_s > same.step_s && slower.trip_s == same.trip_s && slower.pull_s == same.pull_s);
	CHECK(faster.load_s == same.load_s && faster.step_s == same.step_s);
	// ... and a core of its own, busier with each datagram than the nominal one, has its all-reduces take longer
	device::DeviceSpec busy = dev;
	busy.core.in = busy.core.out = 1000000;
	CHECK(conditions_with(busy).step_s > same.step_s && conditions_with(busy).load_s == same.load_s);
}

// What a program reads of a budget says what it is refused by: each thing taken beside what there is of it, on the kind of
// device it is hardest on; and what a token's logs take
TEST(budget_figures)
{
	const Layout l = block_layout(2, 2, 8, 2);
	const Settings set;
	const ModelData m = data_of(set);
	device::DeviceSpec dev, small;
	dev.gbs = small.gbs = 1e-6;
	dev.memory = 1ull << 40, small.memory = 1000;
	dev.sock = { 1 << 20, 1 << 30 };
	small.storage.gb = 2e-6;
	device::Devices devices(dev);
	devices.add("small", small, { 5 });
	const Budget b = layout_budget(m, l, device::NetworkSpec{}, set, UINT64_MAX, devices);
	const auto has = [&](const std::string &name, uint64_t x) { return (" " + b.figures() + " ").find(std::format(" {} {} ", name, x)) != std::string::npos; };
	CHECK(b.kinds[0].stored.logs_token > 0 && has("logs_token_bytes", b.kinds[0].stored.logs_token), b.figures());
	CHECK(has("shards", 4) && has("shards_least", 2) && has("peak_bytes", b.heaviest().peak()) && has("memory_bytes", 1000), b.figures());
	CHECK(has("stored_bytes", b.kinds[1].stored.all()) && has("storage_bytes", 2000), b.figures());
	CHECK(has("receive_bytes", (uint64_t)b.kinds[0].udp.in / 2) && has("rmem_max", 1 << 20) && has("wmem_max", 1 << 30), b.figures());
	const Budget unsaid = layout_budget(m, l, device::NetworkSpec{}, set, UINT64_MAX, device::Devices(device::DeviceSpec{}));
	CHECK(unsaid.figures().ends_with("peak_bytes 0 memory_bytes 0 stored_bytes 0 storage_bytes 0 receive_bytes 0 rmem_max 0 send_bytes 0 wmem_max 0"), unsaid.figures());
}

// Each all-reduce of a stage's layers is counted once: the last of a stage that hands on is the handoff, which the stage
// does not wait at; the last stage hands none on
TEST(demands_count_each_allreduce_once)
{
	const Settings set;
	ModelData m = data_of(set);
	m.handoff_token = 9;
	const std::vector<int> first{ 0, 2, m.n_layer() };	// (layers 0 and 1, the PLE layer: two all-reduces and three)
	const Demands d = demands_of(m, block_layout(2, 2, 8, 2), first, 1e-6);
	CHECK(d.shape.stages[0].allreduces.size() == 4 && d.shape.stages[0].handoff.added == 9);
	CHECK(d.shape.stages[1].allreduces.size() == 4 && d.shape.stages[1].handoff == AllreduceBytes{});
}

// What every node goes by alike is of the plan, not of the device that reckons it: with nodes of several kinds, the
// layers are divided as with the nominal device alone (of the least memory), and the group's identity (group_identity) is one,
// whatever the other kinds are and whichever nodes are of them. A node that took its own device for the nominal one
// would come to another division, and be of another group
TEST(layout_budget_of_one_group)
{
	const Layout l = block_layout(2, 2, 8, 2);
	const Settings set;
	ModelData m = made_up(7, 7);
	m.S = 4;
	m.n_ctx = set.n_ctx;
	m.tokens = set.chunk_len;
	device::NetworkSpec net;
	const auto identity = [&](const device::Devices &devices) {
		const Budget b = layout_budget(m, l, net, set, UINT64_MAX, devices);
		Layout of = l;
		of.table_stages = b.table_stages;
		return group_identity(of, terms_of(set, demands_of(m, l, b.first, devices.nominal().gbs).shape), timing_of(set));
	};
	device::DeviceSpec nominal, other;
	nominal.gbs = 1e-7;
	other.gbs = 1e-3;
	nominal.memory = other.memory = 1ull << 40;	// (which any division fits: the speed settles it)
	other.core = { 1000, 1000, 1000, 1000 };
	other.storage = { 5, 1, 0 };
	const uint32_t group = identity(device::Devices(nominal));
	for (const std::vector<int> &nodes : { std::vector<int>{ 0 }, { 1, 3, 6 }, { 0, 1, 2, 3, 4, 5, 6, 7 } }) {
		device::Devices devices(nominal);
		devices.add("other", other, nodes);
		CHECK(identity(devices) == group);
	}
	CHECK(identity(device::Devices(other)) != group);	// (its division is another: this sees a node that takes its own)
}
