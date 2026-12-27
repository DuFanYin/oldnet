#include "planning/budget.h"

#include <format>
#include <print>
#include <stdexcept>

#include "protocol/transport/datagram.h"
#include "protocol/base/names.h"
#include "protocol/node/node.h"

using namespace protocol;

namespace planning {

namespace {

// a token's values of a node of a stage that reads the tables of `rows` bytes a token (none: it reads none, or holds
// them); rows_most: the most a stage reads, which a node whose storage holds the tables reads for it
ValueBytes value_bytes(const ModelData &c, uint64_t rows, uint64_t rows_most)
{
	return ValueBytes{ c.sums_token, c.allreduces_layer, c.ple_sum_token, c.partial_most_token, c.hand_token, c.handoff_token, rows, rows_most };
}

// the rows a token of the tables a node of stage n reads, by the layout's stages that read them (tl): layer 0's, the
// PLE layer's
uint64_t rows_read(const ModelData &c, const Layout &tl, const NodeBudget &n)
{
	return tl.reads_tables(n.g) ? (n.first == 0 ? c.rows_raw_embd : 0) + (n.stage.ple ? c.rows_raw_ple : 0) : 0;
}

// Of these nodes, the one whose storage holds the most by the layout (NodeStored), of budget b's division, its stages that
// read tables and its items
NodeStored stored_most(const ModelData &c, const Layout &layout, const Settings &set, const Budget &b, const std::vector<int> &nodes)
{
	Layout tl = layout;
	tl.table_stages = b.table_stages;
	NodeStored most;
	for (const NodeBudget &n : b.node) {
		const RequestValues v = step_values(tl, 1, value_bytes(c, rows_read(c, tl, n), c.rows_raw_embd + c.rows_raw_ple));
		most.logs_token = std::max(most.logs_token, v.of_stage((uint64_t)n.stage.layers, n.stage.ple));
	}
	most.logs = (uint64_t)set.n_ctx * most.logs_token;
	for (int x : nodes) {
		NodeStored s;
		s.node = x;
		s.shards = (int)layout.stores[(size_t)x].size();
		for (int q : layout.stores[(size_t)x])
			s.weights += b.node.at((size_t)layout.stage(q)).stage.held;
		for (int g : tl.tables_held(x))
			s.tables += b.node.at((size_t)g).stage.tables;
		s.logs = most.logs;
		s.logs_token = most.logs_token;
		if (s.all() > most.all() || most.node < 0)
			most = s;
	}
	return most;
}

// what the budget takes besides the model's data, the layout and the settings: the network, the least memory a node has,
// the nominal device's memory's bandwidth, the cap of the graphs a node keeps
struct World {
	const device::NetworkSpec &net;
	uint64_t memory;
	Speeds speeds;
	uint64_t graph_cap;
};

// the budget of the layout and set on data c, as they are set
Budget budget_as_set(const ModelData &c, const Layout &layout, const Settings &set, const World &w, const std::vector<int> *given)
{
	// the division not made yet, of no shape
	const Terms terms = terms_of(set, ModelShape{});
	const Timing times = timing_of(set);
	const int tokens = set.chunk_len;
	auto cost = [&](int a, int e) { return stage_cost(c, a, e, w.graph_cap); };
	Budget b;
	const uint64_t net_bytes = network_bound(udp_room(w.net, set, layout, {}));
	// a token's rows of the tables, the most of a stage's: both tables are read on one stage at most
	const uint64_t rows_most = c.rows_raw_embd + c.rows_raw_ple;
	// what a node holds of the protocol's at most (Node::held_most), the values as on a stage that reads the tables, the
	// most: none of it hangs on the division
	Layout any = layout;
	any.table_stages.clear();
	for (int gi = 0; gi < layout.G; gi++)
		any.table_stages.push_back(gi);
	// a division's shape, as a node is told it: each stage's weights and tables in its storage, by which a node marks the
	// ranges it pulls, and its all-reduces, by which it keeps what others ask of it
	const auto shape_of = [&](const std::vector<int> &first) {
		ModelShape shape((int)first.size() - 1);
		for (size_t gi = 0; gi + 1 < first.size(); gi++) {
			const StageCost s = cost(first[gi], first[gi + 1]);
			shape.stages[gi].shard_bytes = s.held;
			shape.stages[gi].tables_bytes = s.tables;
			for (int il = first[gi]; il < first[gi + 1]; il++)
				for (const ModelData::Allreduce &a : c.layer[(size_t)il].allreduces)
					shape.stages[gi].allreduces.push_back({ a.own, a.added });
		}
		return shape;
	};
	for (int round = 0; round < 8; round++) {
		// what a node holds of the protocol's at most (Node::held_most), by the shape as known so far
		const Terms shaped = round > 0 ? terms_of(set, shape_of(b.first)) : terms;
		const Node::HeldMost h = Node::held_most(any, shaped, times, tokens, value_bytes(c, rows_most, rows_most));
		const RequestValues &v = h.values;
		MemoryOverhead bs;
		bs.per_layer = v.kept_layer + v.flight_layer;
		bs.ple = v.kept_ple + v.flight_ple;
		bs.running = v.kept + v.flight + net_bytes + h.serving + h.tables + h.pulled + fixed_running;
		bs.loading = net_bytes + h.tables + h.pulled + fixed_loading;
		const std::vector<int> first = given ? *given : divide_layers(c, layout.G, bs, w.speeds, w.graph_cap, w.memory);
		const bool same = round > 0 && first == b.first;
		b.first = first;
		if (same)
			break;
	}
	const int G = (int)b.first.size() - 1;
	Layout tl = layout;	// the division's stages that read tables, and so ask for their rows or give them
	for (int gi = 0; gi < G; gi++)
		if (cost(b.first[gi], b.first[gi + 1]).tables > 0)
			b.table_stages.push_back(gi);
	tl.table_stages = b.table_stages;
	const Terms shaped = terms_of(set, shape_of(b.first));
	for (int gi = 0; gi < layout.G; gi++) {
		NodeBudget n;
		n.g = gi;
		n.first = b.first[gi];
		n.last = b.first[gi + 1] - 1;
		n.stage = cost(n.first, n.last + 1);
		const Node::HeldMost h = Node::held_most(tl, shaped, times, tokens, value_bytes(c, rows_read(c, tl, n), rows_most));
		const RequestValues &sv = h.values;
		n.values_kept = (uint64_t)n.stage.layers * sv.kept_layer + (n.stage.ple ? sv.kept_ple : 0) + sv.kept;
		n.values_in_flight = (uint64_t)n.stage.layers * sv.flight_layer + (n.stage.ple ? sv.flight_ple : 0) + sv.flight;
		n.graphs = n.stage.graphs;
		n.network = net_bytes;
		n.serving = h.serving;
		n.tables = h.tables;
		n.pulled = h.pulled;
		b.node.push_back(n);
	}
	return b;
}

} // namespace

std::string layout_refusal(const Layout &layout)
{
	if (layout.S >= shards_least)
		return "";
	return std::format("a layout of {} shard: a node alone on it begins no request, for it has no other to hear how far the requests' numbers "
			   "are; the protocol is of a model over two shards at the least", layout.S);
}

Budget layout_budget(const ModelData &c, const Layout &layout, const device::NetworkSpec &net, const Settings &set, uint64_t graph_cap,
		     const device::Devices &devices, const std::vector<int> *given)
{
	if (c.P != layout.P || c.S != layout.S || c.n_ctx != set.n_ctx || c.tokens != std::max(set.chunk_len, 1))
		throw std::invalid_argument(std::format("the model's data is of {} nodes a stage, {} shards, n_ctx {} and steps of {} tokens: the layout "
							"and the settings say {}, {}, {} and {}", c.P, c.S, c.n_ctx, c.tokens, layout.P, layout.S,
							set.n_ctx, std::max(set.chunk_len, 1)));
	if (given && ((int)given->size() != layout.G + 1 || given->front() != 0 || given->back() != c.n_layer()))
		throw std::invalid_argument(std::format("a division of {} layers in {} stages: {} first layers and the number of layers", c.n_layer(),
							layout.G, layout.G));
	const std::map<int, std::vector<int>> kinds = devices.of_nodes(layout.N);
	uint64_t least = 0;	// the least memory said
	for (const auto &[k, nodes] : kinds)
		if (const uint64_t memory = devices.kinds[(size_t)k].spec.memory; memory && (!least || memory < least))
			least = memory;
	const double gbs = devices.nominal().gbs;
	const World w{ net, least, Speeds{ net, gbs }, graph_cap };
	Budget b = budget_as_set(c, layout, set, w, given);
	b.shards = layout.S;
	b.layout_refused = layout_refusal(layout);
	b.graph_cap = graph_cap;
	b.chosen = Chosen{ set.failure_timeout_ms / 1e3, set.poll_ms / 1e3, set.meet_ms / 1e3 };
	b.numbers = numbers(conditions(demands_of(c, layout, b.first, gbs), layout, net, set, devices), b.chosen);
	for (const auto &[k, nodes] : kinds) {
		const auto &[name, dev] = devices.kinds[(size_t)k];
		b.kinds.push_back({ kinds.size() > 1 ? name : "", nodes, dev.memory, dev.storage.bytes(), stored_most(c, layout, set, b, nodes),
				    udp_room(net, set, layout, dev.sock) });
	}
	return b;
}

Demands demands_of(const ModelData &m, const Layout &layout, const std::vector<int> &first, double gbs)
{
	const Speeds v{ {}, gbs };
	Demands d;
	d.shape = ModelShape(layout.G);
	for (int g = 0; g < layout.G; g++) {
		const int a = first[(size_t)g], e = first[(size_t)g + 1];
		const StageCost s = stage_cost(m, a, e);
		ModelShape::Stage &stage = d.shape.stages[(size_t)g];
		for (int il = a; il < e; il++)
			for (const ModelData::Allreduce &r : m.layer[(size_t)il].allreduces)
				stage.allreduces.push_back({ r.own, r.added });
		if (layout.P > 1 && g + 1 < layout.G) {	// its last all-reduce is the handoff: it waits there for no sum
			stage.allreduces.pop_back();
			stage.handoff.added = m.handoff_token;
		}
		stage.handed_bytes = g + 1 < layout.G ? m.hand_token : m.embd_token;
		stage.shard_bytes = s.held;
		stage.tables_bytes = s.tables;
		d.reads_s.push_back(read_ms(v, s.read - m.head_rows.read - (e == m.n_layer() ? m.head_mix.read : 0)) / 1e3);
	}
	return d;
}

StageStep stage_step(const ModelShape &shape, int g, double compute_s, int T, int P, const device::NetworkSpec &net, const Settings &set)
{
	Terms terms = terms_of(set, shape);
	terms.link.up_mbit = net.up_mbit;
	terms.link.trip_ns = (uint64_t)std::llround(net.trip_ms() * 1e6);
	StageStep x{ compute_s + (net.trip_ms() / 1e3 + set.tick_ms / 1e3), protocol::step_up_bytes(P, terms, g, T) };
	const auto add = [&](const AllreduceBytes &a, bool handoff) {
		const size_t own = a.own * (size_t)T, bytes = own + a.added * (size_t)T;
		const bool slices = terms.allreduce_slices && device::allreduce_in_slices(net.up_mbit, net.trip_ms(), P, bytes, own, handoff);
		x.s += device::allreduce_ms(net, P, bytes, slices, own, handoff) / 1e3;
	};
	const ModelShape::Stage &stage = shape.stages[(size_t)g];
	for (const AllreduceBytes &a : stage.allreduces)
		add(a, false);
	if (stage.handoff != AllreduceBytes{})
		add(stage.handoff, true);
	return x;
}

Conditions conditions(const Demands &m, const Layout &layout, const device::NetworkSpec &net, const Settings &set, const device::Devices &devices)
{
	Conditions c;
	c.N = layout.N;
	c.G = layout.G;
	c.P = layout.P;
	c.trip_s = net.trip_ms() / 1e3;
	c.tick_s = set.tick_ms / 1e3;
	c.up_mbit = net.up_mbit;
	c.loss = set.loss;
	const std::map<int, std::vector<int>> kinds = devices.of_nodes(layout.N);
	for (int g = 0; g < layout.G; g++) {
		const ModelShape::Stage &stage = m.shape.stages[(size_t)g];
		for (const auto &[k, nodes] : kinds) {
			const device::DeviceSpec &dev = devices.kinds[(size_t)k].spec;
			device::NetworkSpec own = net;
			own.core = dev.core;
			const device::Slower slower = devices.slower(k);
			const double compute_s = slower.reads * m.reads_s[(size_t)g] + (m.ops_s.empty() ? 0 : slower.ops * m.ops_s[(size_t)g]);
			c.step_s = std::max(c.step_s, stage_step(m.shape, g, compute_s, 1, layout.P, own, set).s);
			c.load_s = std::max(c.load_s, (double)dev.storage.ns(1, stage.shard_bytes) / 1e9);
		}
		c.pull_s = std::max(c.pull_s, pull_s((double)stage.shard_bytes, net.up_mbit));
	}
	return c;
}

const NodeBudget &Budget::heaviest() const
{
	size_t h = 0;
	for (size_t i = 1; i < node.size(); i++)
		if (node[i].peak() > node[h].peak())
			h = i;
	return node.at(h);
}

const KindBudget &Budget::kind_of(int node) const
{
	return *std::find_if(kinds.begin(), kinds.end(), [&](const KindBudget &k) { return std::find(k.nodes.begin(), k.nodes.end(), node) != k.nodes.end(); });
}

std::string KindBudget::who() const
{
	if (name.empty())
		return "";
	std::string which;
	for (size_t i = 0, j; i < nodes.size(); i = j) {
		for (j = i + 1; j < nodes.size() && nodes[j] == nodes[j - 1] + 1; j++)
			;
		which += std::format("{}{}{}", which.empty() ? "" : ", ", nodes[i], j > i + 1 ? std::format("-{}", nodes[j - 1]) : "");
	}
	return std::format("device {} (nodes {}): ", name, which);
}

std::string Budget::refusal() const
{
	if (!layout_refused.empty())
		return layout_refused;
	for (const KindBudget &k : kinds)
		if (k.memory && heaviest().peak() > k.memory)
			return std::format("{}the plan's heaviest node takes {:.2f} MiB, more than its memory, {:.2f} MiB", k.who(), heaviest().peak() / 1048576.0,
					   k.memory / 1048576.0);
	for (const KindBudget &k : kinds)
		if (const NodeStored &s = k.stored; k.storage && s.all() > k.storage)
			return std::format("{}node {}'s storage holds {:.2f} GB by the layout (the weights of its {} shards {:.2f}, tables {:.2f}, a longest "
					   "request's logs {:.2f}), more than the device's storage, {:.2f} GB",
					   k.who(), s.node, s.all() / 1e9, s.shards, s.weights / 1e9, s.tables / 1e9, s.logs / 1e9, k.storage / 1e9);
	if (!numbers.fails.empty())
		return std::format("{}: {}", numbers.fails.front().setting, numbers.fails.front().why);
	for (const KindBudget &k : kinds)
		if (const std::string over = bufs_over(k.udp); !over.empty())
			return k.who() + over;
	return "";
}

void Budget::print(FILE *f) const
{
	auto mib = [](uint64_t b) { return b / 1048576.0; };
	std::println(f, "# stage layers  weights kv_cache kept flight graphs network serving nodes pulled scratch fixed pages  running  "
		   "loading(+buffers +fixed)  peak  (MiB); read a token (MiB); tables stored (GiB)");
	for (const NodeBudget &n : node)
		std::println(f, "stage {} {}-{}  {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f}  {:.2f}  {:.2f} ({:.2f} {:.2f})  "
			   "{:.2f}  read {:.2f}  tables {:.2f}",
			n.g, n.first, n.last, mib(n.stage.held), mib(n.stage.kv_cache), mib(n.values_kept), mib(n.values_in_flight),
			mib(n.graphs), mib(n.network), mib(n.serving), mib(n.tables), mib(n.pulled), mib(n.stage.scratch), mib(fixed_running),
			mib(n.pages()), mib(n.running()), mib(n.loading()), mib(n.stage.load_bytes()), mib(fixed_loading), mib(n.peak()),
			mib(n.stage.read), n.stage.tables / 1073741824.0);
	if (!layout_refused.empty())
		std::println(f, "layout: DOES NOT FIT: {}", layout_refused);
	const NodeBudget &h = heaviest();
	// the graphs: what one KV cache's need (graphs_kept), at most the cap
	std::println(f, "graphs: what they need, at most the cap ({}): the heaviest stage's {:.2f} MiB",
		graph_cap == UINT64_MAX ? "none" : std::format("{:.2f} MiB", mib(graph_cap)), mib(h.stage.graphs_need));
	for (const KindBudget &k : kinds) {
		const std::string who = k.who();
		// the sockets: what one asks at most (half the kernel's count), against the device's limits
		const std::string over = bufs_over(k.udp);
		const std::string verdict = !k.udp.max.said() ? "the plan says no limits (socket_max)"
					    : over.empty()    ? std::format("the device's net.core.rmem_max {}, wmem_max {}: fit",
								     k.udp.max.rmem, k.udp.max.wmem)
							      : "DOES NOT FIT: " + over;
		std::println(f, "{}sockets: a UDP socket asks at most {} bytes to receive, {} to send; {}",
			who, k.udp.in / 2, k.udp.out / 2, verdict);
		if (k.memory) {
			const bool in = h.peak() <= k.memory;
			std::println(f, "{}heaviest stage {}: {:.2f} MiB of {:.2f}: {} by {:.2f} MiB", who, h.g, mib(h.peak()), mib(k.memory),
				in ? "fits" : "DOES NOT FIT", in ? mib(k.memory - h.peak()) : mib(h.peak() - k.memory));
		} else
			std::println(f, "{}heaviest stage {}: {:.2f} MiB", who, h.g, mib(h.peak()));
		// the fullest storage, against the device's
		const NodeStored &s = k.stored;
		const bool in = s.all() <= k.storage;
		std::println(f, "{}storage: node {} holds the most, {:.2f} GB: the weights of its {} shards {:.2f}, tables {:.2f}, a longest request's logs {:.2f}{}",
			     who, s.node, s.all() / 1e9, s.shards, s.weights / 1e9, s.tables / 1e9, s.logs / 1e9,
			     !k.storage ? std::string()
					: std::format("; of the device's {:.2f} GB: {} by {:.2f} GB", k.storage / 1e9, in ? "fits" : "DOES NOT FIT",
						      (in ? k.storage - s.all() : s.all() - k.storage) / 1e9));
	}
	numbers.print(f, chosen);
	std::println(f, "figures: {}", figures());
}

std::string Budget::figures() const
{
	uint64_t logs_token = 0;
	for (const KindBudget &k : kinds)
		logs_token = std::max(logs_token, k.stored.logs_token);
	// of what a node takes and its device has (0: not said), on the kind it takes the most of
	const auto hardest = [&](const char *takes, const char *has, auto &&of) {
		std::pair<uint64_t, uint64_t> most;
		for (const KindBudget &k : kinds)
			if (const std::pair<uint64_t, uint64_t> x = of(k); x.second && (!most.second || (double)x.first / x.second > (double)most.first / most.second))
				most = x;
		return std::format(" {} {} {} {}", takes, most.first, has, most.second);
	};
	const uint64_t peak = heaviest().peak();
	return std::format("{} logs_token_bytes {} shards {} shards_least {}", numbers.figures(chosen), logs_token, shards, shards_least) +
	       hardest("peak_bytes", "memory_bytes", [&](const KindBudget &k) { return std::pair{ peak, k.memory }; }) +
	       hardest("stored_bytes", "storage_bytes", [](const KindBudget &k) { return std::pair{ k.stored.all(), k.storage }; }) +
	       hardest("receive_bytes", "rmem_max", [](const KindBudget &k) { return std::pair{ (uint64_t)k.udp.in / 2, (uint64_t)k.udp.max.rmem }; }) +
	       hardest("send_bytes", "wmem_max", [](const KindBudget &k) { return std::pair{ (uint64_t)k.udp.out / 2, (uint64_t)k.udp.max.wmem }; });
}

}	// namespace planning
