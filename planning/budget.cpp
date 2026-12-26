#include "planning/budget.h"

#include <format>
#include <print>
#include <stdexcept>

#include "protocol/transport/datagram.h"
#include "protocol/base/names.h"
#include "protocol/node.h"

using namespace protocol;

namespace planning {

namespace {

// a checkpoint's bytes of a node of stage cost s: its head (eight numbers), the tokens, the KV cache; and the tokens its
// steps gave, the last stage's (Lane::tokens_with)
uint64_t checkpoint_of(const StageCost &s, int n_ctx)
{
	return s.kv_cache + 8 * sizeof(int32_t) + 2 * (uint64_t)n_ctx * sizeof(int32_t);
}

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

// The node whose storage holds the most by the layout (NodeStored), of budget b's division, its stages that read
// tables and its items
NodeStored stored_most(const ModelData &c, const Layout &layout, const Settings &set, const Budget &b)
{
	Layout tl = layout;
	tl.table_stages = b.table_stages;
	NodeStored most;
	for (const NodeBudget &n : b.node) {
		const RequestValues v = step_values(tl, 1, value_bytes(c, rows_read(c, tl, n), c.rows_raw_embd + c.rows_raw_ple));
		most.logs = std::max(most.logs, (uint64_t)std::max(set.requests_at_once, 1) * (uint64_t)set.n_ctx * v.of_stage((uint64_t)n.stage.layers, n.stage.ple));
	}
	for (int x = 0; x < (int)layout.stores.size(); x++) {
		NodeStored s;
		s.node = x;
		s.shards = (int)layout.stores[(size_t)x].size();
		for (int q : layout.stores[(size_t)x])
			s.weights += b.node.at((size_t)layout.stage(q)).stage.held;
		for (int g : tl.tables_held(x))
			s.tables += b.node.at((size_t)g).stage.tables;
		s.logs = most.logs;
		if (s.all() > most.all() || most.node < 0)
			most = s;
	}
	return most;
}

// what the budget takes besides the model's data, the layout and the settings: the network, the device's memory, its
// memory's bandwidth and its sockets' limits, the caches a node keeps
struct World {
	const device::NetworkSpec &net;
	uint64_t memory;
	const device::SocketLimits &sock;
	Speeds speeds;
	Caches caches;
};

// the budget of the layout and set on data c, as they are set
Budget budget_as_set(const ModelData &c, const Layout &layout, const Settings &set, const World &w, const std::vector<int> *given)
{
	// the division not made yet, of no shape
	const Terms terms = terms_of(set, ModelShape{});
	const Timing times = timing_of(set);
	const int tokens = set.chunk_len, n_ctx = set.n_ctx;
	auto cost = [&](int a, int e) { return stage_cost(c, a, e, w.caches); };
	Budget b;
	b.memory = w.memory;
	b.udp = udp_room(w.net, set, layout.N, w.sock);
	const uint64_t net_bytes = network_bound(b.udp);
	// a token's rows of the tables, the most of a stage's: both tables are read on one stage at most
	const uint64_t rows_most = c.rows_raw_embd + c.rows_raw_ple;
	// What depends on the largest checkpoint (the checkpoints held, what is made for others) is taken from the division
	// before, from one with none, until the division is the same as the one before (twice, as a rule); the values as
	// on a stage that reads the tables, the most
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
	uint64_t most = 0;
	for (int round = 0; round < 8; round++) {
		// what a node holds of the protocol's at most (Node::held_most), by the largest checkpoint and the shape as known
		// so far
		const Terms shaped = round > 0 ? terms_of(set, shape_of(b.first)) : terms;
		const Node::HeldMost h = Node::held_most(any, shaped, times, tokens, value_bytes(c, rows_most, rows_most), most);
		const RequestValues &v = h.values;
		MemoryOverhead bs;
		bs.per_layer = v.kept_layer + v.flight_layer;
		bs.ple = v.kept_ple + v.flight_ple;
		bs.running = v.kept + v.flight + v.run + net_bytes + h.checkpoints + h.serving + h.tables + h.pulled + fixed_running;
		bs.loading = net_bytes + h.tables + h.pulled + fixed_loading;
		const std::vector<int> first = given ? *given : divide_layers(c, layout.G, bs, w.speeds, w.caches, w.memory);
		uint64_t m = 0;
		for (size_t gi = 0; gi + 1 < first.size(); gi++)
			m = std::max(m, checkpoint_of(cost(first[gi], first[gi + 1]), n_ctx));
		const bool same = round > 0 && first == b.first && m == most;
		b.first = first;
		if (same)
			break;
		most = m;
	}
	const int G = (int)b.first.size() - 1;
	for (int gi = 0; gi < G; gi++)	// the items count the division's own
		b.checkpoint_most = std::max(b.checkpoint_most, checkpoint_of(cost(b.first[gi], b.first[gi + 1]), n_ctx));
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
		const Node::HeldMost h = Node::held_most(tl, shaped, times, tokens, value_bytes(c, rows_read(c, tl, n), rows_most), b.checkpoint_most);
		const RequestValues &sv = h.values;
		n.values_kept = (uint64_t)n.stage.layers * sv.kept_layer + (n.stage.ple ? sv.kept_ple : 0) + sv.kept + sv.run;
		n.values_in_flight = (uint64_t)n.stage.layers * sv.flight_layer + (n.stage.ple ? sv.flight_ple : 0) + sv.flight;
		n.graphs = n.stage.graphs;
		n.network = net_bytes;
		n.checkpoints = h.checkpoints;
		n.serving = h.serving;
		n.tables = h.tables;
		n.pulled = h.pulled;
		b.node.push_back(n);
	}
	return b;
}

} // namespace

Budget layout_budget(const ModelData &c, const Layout &layout, const device::NetworkSpec &net, const Settings &set, uint64_t graph_cap,
		     const device::DeviceSpec &dev, const std::vector<int> *given)
{
	if (c.P != layout.P || c.S != layout.S || c.n_ctx != set.n_ctx || c.tokens != std::max(set.chunk_len, 1))
		throw std::invalid_argument(std::format("the model's data is of {} nodes a stage, {} shards, n_ctx {} and steps of {} tokens: the layout "
							"and the settings say {}, {}, {} and {}", c.P, c.S, c.n_ctx, c.tokens, layout.P, layout.S,
							set.n_ctx, std::max(set.chunk_len, 1)));
	if (given && ((int)given->size() != layout.G + 1 || given->front() != 0 || given->back() != c.n_layer()))
		throw std::invalid_argument(std::format("a division of {} layers in {} stages: {} first layers and the number of layers", c.n_layer(),
							layout.G, layout.G));
	const World w{ net, dev.memory, dev.sock, Speeds{ net, dev.gbs }, Caches{ std::max(set.requests_at_once, 1), graph_cap } };
	Budget b = budget_as_set(c, layout, set, w, given);
	b.graph_cap = graph_cap;
	b.chosen = Chosen{ set.failure_timeout_ms / 1e3, set.poll_ms / 1e3, set.checkpoint_every };
	b.numbers = numbers(conditions(demands_of(c, layout, b.first, set.n_ctx, dev.gbs), layout, net, set, dev), b.chosen);
	b.storage = dev.storage.bytes();
	b.stored = stored_most(c, layout, set, b);
	return b;
}

int copies_a_giver(const Layout &layout)
{
	int most = 0;
	const int role = layout.N > 0 ? layout.home(at_order(0, layout.N)) : -1;
	for (int q = 0; q < layout.S; q++) {
		const int homes = layout.N / layout.S + (q < layout.N % layout.S ? 1 : 0), on = homes - (q == role ? 1 : 0);
		const int copies = (int)layout.storers[(size_t)q].size() - on;
		if (on > 0 && copies > 0)
			most = std::max(most, (copies + on - 1) / on);
	}
	return most;
}

Demands demands_of(const ModelData &m, const Layout &layout, const std::vector<int> &first, int n_ctx, double gbs)
{
	const Speeds v{ {}, gbs };
	Demands d;
	d.shape = ModelShape(layout.G);
	d.head_s = read_ms(v, m.head_rows.read) / 1e3;
	for (int g = 0; g < layout.G; g++) {
		const int a = first[(size_t)g], e = first[(size_t)g + 1];
		const StageCost s = stage_cost(m, a, e);
		ModelShape::Stage &stage = d.shape.stages[(size_t)g];
		for (int il = a; il < e; il++)
			for (const ModelData::Allreduce &r : m.layer[(size_t)il].allreduces)
				stage.allreduces.push_back({ r.own, r.added });
		if (layout.P > 1 && g + 1 < layout.G)
			stage.handoff.added = m.handoff_token;
		stage.handed_bytes = g + 1 < layout.G ? m.hand_token : m.embd_token;
		stage.shard_bytes = s.held;
		stage.tables_bytes = s.tables;
		d.compute_s.push_back(read_ms(v, s.read - m.head_rows.read - (e == m.n_layer() ? m.head_mix.read : 0)) / 1e3);
		d.checkpoint_bytes = std::max(d.checkpoint_bytes, checkpoint_of(s, n_ctx));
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
		const bool slices = set.allreduce_slices && device::allreduce_in_slices(net.up_mbit, net.trip_ms(), P, bytes, own, handoff);
		x.s += device::allreduce_ms(net, P, bytes, slices, own, handoff) / 1e3;
	};
	const ModelShape::Stage &stage = shape.stages[(size_t)g];
	for (const AllreduceBytes &a : stage.allreduces)
		add(a, false);
	if (stage.handoff != AllreduceBytes{})
		add(stage.handoff, true);
	return x;
}

Conditions conditions(const Demands &m, const Layout &layout, const device::NetworkSpec &net, const Settings &set, const device::DeviceSpec &dev)
{
	Conditions c;
	c.N = layout.N;
	c.G = layout.G;
	c.P = layout.P;
	c.copies = copies_a_giver(layout);
	c.trip_s = net.trip_ms() / 1e3;
	c.tick_s = set.tick_ms / 1e3;
	c.up_mbit = net.up_mbit;
	c.loss = set.loss;
	c.poll_s = std::max((double)(header_most + device::ip_udp_header_bytes) * 8 / (net.up_mbit * 1e6),
			    (double)(net.core.message_in() + net.core.out) / 1e9);
	c.storage_mbs = dev.storage.mbs;
	c.checkpoint_bytes = m.checkpoint_bytes;
	for (int g = 0; g < layout.G; g++) {
		const ModelShape::Stage &stage = m.shape.stages[(size_t)g];
		const StageStep x = stage_step(m.shape, g, m.compute_s[(size_t)g], 1, layout.P, net, set);
		c.step_s = std::max(c.step_s, x.s);
		c.token_s += x.s;
		c.step_up_bytes = std::max(c.step_up_bytes, x.up_bytes);
		c.load_s = std::max(c.load_s, (double)dev.storage.ns(1, stage.shard_bytes) / 1e9);
		c.pull_s = std::max(c.pull_s, pull_s((double)stage.shard_bytes, net.up_mbit, 2 * c.trip_s + c.tick_s, set.range_kb));
	}
	c.token_s += m.head_s + c.trip_s + c.tick_s;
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

std::string Budget::refusal() const
{
	if (memory && heaviest().peak() > memory)
		return std::format("the plan's heaviest node takes {:.2f} MiB, more than its memory, {:.2f} MiB", heaviest().peak() / 1048576.0,
			    memory / 1048576.0);
	if (storage && stored.all() > storage)
		return std::format("node {}'s storage holds {:.2f} GB by the layout (the weights of its {} shards {:.2f}, tables {:.2f}, a longest "
				   "request's logs {:.2f}), more than the device's storage, {:.2f} GB",
				   stored.node, stored.all() / 1e9, stored.shards, stored.weights / 1e9, stored.tables / 1e9, stored.logs / 1e9, storage / 1e9);
	if (checkpoint_most > UINT32_MAX)
		return std::format("its largest checkpoint, {} bytes, is larger than a value may be ({})", checkpoint_most, UINT32_MAX);
	if (!numbers.fails.empty())
		return std::format("{}: {}", numbers.fails.front().setting, numbers.fails.front().why);
	return bufs_over(udp);
}

void Budget::print(FILE *f) const
{
	auto mib = [](uint64_t b) { return b / 1048576.0; };
	std::println(f, "# stage layers  weights kv_cache kept flight graphs network checkpoints serving nodes pulled scratch fixed pages  running  "
		   "loading(+buffers +fixed)  peak  (MiB); read a token (MiB); tables stored (GiB)");
	for (const NodeBudget &n : node)
		std::println(f, "stage {} {}-{}  {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f}  {:.2f}  {:.2f} ({:.2f} {:.2f})  "
			   "{:.2f}  read {:.2f}  tables {:.2f}",
			n.g, n.first, n.last, mib(n.stage.held), mib(n.stage.kv_caches), mib(n.values_kept), mib(n.values_in_flight),
			mib(n.graphs), mib(n.network), mib(n.checkpoints), mib(n.serving), mib(n.tables), mib(n.pulled), mib(n.stage.scratch), mib(fixed_running),
			mib(n.pages()), mib(n.running()), mib(n.loading()), mib(n.stage.load_bytes()), mib(fixed_loading), mib(n.peak()),
			mib(n.stage.read), n.stage.tables / 1073741824.0);
	const NodeBudget &h = heaviest();
	// the graphs: what one KV cache's need (graphs_kept), at most the cap
	std::println(f, "graphs: what they need, at most the cap ({}): the heaviest stage's {:.2f} MiB",
		graph_cap == UINT64_MAX ? "none" : std::format("{:.2f} MiB", mib(graph_cap)), mib(h.stage.graphs_need));
	// the sockets: what one asks at most (half the kernel's count), against the device's limits
	const std::string over = bufs_over(udp);
	const std::string verdict = !udp.max.said() ? "the plan says no limits (socket_max)"
				    : over.empty()  ? std::format("the device's net.core.rmem_max {}, wmem_max {}: fit",
							   udp.max.rmem, udp.max.wmem)
						    : "DOES NOT FIT: " + over;
	std::println(f, "sockets: a UDP socket asks at most {} bytes to receive, {} to send; {}",
		udp.in / 2, udp.out / 2, verdict);
	if (memory) {
		const bool in = h.peak() <= memory;
		std::println(f, "heaviest stage {}: {:.2f} MiB of {:.2f}: {} by {:.2f} MiB", h.g, mib(h.peak()), mib(memory),
			in ? "fits" : "DOES NOT FIT", in ? mib(memory - h.peak()) : mib(h.peak() - memory));
	} else
		std::println(f, "heaviest stage {}: {:.2f} MiB", h.g, mib(h.peak()));
	// the fullest storage, against the device's
	const NodeStored &s = stored;
	const bool in = s.all() <= storage;
	std::println(f, "storage: node {} holds the most, {:.2f} GB: the weights of its {} shards {:.2f}, tables {:.2f}, a longest request's logs {:.2f}{}",
		     s.node, s.all() / 1e9, s.shards, s.weights / 1e9, s.tables / 1e9, s.logs / 1e9,
		     !storage ? std::string()
			      : std::format("; of the device's {:.2f} GB: {} by {:.2f} GB", storage / 1e9, in ? "fits" : "DOES NOT FIT",
					    (in ? storage - s.all() : s.all() - storage) / 1e9));
	numbers.print(f, chosen);
}

}	// namespace planning
