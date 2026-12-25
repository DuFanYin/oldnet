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

// set with n steps in flight
Settings with_in_flight(const Settings &set, int n)
{
	Settings s = set;
	s.steps_in_flight = n;
	return s;
}

// ... and n steps kept
Settings with_kept(const Settings &set, int n)
{
	Settings s = set;
	s.retention_steps = n;
	return s;
}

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
	// a step of one token's values, as a step keeps them: one step kept, none in flight
	Terms one = terms_of(set, ModelShape{});
	one.request.retention_steps = 1;
	one.request.steps_in_flight = 0;
	NodeStored most;
	for (const NodeBudget &n : b.node) {
		const RequestValues v = request_values_most(tl, one, 1, value_bytes(c, rows_read(c, tl, n), c.rows_raw_embd + c.rows_raw_ple));
		const uint64_t step = (uint64_t)n.stage.layers * v.kept_layer + (n.stage.ple ? v.kept_ple : 0) + v.kept;
		most.logs = std::max(most.logs, (uint64_t)set.n_ctx * step);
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
	// the division not made yet, of no shape: the memory's bounds read nothing of it but the bits by which what a node
	// pulls is marked written, a few KiB at most
	const Terms terms = terms_of(set, ModelShape{});
	const Timing times = timing_of(set);
	const int tokens = set.chunk_len, n_ctx = set.n_ctx;
	auto cost = [&](int a, int e) { return stage_cost(c, a, e, w.caches); };
	Budget b;
	b.memory = w.memory;
	b.steps_in_flight = set.steps_in_flight;
	b.retention_steps = set.retention_steps;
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
	uint64_t most = 0;
	for (int round = 0; round < 8; round++) {
		// what a node holds of the protocol's at most (Node::held_most), by the largest checkpoint as known so far
		const Node::HeldMost h = Node::held_most(any, terms, times, tokens, value_bytes(c, rows_most, rows_most), most);
		const RequestValues &v = h.values;
		MemoryOverhead bs;
		bs.per_layer = v.kept_layer + v.flight_layer;
		bs.ple = v.kept_ple + v.flight_ple;
		bs.running = v.kept + v.flight + net_bytes + h.checkpoints + h.serving + h.tables + h.pulled + fixed_running;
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
	// the division's shape, as a node is told it (each stage's weights and tables in its storage): what a node pulls
	// marks its ranges written by it
	ModelShape shape(G);
	for (int gi = 0; gi < G; gi++) {
		const StageCost s = cost(b.first[gi], b.first[gi + 1]);
		shape.stages[(size_t)gi].shard_bytes = s.held;
		shape.stages[(size_t)gi].tables_bytes = s.tables;
	}
	const Terms shaped = terms_of(set, shape);
	for (int gi = 0; gi < layout.G; gi++) {
		NodeBudget n;
		n.g = gi;
		n.first = b.first[gi];
		n.last = b.first[gi + 1] - 1;
		n.stage = cost(n.first, n.last + 1);
		const Node::HeldMost h = Node::held_most(tl, shaped, times, tokens, value_bytes(c, rows_read(c, tl, n), rows_most), b.checkpoint_most);
		const RequestValues &sv = h.values;
		n.values_kept = (uint64_t)n.stage.layers * sv.kept_layer + (n.stage.ple ? sv.kept_ple : 0) + sv.kept;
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
	const int wanted = std::max(set.steps_in_flight, 1);
	// A prompt's speed first: the layers are divided and the steps in flight chosen with one step kept, the least.
	// The values in flight are what fits: the most steps in flight, up to the settings', with which the heaviest node
	// fits the memory. The sockets' buffers are the same with any count (udp_room): a plan whose sockets ask more than
	// the device's limits does not fit with any (refusal says which)
	const Settings one = with_kept(set, 1);
	Budget b = budget_as_set(c, layout, with_in_flight(one, wanted), w, given);
	for (int n = wanted - 1; w.memory && n >= 1 && b.heaviest().peak() > w.memory; n--)
		b = budget_as_set(c, layout, with_in_flight(one, n), w, given);
	// Then the steps kept: the most up to the settings' with which the heaviest node of that division still fits, those
	// in flight as chosen (a plan that does not fit with one keeps one, and is refused)
	const std::vector<int> division = b.first;
	const Settings flight = with_in_flight(set, b.steps_in_flight);
	for (int k = std::max(set.retention_steps, 1); k > 1; k--) {
		const Budget t = budget_as_set(c, layout, with_kept(flight, k), w, &division);
		if (!w.memory || t.heaviest().peak() <= w.memory) {
			b = t;
			break;
		}
	}
	b.graph_cap = graph_cap;
	b.steps_wanted = set.steps_in_flight;
	b.kept_wanted = set.retention_steps;
	b.chosen = Chosen{ set.failure_timeout_ms / 1e3, set.poll_ms / 1e3, set.checkpoint_every, b.steps_in_flight, b.retention_steps };
	b.numbers = numbers(conditions(c, layout, net, set, dev, b.first), b.chosen);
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

Conditions conditions(const ModelData &m, const Layout &layout, const device::NetworkSpec &net, const Settings &set, const device::DeviceSpec &dev,
		      const std::vector<int> &first)
{
	const Speeds v{ net, dev.gbs };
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
	const double ask = c.trip_s + c.tick_s;
	// an all-reduce of a token: its time, and what it puts on a node's link up
	auto wait = [&](uint64_t own, uint64_t added, bool handoff) { return allreduce_ms(v, layout.P, own, added, 1, handoff) / 1e3; };
	auto up = [&](uint64_t own, uint64_t added, bool handoff) {
		const size_t bytes = (size_t)(own + added);
		return device::allreduce_load(layout.P, bytes, device::allreduce_in_slices(net.up_mbit, net.trip_ms(), layout.P, bytes, (size_t)own, handoff),
					      (size_t)own, handoff).up;
	};
	for (int g = 0; g < layout.G; g++) {
		const int a = first[(size_t)g], e = first[(size_t)g + 1];
		const StageCost s = stage_cost(m, a, e);
		const bool hands = layout.P > 1 && g + 1 < layout.G;
		double step = read_ms(v, s.read - m.head_rows.read - (e == m.n_layer() ? m.head_mix.read : 0)) / 1e3 + ask, bytes = 0;
		for (int il = a; il < e; il++)
			for (const ModelData::Allreduce &r : m.layer[(size_t)il].allreduces) {
				step += wait(r.own, r.added, false);
				bytes += up(r.own, r.added, false);
			}
		if (hands) {
			step += wait(0, m.handoff_token, true);
			bytes += up(0, m.handoff_token, true);
		} else
			bytes += device::wire_bytes((size_t)m.hand_token);
		c.step_s = std::max(c.step_s, step);
		c.token_s += step;
		c.step_up_bytes = std::max(c.step_up_bytes, bytes);
		c.load_s = std::max(c.load_s, (double)dev.storage.ns(1, s.held) / 1e9);
		c.pull_s = std::max(c.pull_s, device::wire_bytes((size_t)s.held) * 8 / (net.up_mbit * 1e6));
		c.checkpoint_bytes = std::max(c.checkpoint_bytes, checkpoint_of(s, set.n_ctx));
	}
	c.token_s += read_ms(v, m.head_rows.read) / 1e3 + ask;
	return c;
}

Settings Budget::settings(Settings set) const
{
	return with_kept(with_in_flight(set, steps_in_flight), retention_steps);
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
	if (steps_in_flight != steps_wanted)
		std::println(f, "in flight: steps_in_flight {}: what fits (the settings' {})", steps_in_flight, steps_wanted);
	else
		std::println(f, "in flight: steps_in_flight {} (the settings')", steps_in_flight);
	// the steps kept
	if (retention_steps != kept_wanted)
		std::println(f, "kept: retention_steps {}: what fits (the settings' {})", retention_steps, kept_wanted);
	else
		std::println(f, "kept: retention_steps {} (the settings')", retention_steps);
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
