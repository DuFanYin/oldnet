#include "runtime/node/budget.h"

#include <algorithm>
#include <format>
#include <print>
#include <stdexcept>

#include "model/run/runner.h"
#include "protocol/pieces.h"
#include "protocol/wire.h"
#include "runtime/endpoint.h"
#include "runtime/net.h"
#include "runtime/node/fetch.h"
#include "runtime/node/rows.h"

using namespace model;
using namespace protocol;

namespace runtime {

namespace {

// what a value coming in pieces holds besides its bytes, a piece: the piece's vector in IncomingValue::got and malloc's
// header of its bytes (protocol/pieces.h)
constexpr uint64_t piece_held = sizeof(std::vector<char>) + 16;

// the values of one request on a node of a stage of P shards: per layer of the stage, of the PLE layer's own
// all-reduce on its stage, and besides
struct RequestValuesBudget {
	uint64_t kept_layer = 0, kept_ple = 0, kept = 0, flight_layer = 0, flight_ple = 0, flight = 0;
};

RequestValuesBudget values_of(const Layout &layout, const Link &link, const Settings &s, const ModelCosts &c)
{
	const uint64_t C = (uint64_t)std::max(s.chunk_len, 1), D = (uint64_t)std::max(link.datagram_max, 1);
	// a layer's all-reduces' sums, the PLE layer's own; the largest partial sum (model/costs/layer_costs.h: ModelCosts, by a
	// stage's plan)
	const uint64_t sums = layout.P > 1 ? c.sums_token : 0, ple = layout.P > 1 ? c.ple_sum_token : 0,
		       partial = layout.P > 1 ? c.partial_most_token : 0, hand = c.hand_token,
		       handoff = layout.P > 1 && layout.G > 1 ? c.handoff_token : 0;
	auto in_pieces = [D](uint64_t bytes) { return bytes ? bytes + pieces_in(bytes, D) * piece_held : 0; };
	// tokens of the steps kept and in flight: chunks of C tokens, generated steps of one
	const uint64_t kept = (uint64_t)s.retention_chunks * C + (uint64_t)s.retention_steps,
		       flight = std::max((uint64_t)s.chunks_in_flight * C, (uint64_t)s.steps_in_flight);
	RequestValuesBudget v;
	v.kept_layer = kept * sums;
	v.kept_ple = kept * ple;
	// what it hands on, and the handoff: on a stage between two others its own partial sum of it (kept, as it never
	// holds its sum) and the stage before's sum, for its last layer's experts' sum it no longer makes (each layer's
	// sums are counted)
	v.kept = kept * (hand + handoff);
	v.flight_layer = flight * sums;
	v.flight_ple = flight * ple;
	// what it made, and its input from the stage before as it comes in pieces; the other P - 1 shards' partial
	// sums of the all-reduce under way (or the stage before's P of its handoff) and those kept ahead of theirs
	// (early_partials_kb), in pieces; its own partial sum, kept with the sum until the next all-reduce's; and a value put
	// together from its pieces, whole beside them (IncomingValue::whole: at most a chunk's input)
	v.flight = flight * hand + in_pieces(flight * hand);
	if (layout.P > 1)
		v.flight += (uint64_t)(handoff ? layout.P : layout.P - 1) * in_pieces(C * partial) + in_pieces((uint64_t)s.early_partials_kb * 1024) +
			    C * partial;
	v.flight += C * hand;
	return v;
}

// set with n chunks in flight, and decode steps in flight no more than those chunks' tokens
Settings with_in_flight(const Settings &set, int n)
{
	Settings s = set;
	s.chunks_in_flight = n;
	s.steps_in_flight = std::min(set.steps_in_flight, n * std::max(set.chunk_len, 1));
	return s;
}

// a checkpoint's bytes of a node of stage cost s: KvCache::save's (its head, the tokens, the KV cache)
uint64_t checkpoint_of(const StageCost &s, int n_ctx)
{
	return s.kv_cache + 8 * sizeof(int32_t) + (uint64_t)n_ctx * sizeof(int32_t);
}

} // namespace

uint64_t network_bound(uint64_t msg_most, const UdpBuffers &udp, int fetch)
{
	const uint64_t conns = Endpoint::conn_max;
	const uint64_t msg = msg_most + sizeof(MsgHeader);
	uint64_t b = 0;
	b += 2 * conns * 2 * (uint64_t)tcp_buf;		// in and out: a connection carries messages one way
	b += (uint64_t)(udp.in + udp.out);	// the UDP socket's, as the kernel counts them
	b += std::max<uint64_t>(Endpoint::out_budget, msg) + conns * Endpoint::out_small;	// waiting to be written
	b += std::max<uint64_t>(Endpoint::in_budget, msg) + conns * Endpoint::staging_bytes;		// being read
	b += (uint64_t)serve_max * (2 * 2 * (uint64_t)fetch + fetch_chunk);		// shards served
	b += 2 * 2 * (uint64_t)fetch + fetch_chunk;					// a shard fetched
	return b;
}

std::string bufs_over(const UdpBuffers &b, int fetch)
{
	const device::SocketLimits &m = b.max;
	for (const std::string &why : { buf_over("a UDP socket's receive buffer", b.in / 2, m.rmem, "rmem_max"),
					 buf_over("a UDP socket's send buffer", b.out / 2, m.wmem, "wmem_max"),
					 buf_over("a TCP connection's receive buffer", tcp_buf, m.rmem, "rmem_max"),
					 buf_over("a TCP connection's send buffer", tcp_buf, m.wmem, "wmem_max"),
					 buf_over("a fetch's receive buffer", fetch, m.rmem, "rmem_max"),
					 buf_over("a fetch's send buffer", fetch, m.wmem, "wmem_max"),
					 buf_over("a connection's receive buffer for the tables' rows", rows_buf, m.rmem, "rmem_max"),
					 buf_over("a connection's send buffer for the tables' rows", rows_buf, m.wmem, "wmem_max") })
		if (!why.empty())
			return why;
	return "";
}

uint64_t rows_bound(const Layout &layout, int g)
{
	const uint64_t conn = 2 * 2 * (uint64_t)rows_buf;
	uint64_t b = layout.reads_tables(g) ? conn : 0;	// asking
	bool holds = false;
	for (int n = 0; n < layout.N && !holds; n++)
		holds = layout.stage(layout.home(n)) == g && layout.holds_tables(n);
	if (holds)
		b += rows_served * conn + RowServer::buffer_most();	// giving
	return b;
}

// The checkpoints item of a node (budget.h), most the largest checkpoint: what waits to be written and the copies
// coming to it, within the storage's cap (protocol/io.h); one being written and one KV cache made or taken whole; and, a
// node with storage locations off its shard (a shard two nodes' storage holds: one may be off it, a home node that
// moved), the bytes of the checkpoints it gives (checkpoints_given_most): every node of a shard gives its share of them
// (CheckpointCopiesParts::share)
static uint64_t checkpoints_bound(const Layout &layout, uint64_t most)
{
	std::vector<int> storage_locations(layout.S, 0);
	bool off = false;
	for (const std::set<int> &s : layout.stores)
		for (int q : s)
			off = off || ++storage_locations[q] > 1;
	const uint64_t given = off ? checkpoints_given_most : 0;
	return checkpoints_unwritten_max(layout.store, most) + (2 + given) * most;
}

// the budget of lay, link and set on costs c, as they are set
static Budget budget_as_set(const ModelCosts &c, const Layout &layout, const Link &link, const Settings &set, int n_ctx,
			    uint64_t memory, const device::SocketLimits &sock, const Stages *given)
{
	const RequestValuesBudget v = values_of(layout, link, set, c);
	// what goes whole by TCP, at most: a checkpoint, or a chunk's input passed on through others
	const uint64_t hand = (uint64_t)std::max(set.chunk_len, 1) * c.hand_token;
	Budget b;
	b.memory = memory;
	b.chunks_in_flight = set.chunks_in_flight;
	b.steps_in_flight = set.steps_in_flight;
	b.retention_chunks = set.retention_chunks;
	b.udp = udp_bufs(layout, link, set, c.partial_most_token, c.hand_token, c.embd_token);
	b.udp.max = sock;
	b.fetch = fetch_buf(link, set);
	// What depends on the largest checkpoint (the storage's cap, the largest message) is taken from the division
	// before, from one with none, until the division is the same as the one before (twice, as a rule). The rows'
	// buffers, before a division says which stages read tables, as the most of a stage that might
	uint64_t most = 0, rows = 0;
	Layout any = layout;
	any.table_stages.clear();
	for (int gi = 0; gi < layout.G; gi++)
		any.table_stages.push_back(gi);
	for (int gi = 0; gi < layout.G; gi++)
		rows = std::max(rows, rows_bound(any, gi));
	for (int round = 0; round < 8; round++) {
		const uint64_t net = network_bound(std::max(most, hand), b.udp, b.fetch) + rows;
		const uint64_t ckpt = checkpoints_bound(layout, most);
		MemoryOverhead bs;
		bs.per_layer = v.kept_layer + v.flight_layer;
		bs.ple = v.kept_ple + v.flight_ple;
		bs.running = v.kept + v.flight + net + ckpt + fixed_running;
		bs.loading = net + fixed_loading;
		Stages st = given ? *given : divide_layers(c, layout.G, bs, memory);
		st.splits = c.splits;	// a division given says the layers alone
		uint64_t m = 0;
		for (int gi = 0; gi < st.G(); gi++)
			m = std::max(m, checkpoint_of(stage_cost(c, st.begin(gi), st.end(gi)), n_ctx));
		const bool same = round > 0 && st.first == b.stages.first && m == most;
		b.stages = st;
		if (same)
			break;
		most = m;
	}
	for (int gi = 0; gi < b.stages.G(); gi++)	// the items count the division's own
		b.checkpoint_most = std::max(b.checkpoint_most, checkpoint_of(stage_cost(c, b.stages.begin(gi), b.stages.end(gi)), n_ctx));
	Layout tl = layout;	// the division's stages that read tables, and so ask for their rows or give them
	for (int gi = 0; gi < b.stages.G(); gi++)
		if (stage_cost(c, b.stages.begin(gi), b.stages.end(gi)).tables > 0)
			b.table_stages.push_back(gi);
	tl.table_stages = b.table_stages;
	for (int gi = 0; gi < layout.G; gi++) {
		NodeBudget n;
		n.g = gi;
		n.first = b.stages.begin(gi);
		n.last = b.stages.end(gi) - 1;
		n.stage = stage_cost(c, n.first, n.last + 1);
		n.values_kept = (uint64_t)n.stage.layers * v.kept_layer + (n.stage.ple ? v.kept_ple : 0) + v.kept;
		n.values_in_flight = (uint64_t)n.stage.layers * v.flight_layer + (n.stage.ple ? v.flight_ple : 0) + v.flight;
		n.graphs = n.stage.graphs;
		n.network = network_bound(std::max(b.checkpoint_most, hand), b.udp, b.fetch) + rows_bound(tl, gi);
		n.checkpoints = checkpoints_bound(layout, b.checkpoint_most);
		b.node.push_back(n);
	}
	return b;
}

Budget layout_budget(const GgufModel &g, const Layout &layout, const Link &link, const Settings &asked, int64_t graph_cap,
		     const device::DeviceSpec &dev, const Stages *given)
{
	const uint64_t memory = dev.memory;
	const device::SocketLimits &sock = dev.sock;
	// the settings, with this layout's chunks in flight (0: one a stage)
	Settings set = asked;
	set.chunks_in_flight = asked.chunks_in_flight_for(layout.G);
	const int n_ctx = set.n_ctx > 0 ? set.n_ctx : 2048;
	ModelCosts c = model_costs(g, layout.P, layout.S, n_ctx, set.chunk_len, Speeds{ link, set.delivery(), dev.gbs });
	c.graph_cap = graph_cap < 0 ? default_graph_cap : graph_cap == INT64_MAX ? UINT64_MAX : (uint64_t)graph_cap;
	const int wanted = std::max(set.chunks_in_flight, 1);
	// A prompt's speed first: the layers are divided and the chunks in flight chosen with one chunk kept, the least.
	// The values in flight are what fits: the most chunks in flight, up to the settings', with which the heaviest
	// node fits the memory and the sockets the device's limits. A socket's buffers hold a chunk's datagrams, whatever
	// is in flight (net.cpp, udp_bufs): they fit the limits with every count or with none, so only the memory lowers
	// the count, and a plan whose sockets ask more than the limits does not fit with any (refusal says which)
	Settings one = set;
	one.retention_chunks = 1;
	Budget b = budget_as_set(c, layout, link, one, n_ctx, memory, sock, given);
	for (int n = wanted - 1; memory && n >= 1 && b.heaviest().peak() > memory; n--)
		b = budget_as_set(c, layout, link, with_in_flight(one, n), n_ctx, memory, sock, given);
	// Then the chunks kept, which are also the chunks between a prompt's checkpoints: the most up to the settings'
	// with which the heaviest node of that division still fits, those in flight as chosen (a plan that does not fit
	// with one keeps one, and is refused)
	const Stages division = b.stages;
	Settings kept = set;
	kept.chunks_in_flight = b.chunks_in_flight;
	kept.steps_in_flight = b.steps_in_flight;
	for (int k = std::max(set.retention_chunks, 1); k > 1; k--) {
		kept.retention_chunks = k;
		const Budget t = budget_as_set(c, layout, link, kept, n_ctx, memory, sock, &division);
		if (!memory || t.heaviest().peak() <= memory) {
			b = t;
			break;
		}
	}
	b.graph_cap = c.graph_cap;
	b.chunks_wanted = set.chunks_in_flight;
	b.steps_wanted = set.steps_in_flight;
	b.kept_wanted = set.retention_chunks;
	return b;
}

Budget plan_budget(const GgufModel &g, const RunPlan &p)
{
	if (p.division.empty())
		return layout_budget(g, p.layout, p.link, p.set, p.graph_cap, p.dev);
	Hparams hp;
	hp.load(g);
	Stages given;
	given.first.push_back(0);
	given.first.insert(given.first.end(), p.division.begin(), p.division.end());
	given.first.push_back(hp.n_layer);
	if (given.first[given.first.size() - 2] >= hp.n_layer)
		throw std::runtime_error(std::format("plan: a division of {} layers: first layers below {}", hp.n_layer, hp.n_layer));
	return layout_budget(g, p.layout, p.link, p.set, p.graph_cap, p.dev, &given);
}

Budget plan_budget(const RunPlan &p)
{
	GgufModel g;
	g.open(p.model);
	return plan_budget(g, p);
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
	return bufs_over(udp, fetch);
}

void Budget::print(FILE *f) const
{
	auto mib = [](uint64_t b) { return b / 1048576.0; };
	std::println(f, "# stage layers  weights kv_cache kept flight graphs network checkpoints scratch fixed pages  running  "
		   "loading(+buffers +fixed)  peak  (MiB); read a token (MiB); tables stored (GiB)");
	for (const NodeBudget &n : node)
		std::println(f, "stage {} {}-{}  {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f}  {:.2f}  {:.2f} ({:.2f} {:.2f})  {:.2f}  read {:.2f}  "
			   "tables {:.2f}",
			n.g, n.first, n.last, mib(n.stage.held), mib(n.stage.kv_cache), mib(n.values_kept), mib(n.values_in_flight),
			mib(n.graphs), mib(n.network), mib(n.checkpoints), mib(n.stage.scratch), mib(fixed_running), mib(n.pages()),
			mib(n.running()), mib(n.loading()), mib(n.stage.load.bytes()), mib(fixed_loading), mib(n.peak()),
			mib(n.stage.read), n.stage.tables / 1073741824.0);
	// what of a layer is split over a stage's shards (model/costs/splits.h), as model-check --splits takes it
	std::println(f, "splits: {}", stages.splits.mixes ? (stages.splits.ple ? "mixes,ple" : "mixes") : (stages.splits.ple ? "ple" : "none"));
	if (chunks_in_flight != chunks_wanted || steps_in_flight != steps_wanted)
		std::println(f, "in flight: chunks_in_flight {}, steps_in_flight {}: what fits (the settings' {}, {})",
			chunks_in_flight, steps_in_flight, chunks_wanted, steps_wanted);
	else
		std::println(f, "in flight: chunks_in_flight {}, steps_in_flight {} (the settings')", chunks_in_flight,
			steps_in_flight);
	// the prompt's chunks kept, and between its checkpoints
	if (retention_chunks != kept_wanted)
		std::println(f, "kept: retention_chunks {}: what fits (the settings' {})", retention_chunks, kept_wanted);
	else
		std::println(f, "kept: retention_chunks {} (the settings')", retention_chunks);
	const NodeBudget &h = heaviest();
	// the graphs: what one KV cache's need (model/costs/layer_costs.h, graphs_kept), at most the cap
	std::println(f, "graphs: what they need, at most the cap ({}): the heaviest stage's {:.2f} MiB",
		graph_cap == UINT64_MAX ? "none" : std::format("{:.2f} MiB", mib(graph_cap)), mib(h.stage.graphs_need));
	// the sockets: what one asks at most (half the kernel's count), against the device's limits
	const std::string over = bufs_over(udp, fetch);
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
}

}	// namespace runtime
