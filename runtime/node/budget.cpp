#include "runtime/node/budget.h"

#include <algorithm>
#include <format>
#include <print>
#include <stdexcept>

#include "model/run/runner.h"
#include "protocol/memory.h"
#include "runtime/net.h"

using namespace model;
using namespace protocol;

namespace runtime {

namespace {

// set with n steps in flight
Settings with_in_flight(const Settings &set, int n)
{
	Settings s = set;
	s.steps_in_flight = n;
	return s;
}

// ... and n steps kept, the prompt's checkpoints no further apart
Settings with_kept(const Settings &set, int n)
{
	Settings s = set;
	s.retention_steps = n;
	if (s.checkpoint_every > n)
		s.checkpoint_every = n;
	return s;
}

// a checkpoint's bytes of a node of stage cost s: KvCache::save's (its head, the tokens, the KV cache)
uint64_t checkpoint_of(const StageCost &s, int n_ctx)
{
	return s.kv_cache + 8 * sizeof(int32_t) + (uint64_t)n_ctx * sizeof(int32_t);
}

// a token's values of a node of a stage of layers [first, last] that reads the tables of `rows` bytes a token (none:
// it reads none, or holds them)
ValueBytes value_bytes(const ModelCosts &c, uint64_t rows)
{
	return ValueBytes{ c.sums_token, c.allreduces_layer, c.ple_sum_token, c.partial_most_token, c.hand_token, c.handoff_token, rows };
}

} // namespace

uint64_t network_bound(const UdpBuffers &udp, const Settings &set)
{
	uint64_t b = (uint64_t)(udp.in + udp.out);	// the UDP socket's, as the kernel counts them
	b += (uint64_t)udp.out;	// the datagrams held until the core has sent them (Endpoint::out): what goes at once, at most
	b += 4 * (uint64_t)set.range_kb * 1024;	// a shard's ranges pulled: two coming, two waiting to be written
	return b;
}

std::string bufs_over(const UdpBuffers &b)
{
	const device::SocketLimits &m = b.max;
	for (const std::string &why : { buf_over("a UDP socket's receive buffer", b.in / 2, m.rmem, "rmem_max"),
					 buf_over("a UDP socket's send buffer", b.out / 2, m.wmem, "wmem_max") })
		if (!why.empty())
			return why;
	return "";
}

// the budget of lay and set on costs c, as they are set
static Budget budget_as_set(const ModelCosts &c, const Layout &layout, const device::NetworkSpec &net, const Settings &set, int n_ctx,
			    uint64_t memory, const device::SocketLimits &sock, const Stages *given)
{
	Budget b;
	b.memory = memory;
	b.steps_in_flight = set.steps_in_flight;
	b.retention_steps = set.retention_steps;
	b.udp = udp_room(net, set, layout.N, sock);
	const uint64_t net_bytes = network_bound(b.udp, set), tables = node_tables_most(layout, set);
	// a token's rows of the tables, the most of a stage's: both tables are read on one stage at most
	const uint64_t rows_most = c.rows_raw_embd + c.rows_raw_ple;
	// What depends on the largest checkpoint (the checkpoints held, what is made for others) is taken from the division
	// before, from one with none, until the division is the same as the one before (twice, as a rule); the values as
	// on a stage that reads the tables, the most
	Layout any = layout;
	any.table_stages.clear();
	for (int gi = 0; gi < layout.G; gi++)
		any.table_stages.push_back(gi);
	const RequestValues v = request_values_most(any, set, value_bytes(c, rows_most));
	uint64_t most = 0;
	for (int round = 0; round < 8; round++) {
		MemoryOverhead bs;
		bs.per_layer = v.kept_layer + v.flight_layer;
		bs.ple = v.kept_ple + v.flight_ple;
		bs.running = v.kept + v.flight + net_bytes + checkpoints_held_most(layout, set, most) + serving_most(any, set, value_bytes(c, rows_most), most) +
			     tables + fixed_running;
		bs.loading = net_bytes + tables + fixed_loading;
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
		const uint64_t rows = tl.reads_tables(gi) ? (n.first == 0 ? c.rows_raw_embd : 0) + (n.stage.ple ? c.rows_raw_ple : 0) : 0;
		const ValueBytes vb = value_bytes(c, rows);
		const RequestValues sv = request_values_most(tl, set, vb);
		n.values_kept = (uint64_t)n.stage.layers * sv.kept_layer + (n.stage.ple ? sv.kept_ple : 0) + sv.kept;
		n.values_in_flight = (uint64_t)n.stage.layers * sv.flight_layer + (n.stage.ple ? sv.flight_ple : 0) + sv.flight;
		n.graphs = n.stage.graphs;
		n.network = net_bytes;
		n.checkpoints = checkpoints_held_most(layout, set, b.checkpoint_most);
		n.serving = serving_most(tl, set, value_bytes(c, rows_most), b.checkpoint_most);
		n.tables = tables;
		b.node.push_back(n);
	}
	return b;
}

Budget layout_budget(const GgufModel &g, const Layout &layout, const device::NetworkSpec &net, const Settings &set, int64_t graph_cap,
		     const device::DeviceSpec &dev, const Stages *given)
{
	const uint64_t memory = dev.memory;
	const device::SocketLimits &sock = dev.sock;
	const int n_ctx = set.n_ctx;
	ModelCosts c = model_costs(g, layout.P, layout.S, n_ctx, set.chunk_len, Speeds{ net, dev.gbs });
	c.requests = std::max(set.requests_at_once, 1);
	c.graph_cap = graph_cap < 0 ? default_graph_cap : graph_cap == INT64_MAX ? UINT64_MAX : (uint64_t)graph_cap;
	const int wanted = std::max(set.steps_in_flight, 1);
	// A prompt's speed first: the layers are divided and the steps in flight chosen with one step kept, the least.
	// The values in flight are what fits: the most steps in flight, up to the settings', with which the heaviest node
	// fits the memory. The sockets' buffers are the same with any count (udp_room): a plan whose sockets ask more than
	// the device's limits does not fit with any (refusal says which)
	const Settings one = with_kept(set, 1);
	Budget b = budget_as_set(c, layout, net, with_in_flight(one, wanted), n_ctx, memory, sock, given);
	for (int n = wanted - 1; memory && n >= 1 && b.heaviest().peak() > memory; n--)
		b = budget_as_set(c, layout, net, with_in_flight(one, n), n_ctx, memory, sock, given);
	// Then the steps kept, which are also the most steps between a prompt's checkpoints: the most up to the settings'
	// with which the heaviest node of that division still fits, those in flight as chosen (a plan that does not fit
	// with one keeps one, and is refused)
	const Stages division = b.stages;
	const Settings flight = with_in_flight(set, b.steps_in_flight);
	for (int k = std::max(set.retention_steps, 1); k > 1; k--) {
		const Budget t = budget_as_set(c, layout, net, with_kept(flight, k), n_ctx, memory, sock, &division);
		if (!memory || t.heaviest().peak() <= memory) {
			b = t;
			break;
		}
	}
	b.graph_cap = c.graph_cap;
	b.steps_wanted = set.steps_in_flight;
	b.kept_wanted = set.retention_steps;
	return b;
}

Budget plan_budget(const GgufModel &g, const RunPlan &p)
{
	if (p.division.empty())
		return layout_budget(g, p.layout, p.net, p.set, p.graph_cap, p.dev);
	Hparams hp;
	hp.load(g);
	Stages given;
	given.first.push_back(0);
	given.first.insert(given.first.end(), p.division.begin(), p.division.end());
	given.first.push_back(hp.n_layer);
	if (given.first[given.first.size() - 2] >= hp.n_layer)
		throw std::runtime_error(std::format("plan: a division of {} layers: first layers below {}", hp.n_layer, hp.n_layer));
	return layout_budget(g, p.layout, p.net, p.set, p.graph_cap, p.dev, &given);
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
	if (checkpoint_most > UINT32_MAX)
		return std::format("its largest checkpoint, {} bytes, is larger than a value may be ({})", checkpoint_most, UINT32_MAX);
	return bufs_over(udp);
}

void Budget::print(FILE *f) const
{
	auto mib = [](uint64_t b) { return b / 1048576.0; };
	std::println(f, "# stage layers  weights kv_cache kept flight graphs network checkpoints serving nodes scratch fixed pages  running  "
		   "loading(+buffers +fixed)  peak  (MiB); read a token (MiB); tables stored (GiB)");
	for (const NodeBudget &n : node)
		std::println(f, "stage {} {}-{}  {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f}  {:.2f}  {:.2f} ({:.2f} {:.2f})  "
			   "{:.2f}  read {:.2f}  tables {:.2f}",
			n.g, n.first, n.last, mib(n.stage.held), mib(n.stage.kv_caches), mib(n.values_kept), mib(n.values_in_flight),
			mib(n.graphs), mib(n.network), mib(n.checkpoints), mib(n.serving), mib(n.tables), mib(n.stage.scratch), mib(fixed_running),
			mib(n.pages()), mib(n.running()), mib(n.loading()), mib(n.stage.load.bytes()), mib(fixed_loading), mib(n.peak()),
			mib(n.stage.read), n.stage.tables / 1073741824.0);
	// what of a layer is split over a stage's shards (model/costs/splits.h), as model-check --splits takes it
	std::println(f, "splits: {}", stages.splits.mixes ? (stages.splits.ple ? "mixes,ple" : "mixes") : (stages.splits.ple ? "ple" : "none"));
	if (steps_in_flight != steps_wanted)
		std::println(f, "in flight: steps_in_flight {}: what fits (the settings' {})", steps_in_flight, steps_wanted);
	else
		std::println(f, "in flight: steps_in_flight {} (the settings')", steps_in_flight);
	// the steps kept, and between a prompt's checkpoints
	if (retention_steps != kept_wanted)
		std::println(f, "kept: retention_steps {}: what fits (the settings' {})", retention_steps, kept_wanted);
	else
		std::println(f, "kept: retention_steps {} (the settings')", retention_steps);
	const NodeBudget &h = heaviest();
	// the graphs: what one KV cache's need (model/costs/layer_costs.h, graphs_kept), at most the cap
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
}

RunPlan node_plan(RunPlan p, const Budget &b)
{
	p.layout.table_stages = b.table_stages;
	p.set = with_kept(with_in_flight(p.set, b.steps_in_flight), b.retention_steps);
	return p;
}

}	// namespace runtime
