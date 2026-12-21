// A compute node's memory from the plan, item by item: the most it holds of each, a bound held while it runs. A plan
// whose heaviest node does not fit its memory is refused before anything starts (model-info --budget, experiments/run).
// The items: its weights; for each request computed at once (Settings::requests_at_once), a KV cache of n_ctx positions,
// the graphs kept on it and the request's values kept and in flight; the network's buffers, the checkpoints in memory, what it makes for others and what waits for
// its link up, its tables that grow with the nodes, a step's scratch, the rest of the process, and their page tables
// (protocol/memory.h says the protocol's). Loading, it holds its weights, the loader's buffers, its network, its tables
// and a loading process's rest instead. Its budget is the larger of the two. Holding a request's coordinator role, a node
// keeps what it held on its shard until it may leave it, and then less.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "model/costs/layer_costs.h"
#include "protocol/layout.h"
#include "runtime/net.h"
#include "runtime/run_plan.h"

namespace runtime {

// The process besides the items, running and loading (measured: docs/compute.md's Memory), with room.
constexpr uint64_t fixed_running = 2560ull << 10, fixed_loading = 3ull << 20;

struct NodeBudget {
	int g = 0, first = 0, last = 0;	// its stage, the stage's layers
	model::StageCost stage;		// weights, KV cache, scratch, what a token reads, the tables stored, the loader's buffers
	uint64_t values_kept = 0, values_in_flight = 0, graphs = 0, network = 0, checkpoints = 0;
	// what it makes for others and what waits for its link up (protocol::serving_most); its tables that grow with the
	// nodes (protocol::node_tables_most)
	uint64_t serving = 0, tables = 0;
	uint64_t mapped() const	// running, but the page tables
	{
		return stage.held + stage.kv_caches + values_kept + values_in_flight + graphs + network + checkpoints + serving + tables +
		       stage.scratch + fixed_running;
	}
	uint64_t pages() const { return model::page_tables(mapped()); }
	uint64_t running() const { return mapped() + pages(); }
	uint64_t loading() const
	{
		const uint64_t m = stage.held + stage.load.bytes() + network + tables + fixed_loading;
		return m + model::page_tables(m);
	}
	uint64_t peak() const { return std::max(running(), loading()); }
};

struct Budget {
	model::Stages stages;
	// the steps in flight the items are for: the settings', or with a memory, the most up to the settings' with which the
	// heaviest node fits it. A node takes these (runtime/node/node.cpp), so a plan it fits is held by construction
	int steps_in_flight = 0, steps_wanted = 0;
	// the steps whose values are kept, and the steps between a prompt's checkpoints no more: the settings', or with a
	// memory the most up to the settings' with which the heaviest node still fits it. Every node takes the plan's
	int retention_steps = 0, kept_wanted = 0;
	UdpBuffers udp;			// the UDP sockets' buffers (runtime/net.h, udp_room), in the network item
	std::vector<NodeBudget> node;	// by stage: every node of it (the most of its ranks)
	std::vector<int> table_stages;	// the stages whose layers read a table, by the division (Layout::table_stages)
	uint64_t memory = 0;		// a node's, the plan's (0: not said: nothing is refused)
	uint64_t checkpoint_most = 0;	// the largest checkpoint of the layout's shards
	uint64_t graph_cap = 0;		// the graph cache's cap (UINT64_MAX: none)
	const NodeBudget &heaviest() const;
	// "" if the heaviest node fits the memory (if said), the sockets' buffers the device's limits (if said: udp.max,
	// bufs_over) and the largest checkpoint a value's size, else why not
	std::string refusal() const;
	bool fits() const { return refusal().empty(); }
	// a line a stage, item by item (MiB), and whether the heaviest node fits
	void print(FILE *f) const;
};

// The budget of layout lay (its store), network net and settings set (n_ctx among them) on model g, with the graph
// cache's cap graph_cap (bytes; below 0: default_graph_cap; INT64_MAX: none), nodes of device dev (its memory, bytes, 0:
// not said; its socket limits; its memory's bandwidth, which with the network reckons the layout's times); the layers
// split (choose_splits) and divided by it (divide_layers) with one step kept, or as given. Then the steps in flight
// (Budget::steps_in_flight), then the steps kept (Budget::retention_steps), each the most up to the settings' that
// fits. A plan that does not fit even with one step in flight is refused.
Budget layout_budget(const model::GgufModel &g, const protocol::Layout &layout, const device::NetworkSpec &net, const protocol::Settings &set,
		     int64_t graph_cap, const device::DeviceSpec &dev, const model::Stages *given = nullptr);
Budget plan_budget(const RunPlan &p);		// the plan's (its model opened, metadata only)
// The plan of a node's process as it runs: p with what its budget b decides: the stages whose layers read a table (their
// nodes hold those tables, or ask for their rows: Layout::table_stages), and what fits in flight and kept, which the
// protocol keeps to (Settings: steps_in_flight, retention_steps; a prompt's checkpoints no further apart than the steps
// kept, checkpoint_every: every node's budget is the plan's, so every shard takes them at the same steps)
RunPlan node_plan(RunPlan p, const Budget &b);
Budget plan_budget(const model::GgufModel &g, const RunPlan &p);	// ... on its model g: the plan's division, if it says one

// What the network takes at most on a node whose UDP sockets ask udp (net.h): the sockets' buffers as the kernel counts
// them (twice what is asked of it), the datagrams held until the core has sent them, and a shard's weights it pulls into
// its storage, two ranges coming and two waiting to be written (Settings::range_kb). Each is the same at any scale
uint64_t network_bound(const UdpBuffers &udp, const protocol::Settings &set);
// Whether the buffers of a node's UDP sockets fit the device's limits (b.max, buf_over). "" if they fit (or the limits
// are not said), else which does not and the limit.
std::string bufs_over(const UdpBuffers &b);

}	// namespace runtime
