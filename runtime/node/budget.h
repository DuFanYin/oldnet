// A compute node's memory from the plan, item by item: the most it holds of each, a bound held while it runs. A plan
// whose heaviest node does not fit its memory is refused before anything starts (model-info --budget, experiments/run).
// The items, for one request at a time: its weights, the KV cache of n_ctx positions, the values kept and in flight,
// the graphs kept, the network's buffers and messages, the checkpoints waiting and coming, its tables that grow with the
// nodes, a step's scratch, the rest of the process, and their page tables. Loading, it holds its weights, the loader's
// buffers, its network, its tables and a loading process's rest instead; holding a request's coordinator, off its shard,
// what it keeps of the shard's (its weights, values and checkpoints: its KV cache goes), its network, its tables and the
// coordinator. Its budget is the largest of the three.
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
	// its tables that grow with the nodes (protocol::node_tables_most); a request's coordinator, held when it takes the
	// role (protocol::coordinator_most)
	uint64_t tables = 0, coordinator = 0;
	uint64_t mapped() const	// running, but the page tables
	{
		return stage.held + stage.kv_cache + values_kept + values_in_flight + graphs + network + checkpoints + tables +
		       stage.scratch + fixed_running;
	}
	uint64_t pages() const { return model::page_tables(mapped()); }
	uint64_t running() const { return mapped() + pages(); }
	uint64_t loading() const
	{
		const uint64_t m = stage.held + stage.load.bytes() + network + tables + fixed_loading;
		return m + model::page_tables(m);
	}
	// holding a coordinator: off its shard, its KV cache gone, no step's graphs nor scratch; its weights, values and
	// checkpoints kept, and the coordinator besides its own tables
	uint64_t holding() const
	{
		const uint64_t m = stage.held + values_kept + values_in_flight + checkpoints + network + tables + coordinator +
				   fixed_running;
		return m + model::page_tables(m);
	}
	uint64_t peak() const { return std::max({ running(), loading(), holding() }); }
};

struct Budget {
	model::Stages stages;
	// the chunks and decode steps in flight the items are for: the settings', or with a memory, the most chunks
	// up to the settings' with which the heaviest node fits it, and decode steps no more than those chunks' tokens. A node
	// takes these (runtime/node/node.cpp), so a plan it fits is held by construction
	int chunks_in_flight = 0, steps_in_flight = 0, chunks_wanted = 0, steps_wanted = 0;
	// the prompt's chunks whose values are kept, also the chunks between its checkpoints: the settings', or with a
	// memory the most up to the settings' with which the heaviest node still fits it. Every node takes the plan's
	int retention_chunks = 0, kept_wanted = 0;
	UdpBuffers udp;			// the UDP sockets' buffers (runtime/net.h, udp_bufs), in the network item
	std::vector<NodeBudget> node;	// by stage: every node of it (the most of its ranks)
	std::vector<int> table_stages;	// the stages whose layers read a table, by the division (Layout::table_stages)
	uint64_t memory = 0;		// a node's, the plan's (0: not said: nothing is refused)
	uint64_t checkpoint_most = 0;	// the largest checkpoint of the layout's shards
	uint64_t checkpoint_pieces = 0;	// ... the pieces it goes in (a value goes in at most 0xffff: protocol/pieces.h)
	uint64_t graph_cap = 0;		// the graph cache's cap (UINT64_MAX: none)
	const NodeBudget &heaviest() const;
	// "" if the heaviest node fits the memory (if said), the sockets' buffers the device's limits (if said: udp.max,
	// bufs_over) and the largest checkpoint the pieces a value may go in, else why not
	std::string refusal() const;
	bool fits() const { return refusal().empty(); }
	// a line a stage, item by item (MiB), and whether the heaviest node fits
	void print(FILE *f) const;
};

// The budget of layout lay (its store), link and settings set (n_ctx among them) on model g, with the graph cache's cap graph_cap
// (bytes; below 0: default_graph_cap; INT64_MAX: none), nodes of device dev (its memory, bytes, 0: not said; its socket
// limits; its memory's bandwidth, which with the link and the settings' delivery reckons the layout's times); the layers
// split (choose_splits) and divided by it (divide_layers) with one chunk kept, or as given. Then the chunks in flight (Budget::chunks_in_flight),
// then the chunks kept (Budget::retention_chunks), each the most up to the settings' that fits. A plan that does not
// fit even with one chunk in flight is refused.
Budget layout_budget(const model::GgufModel &g, const protocol::Layout &layout, const protocol::Link &link, const protocol::Settings &set, int64_t graph_cap,
		     const device::DeviceSpec &dev, const model::Stages *given = nullptr);
Budget plan_budget(const RunPlan &p);		// the plan's (its model opened, metadata only)
// The plan of a node's process as it runs: p with what its budget b decides: the stages whose layers read a table (their
// nodes hold those tables, or ask for their rows: Layout::table_stages), and what fits in flight and kept, which the
// protocol keeps to (Settings: chunks_in_flight, steps_in_flight, retention_chunks; the chunks kept are those between a
// prompt's checkpoints too: every node's budget is the plan's, so every shard takes them at the same steps)
RunPlan node_plan(RunPlan p, const Budget &b);
Budget plan_budget(const model::GgufModel &g, const RunPlan &p);	// ... on its model g: the plan's division, if it says one

// What the network takes at most on a node whose UDP sockets ask udp (net.h): the sockets' buffers as the kernel counts
// them (twice what is asked of it), the datagrams held until the core has sent them, and a shard's ranges (v_shard,
// Link::shard_range_bytes), two at a time (protocol::shard_ranges_in_turn): those it pulls into its storage, of each of
// Link::bulk_holders holders and waiting to be written (ShardPulling), and those it gives (BulkGiving). Each is the same
// at any scale
uint64_t network_bound(const UdpBuffers &udp, const protocol::Link &link);
// Whether the buffers of a node's UDP sockets fit the device's limits (b.max, buf_over). "" if they fit (or the limits
// are not said), else which does not and the limit.
std::string bufs_over(const UdpBuffers &b);
// ... and the tables' rows on a node of stage g, rows_chunk a chunk's of the stage's tables
// (protocol/node/delivery/table_rows.h): on a stage that reads tables (Layout::table_stages), a step's coming and given
// the compute side (a node that does not hold them); on a stage whose nodes hold some, those read for others
// (protocol::rows_reads_most)
uint64_t rows_bound(const protocol::Layout &layout, int g, uint64_t rows_chunk);

}	// namespace runtime
