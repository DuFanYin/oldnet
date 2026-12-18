// A compute node's memory from the plan, item by item: the most it holds of each, and the bound is held while it
// runs. A plan whose heaviest node does not fit its memory is refused before anything starts (model-info
// --budget, experiments/run). The items, for one request at a time (one stream):
//   weights      its share of its stage's layers, and its rows of the head on the last stage (layout/layer_costs.h)
//   state        the request's state of the plan's n_ctx positions
//   values kept  what it made of the last chunks_kept chunks and steps_kept steps (protocol/node/node_values.cpp): a step of
//                T tokens makes T (sums x layers + hand-on) bytes: each all-reduce's sum (six a layer when
//                P > 1, the PLE layer's one more: model/step/stage_plan.h) and what the stage hands on (hc x n_embd
//                floats a token). With a memory, chunks_kept is what fits once the layers are divided and the
//                chunks in flight chosen (layout_budget)
//   in flight    what it made of the chunks (steps) in flight, chunks_in_flight (steps_in_flight) of them,
//                their inputs from the stage before, the other P - 1 shards' partial sums of the all-reduce
//                under way and those kept ahead of theirs (early_partials_kb), what comes in pieces held as pieces
//                (protocol/pieces.h); its own partial sum kept with the sum; a value put together whole. With a
//                memory, chunks_in_flight is what fits (layout_budget)
//   graphs       what one state's kept graphs need, of the node's stage, prompt chunks and decode steps at the
//                longest context, at most the graph cache's cap (the plan's graph_cap; layout/layer_costs.h:
//                graphs_kept)
//   network      the sockets' buffers and the messages waiting to be written or being read, as the runtime
//                holds them (runtime/net.h, endpoint.h, fetch.h; network_bound)
//   checkpoints  what waits to be written and the copies coming to it (the storage's cap, which holds both:
//                checkpoints_unwritten_max, protocol/io.h), one in the page cache as it is written, one state's
//                bytes made or taken whole (a snapshot to give, a checkpoint read back), and, a pusher with storers
//                off its shard, the bytes of the checkpoints it gives its copies of (CHECKPOINTS_GIVEN_MOST)
//   scratch      a step's besides the kept graphs: the Runner's scratch, one graph refused beside the cap and the
//                step's table rows (layout/layer_costs.h: scratch_bytes, by the slice's width and a chunk's tokens)
//   fixed        the rest of the process running (measured): a node's own besides its weights once loaded,
//                ggml's work buffer, the kernel's slab
//   page tables  of all of it (layout/layer_costs.h: page_tables)
// Loading, the node holds its weights, the loader's buffers (model/weights.h: load_buffers), its network (its
// sockets stay, and a shard fetched is read as it comes: runtime/node/shard.h), the fixed part of a process loading
// (measured) and their page tables. A node's budget is the larger of running and loading.
#pragma once
#include <cstdint>
#include <cstdio>
#include <vector>

#include "layout/layer_costs.h"
#include "layout/layout.h"
#include "runtime/net.h"
#include "runtime/run_plan.h"

namespace runtime {

// The process besides the items (measured, docs/compute.md's Memory). Running: a node's anonymous memory besides
// its weights once loaded, before a request (1.7 MiB: 2 x 2 emulated), ggml's work buffer (0.28 MiB; 0.5 on a
// stage with layer 0 or the PLE layer: pad-bench) and the kernel's slab and percpu (0.03 MiB), with room; what
// pad-bench holds besides its items came to 0.4-1.5 MiB. Loading: what pad-bench held loading besides its
// weights and the loader's buffers.
constexpr uint64_t FIXED_RUNNING = 2560ull << 10, FIXED_LOADING = 3ull << 20;

struct NodeBudget {
	int g = 0, first = 0, last = 0;	// its stage, the stage's layers
	model::StageCost stage;		// weights, state, scratch, what a token reads, the tables stored, the loader's buffers
	uint64_t values_kept = 0, values_in_flight = 0, graphs = 0, network = 0, checkpoints = 0;
	uint64_t fixed = FIXED_RUNNING, fixed_loading = FIXED_LOADING;
	uint64_t mapped() const	// running, but the page tables
	{
		return stage.held + stage.state + values_kept + values_in_flight + graphs + network + checkpoints +
		       stage.scratch + fixed;
	}
	uint64_t pages() const { return model::page_tables(mapped()); }
	uint64_t running() const { return mapped() + pages(); }
	uint64_t loading() const
	{
		const uint64_t m = stage.held + stage.load.bytes() + network + fixed_loading;
		return m + model::page_tables(m);
	}
	uint64_t peak() const { return running() > loading() ? running() : loading(); }
};

struct Budget {
	model::Stages stages;
	// the chunks and decode steps in flight the items are for: the settings', or with a memory, the most chunks
	// up to the settings' with which the heaviest node fits it, and decode steps no more than those chunks' tokens. A node
	// takes these (runtime/node/node.cpp), so a plan it fits is held by construction
	int chunks_in_flight = 0, steps_in_flight = 0, chunks_wanted = 0, steps_wanted = 0;
	// the prompt's chunks whose values are kept, which are also the chunks between its checkpoints (The checkpoint,
	// Keep: protocol/node/node_states.cpp): the settings', or with a memory the most up to the settings' with which the
	// heaviest node still fits it, the layers divided and the chunks in flight chosen with one kept. A node takes it
	// too; every node's budget is the plan's, so every shard takes its checkpoints at the same steps
	int chunks_kept = 0, kept_wanted = 0;
	UdpBuffers udp;			// the UDP sockets' buffers (runtime/net.h, udp_bufs), in the network item
	std::vector<NodeBudget> node;	// by stage: every node of it (the most of its ranks)
	std::vector<int> table_stages;	// the stages whose layers read a table, by the division (Layout::table_stages)
	uint64_t memory = 0;		// a node's, the plan's (0: not said: nothing is refused)
	uint64_t checkpoint_most = 0;	// the largest checkpoint of the layout's shards
	uint64_t graph_cap = 0;		// the graph cache's cap (UINT64_MAX: none)
	const NodeBudget &heaviest() const;
	// "" if the heaviest node fits the memory (if said) and the sockets' buffers the device's limits (if said:
	// udp.max, bufs_over), else why not
	std::string refusal() const;
	bool fits() const { return refusal().empty(); }
	// a line a stage, item by item (MiB), and whether the heaviest node fits
	void print(FILE *f) const;
};

// The budget of layout lay (its store), link and settings set (n_ctx among them) on model g, with the graph cache's cap graph_cap
// (bytes; below 0: GRAPH_CAP; INT64_MAX: none, what the graphs need bounds them), nodes of memory bytes and the
// device's socket limits sock; the layers divided by it (divide_layers: of the divisions that fit it, the fastest
// at a prompt), or as given (another division, to compare). A prompt's speed first: the layers are divided and the
// chunks in flight chosen with one chunk kept, the least. The chunks in flight are the most up to the settings' with which both fit (Budget::chunks_in_flight):
// the memory lowers the count; a socket's buffers hold one chunk's datagrams whatever the count, so they fit the
// limits with every count or with none. A plan that does not fit even with one chunk in flight is refused. Then
// the chunks kept are the most up to the settings' with which that division still fits (Budget::chunks_kept)
Budget layout_budget(const model::GgufModel &g, const protocol::Layout &lay, const protocol::Link &link, const protocol::Settings &set, int64_t graph_cap,
		     uint64_t memory, const SocketLimits &sock = {}, const model::Stages *given = nullptr);
Budget plan_budget(const RunPlan &p);		// the plan's (its model opened, metadata only)
Budget plan_budget(const model::GgufModel &g, const RunPlan &p);	// ... on its model g: the plan's division, if it says one

// What the network takes at most on a node whose largest message by TCP is msg_most bytes and whose UDP sockets
// ask udp (net.h): the sockets' buffers as the kernel counts them (twice what is asked of it), CONN_MAX
// connections each way (endpoint.h: whatever the network's size) and the messages held, as the runtime caps them
uint64_t network_bound(uint64_t msg_most, const UdpBuffers &udp);
// Whether the buffers of a node's sockets fit the device's limits (b.max): a UDP socket's in and multicast what may
// be asked to receive, out to send; each way, a TCP connection's TCP_BUF (runtime/net.h), a fetch's FETCH_BUF
// (fetch.h) and a connection's for the tables' rows, ROWS_BUF (rows.h). The kernel counts twice what is asked: a
// buffer of x bytes asks x / 2 of the limit (buf_over). "" if they fit (or the limits are not said), else which does
// not and the limit.
std::string bufs_over(const UdpBuffers &b);
// ... and the tables' rows across the network (runtime/node/rows.h) on a node of stage g: on a stage that reads tables
// (Layout::table_stages) a connection to a node that holds them; on a stage whose nodes hold some, the connections
// such a node serves and one answer
uint64_t rows_bound(const protocol::Layout &lay, int g);

}	// namespace runtime
