// The planning: of a model's data (planning/model_data.h), a layout, the device's and the network's profiles and the
// settings wanted, how the layers are divided among the stages, and a compute node's memory item by item: the most it
// holds of each, a bound held while it runs. No item is chosen by what is left of the memory: a plan whose heaviest node
// does not fit its memory is refused before anything starts. A real node and a simulation go by the same one.
// The items: its weights; for each request computed at once (Settings::requests_at_once), a KV cache of n_ctx positions,
// the graphs kept on it and the request's values kept and in flight; the network's buffers, the checkpoints in memory,
// what it makes for others and what waits for its link up, its tables that grow with the nodes, a step's scratch, the
// rest of the process, and their page tables (Node::held_most says the protocol's). Loading, it holds its weights, the
// loader's buffers, its network, its tables and a loading process's rest instead. Its budget is the larger of the two.
// Holding a request's coordinator role, a node keeps what it held on its shard until it may leave it, and then less.
// Its storage holds what the layout has it hold, which it pulls back once that is gone, and a request's logs: a plan
// whose fullest storage does not fit the device's is refused before anything starts as well.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "device/network.h"
#include "device/spec.h"
#include "planning/model_data.h"
#include "planning/numbers.h"
#include "planning/sockets.h"
#include "planning/stage.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace planning {

// The process besides the items, running and loading (measured), with room.
constexpr uint64_t fixed_running = 2560ull << 10, fixed_loading = 3ull << 20;

struct NodeBudget {
	int g = 0, first = 0, last = 0;	// its stage, the stage's layers
	StageCost stage;		// weights, KV cache, scratch, what a token reads, the tables stored, the loader's buffers
	// the requests' values (request_values_most): those held whole, with the request and its tokens; of the step it
	// computes, what comes of it in pieces and its partial sums
	uint64_t values_kept = 0, values_in_flight = 0, graphs = 0, network = 0, checkpoints = 0;
	// what it makes and reads for others and what waits for its link up (Node::HeldMost::serving); its tables that grow with the
	// nodes (Node::HeldMost::tables); what it pulls into its storage, running or loading (Node::HeldMost::pulled)
	uint64_t serving = 0, tables = 0, pulled = 0;
	uint64_t mapped() const	// running, but the page tables
	{
		return stage.held + stage.kv_caches + values_kept + values_in_flight + graphs + network + checkpoints + serving + tables +
		       pulled + stage.scratch + fixed_running;
	}
	uint64_t pages() const { return page_tables(mapped()); }
	uint64_t running() const { return mapped() + pages(); }
	uint64_t loading() const
	{
		const uint64_t m = stage.held + stage.load_bytes() + network + tables + pulled + fixed_loading;
		return m + page_tables(m);
	}
	uint64_t peak() const { return std::max(running(), loading()); }
};

// What a node's storage holds at most: the weights of the shards the layout has it hold and the tables of their stages
// that read one (Layout::stores, tables_held), each as a node of its stage holds them (StageCost: held, tables), and of
// each lane a longest request's log at the stage whose log is the largest: n_ctx steps of a token, the most a request
// of n_ctx tokens has, each with a step's values (protocol's step_values)
struct NodeStored {
	int node = -1;		// the node (the first of those whose storage holds the most)
	int shards = 0;		// the shards the layout has it hold
	uint64_t weights = 0, tables = 0, logs = 0;
	uint64_t all() const { return weights + tables + logs; }
};

struct Budget {
	std::vector<int> first;		// the division: each stage's first layer, then the number of layers (G + 1)
	UdpBuffers udp;			// the UDP sockets' buffers (planning/sockets.h, udp_room), in the network item
	std::vector<NodeBudget> node;	// by stage: every node of it (the most of its ranks)
	std::vector<int> table_stages;	// the stages whose layers read a table, by the division (Layout::table_stages)
	uint64_t memory = 0;		// a node's, the plan's (0: not said: nothing is refused)
	uint64_t storage = 0;		// a node's storage, the device's (0: not said: nothing is refused for it)
	NodeStored stored;		// the node whose storage holds the most
	uint64_t checkpoint_most = 0;	// the largest checkpoint of the layout's shards
	uint64_t graph_cap = 0;		// the graph cache's cap (UINT64_MAX: none)
	// the numbers chosen (the settings') against the plan's conditions: their ranges, what
	// follows of them, and whether each is within its range (planning/numbers.h)
	Chosen chosen;
	Numbers numbers;
	const NodeBudget &heaviest() const;
	// "" if the heaviest node fits the memory (if said), the fullest storage the device's (if said), the sockets'
	// buffers the device's limits (if said: udp.max, bufs_over), the largest checkpoint a value's size, and no number
	// chosen fails a premise of the rules in the plan's conditions (Numbers::fails), else why not
	std::string refusal() const;
	bool fits() const { return refusal().empty(); }
	// a line a stage, item by item (MiB), and whether the heaviest node fits
	void print(FILE *f) const;
};

// The budget of the layout and the settings set on the model of data m (made for the layout's P and S, the settings'
// n_ctx and chunk_len: else it throws), network net, with the graph cache's cap graph_cap (bytes; UINT64_MAX: none),
// nodes of device dev (its memory, bytes, 0: not said; its storage's size; its socket limits; its memory's bandwidth,
// which with the network reckons the layout's times); the layers divided by it (divide_layers), or as given (each
// stage's first layer, then the number of layers); then the fullest storage (Budget::stored). A plan whose heaviest node
// or fullest storage does not fit is refused (Budget::refusal).
Budget layout_budget(const ModelData &m, const protocol::Layout &layout, const device::NetworkSpec &net, const protocol::Settings &set,
		     uint64_t graph_cap, const device::DeviceSpec &dev, const std::vector<int> *given = nullptr);

// The copies of a shard's checkpoint one of its nodes gives at the most (Conditions::copies), every node on its home
// shard but the one that first holds the coordinator's role (the last, protocol::at_order): the storages that hold the
// shard and are not on it (Layout::keeps_copies), shared among the nodes on it
int copies_a_giver(const protocol::Layout &layout);

// What a model on a layout takes of its nodes, by stage: a plan's, by its data (demands_of), or a simulation's, by its
// profile (simulator/run/build.cpp)
struct Demands {
	protocol::ModelShape shape;		// its all-reduces, its handoff, what it hands on, a shard's weights as a storage holds them
	std::vector<double> compute_s;		// a step of a token computed
	double head_s = 0;			// ... a shard's rows of the head
	uint64_t checkpoint_bytes = 0;		// the largest checkpoint, at the longest context
};

// ... of a model of data m, the layers divided as `first` says (each stage's first layer, then the number of layers),
// on nodes of a memory of gbs GB/s: a step is its node's read of what a token reads
Demands demands_of(const ModelData &m, const protocol::Layout &layout, const std::vector<int> &first, int n_ctx, double gbs);

// A step of T tokens on stage g, computed in compute_s: that, its all-reduces' and its handoff's time on the link, and the
// ask that starts it (a trip and a tick); and what it puts on a node's link up (protocol::step_up_bytes)
struct StageStep {
	double s = 0, up_bytes = 0;
};
StageStep stage_step(const protocol::ModelShape &shape, int g, double compute_s, int T, int P, const device::NetworkSpec &net,
		     const protocol::Settings &set);

// The conditions the ranges of the numbers chosen follow from (planning/numbers.h): the layout, the network and the
// device, and what the model takes of them. A token: every stage's step (stage_step) and the head's rows. A shard's load:
// the heaviest stage's weights read of the storage. A poll: a datagram with no piece, as long as one may be, on the link
// up, or the core's work on it and on its answer
Conditions conditions(const Demands &m, const protocol::Layout &layout, const device::NetworkSpec &net, const protocol::Settings &set,
		      const device::DeviceSpec &dev);

}	// namespace planning
