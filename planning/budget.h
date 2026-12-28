// The plan of a layout: how the model's layers are divided among the stages, and how much memory a node takes, item by
// item. It is made from the model's data (planning/model_data.h), the layout, the settings, and the profiles of the
// devices and the network. A real node and a simulation go by the same plan.
//
// Every item is an upper bound that holds while the node runs. None is chosen by how much memory is left. If the
// heaviest node does not fit its memory, or the fullest storage does not fit the device's, the plan is refused before
// anything starts.
//
// A node's budget is the larger of two sums:
// - running: its weights; the KV cache, the kept graphs and the values of the request it computes; the socket buffers;
//   what the protocol keeps (max_memory_bytes); a step's scratch; the rest of the process; the page tables;
// - loading: its weights, the loader's buffers, the socket buffers, the protocol's tables, the ranges it pulls into its
//   storage, the rest of a loading process, the page tables.
//
// The nodes may be of several kinds of device (device/devices.h). What all nodes must agree on is settled once for the
// whole plan: the layers are divided for the smallest memory of any kind and at the nominal device's speed, and each
// number's range follows from the kind it is hardest on. Then each kind is judged on its own. A node may move to any
// shard, so a kind that cannot hold the heaviest stage makes the plan fail.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "device/devices.h"
#include "device/network.h"
#include "planning/model_data.h"
#include "planning/numbers.h"
#include "planning/sockets.h"
#include "planning/stage.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace planning {

// The rest of the process, running and loading: measured, with a margin.
constexpr uint64_t fixed_running = 2560ull << 10, fixed_loading = 3ull << 20;

struct NodeBudget {
	int stage_index = 0, first = 0, last = 0;  // the stage, and its first and last layer
	StageCost stage;  // weights, KV cache, scratch, bytes read a token, stored tables, load buffers
	// values_kept: the request's values held whole. values_in_flight: for the step being computed, the values that
	// arrive in pieces and the partial sums (max_run_values). network: network_bound.
	uint64_t values_kept = 0, values_in_flight = 0, graphs = 0, network = 0;
	// From MemoryBudget. for_peers: what the node makes and reads for others, and what waits for its uplink.
	// tables: the tables that grow with the number of nodes, and the request headers. pulling: the ranges on their
	// way into its storage, while it runs and while it loads.
	uint64_t for_peers = 0, bookkeeping = 0, pulling = 0;
	uint64_t mapped() const  // running, without the page tables
	{
		return stage.weights + stage.kv_cache + values_kept + values_in_flight + graphs + network + for_peers +
			bookkeeping + pulling + stage.scratch + fixed_running;
	}
	uint64_t page_tables_bytes() const { return page_tables(mapped()); }
	uint64_t running() const { return mapped() + page_tables_bytes(); }
	uint64_t loading() const
	{
		const uint64_t mapped_bytes =
			stage.weights + stage.load_bytes() + network + bookkeeping + pulling + fixed_loading;
		return mapped_bytes + page_tables(mapped_bytes);
	}
	uint64_t peak() const { return std::max(running(), loading()); }
};

// The most a node's storage holds: the weights of the shards the layout assigns to it, the tables of their stages
// (Layout::assigned_shards_by_node, assigned_tables), and the logs of one longest request. That request has n_ctx steps
// of one token each (step_values_budget), logged at the stage whose log is the largest.
struct NodeStored {
	int node = -1;   // the first of the nodes whose storage holds the most
	int shards = 0;  // how many shards are assigned to it
	uint64_t weights = 0, tables = 0, logs = 0;
	uint64_t logs_token = 0;  // bytes of logs per token: logs is n_ctx times this
	uint64_t all() const { return weights + tables + logs; }
};

// One kind of device among the plan's nodes, and what a node of this kind must hold.
struct KindBudget {
	std::string name;         // empty: all nodes are of one kind
	std::vector<int> nodes;   // the nodes of this kind
	uint64_t memory = 0;      // a node's memory (0: unknown, nothing is refused for it)
	uint64_t storage = 0;     // a node's storage (0: unknown, nothing is refused for it)
	NodeStored stored;        // the fullest storage among its nodes
	UdpBuffers udp;           // a node's socket buffers (udp_room), with this device's limits
	std::string who() const;  // "device NAME (nodes ..): ", to begin a message; empty if name is
};

// Why no group can run on this layout, however much its nodes hold; "" if one can. The protocol needs two shards at
// least. A requester picks its number above the highest number that the nodes report, and a node reports it only once
// it has heard another node since it started (Datagram::lowest_free_request_number). A node alone in the group never
// reports it, so no request would ever begin.
std::string layout_refusal(const protocol::Layout &layout);
inline constexpr int min_shards = 2;

struct Budget {
	int shards = 0;                 // in the layout
	std::string layout_refused;     // layout_refusal of the layout
	std::vector<int> first;         // each stage's first layer, then the number of layers (G + 1 entries)
	std::vector<NodeBudget> node;   // by stage: any of its nodes (the most over the ranks)
	std::vector<int> table_stages;  // the stages whose layers read a table (Layout::table_stages)
	std::vector<KindBudget> kinds;  // the kinds of device among the nodes
	const KindBudget &kind_of(int node) const;
	uint64_t graph_cap = 0;  // the most bytes of kept graphs (UINT64_MAX: no cap)
	// The settings' numbers against the plan's conditions: their ranges, what follows from them, and which of them
	// are out of range (planning/numbers.h).
	Chosen chosen;
	Numbers numbers;
	const NodeBudget &heaviest() const;
	// "" if a group can run by this plan, else the first reason why not, with the kind of device it is about. The
	// plan is refused if the layout is (layout_refusal), if the heaviest node exceeds a kind's memory, if the
	// fullest storage exceeds the device's, if a number breaks a premise of the protocol
	// (Numbers::broken_premises), or if the socket buffers exceed the device's limits (buffers_refusal). A limit
	// that is unknown refuses nothing.
	std::string refusal() const;
	bool fits() const { return refusal().empty(); }
	// Prints a line per stage with each item in MiB; for each kind of device, whether the heaviest node, the
	// storage and the sockets fit; and the numbers against their conditions, in sentences. The last line ("figures:
	// ..") is for programs.
	void print(FILE *file) const;
	// "name value name value ..": the numbers (Numbers::figures), the log bytes of one token, the number of shards
	// and the least allowed, then each amount that a plan can be refused for, followed by its limit: a node's
	// memory, its storage and its socket buffers (as requested from the kernel), in bytes. Each pair is of the kind
	// of device that comes closest to the limit (0 0: no limit is known).
	std::string figures() const;
};

// A division of the layers as the planning has it, each stage's first layer and then the number of layers, from the
// first layers of the stages after the first, which rise. Throws if the last of them is no layer of the model.
std::vector<int> make_division(const std::vector<int> &first_layers, int layer_count);

// Makes the budget. The data must be made for the layout's P and S and the settings' n_ctx and chunk_len, else it
// throws. graph_cap: the most bytes of kept graphs (UINT64_MAX: no cap). given: the division to use (make_division);
// nullptr: divide_layers makes one that fits with the memory that the protocol takes under it, if one is found. A plan
// that does not fit is returned all the same: see Budget::refusal.
Budget layout_budget(const ModelData &data, const protocol::Layout &layout, const device::NetworkSpec &network,
	const protocol::Settings &settings, uint64_t graph_cap, const device::Devices &devices,
	const std::vector<int> *given = nullptr);

// What a model asks of the nodes of a layout, by stage. A plan makes it from the model's data (demands_of), a
// simulation from its profile (simulator/run/build.cpp).
struct Demands {
	protocol::ModelShape shape;  // the bytes that stages exchange and store
	// Seconds that a step of one token takes on the nominal device: reading memory, and computing beyond that.
	// ops_s is empty in a plan, which does not reckon it.
	std::vector<double> reads_s, ops_s;
};

// From a model's data. first: each stage's first layer, then the number of layers. memory_gbs: the memory's bandwidth,
// GB/s. A step takes as long as its node reads memory for one token.
Demands demands_of(
	const ModelData &data, const protocol::Layout &layout, const std::vector<int> &first, double memory_gbs);

// One step on a stage, computed in compute_s. duration_s: compute_s, the stage's all-reduces and its handoff on the
// link, and the ask that starts the step (one way and a tick). uplink_bytes: what the step puts on a node's uplink
// (protocol::step_uplink_bytes).
struct StageStep {
	double duration_s = 0, uplink_bytes = 0;
};
StageStep stage_step(const protocol::ModelShape &shape, int stage, double compute_s, int token_count, int P,
	const device::NetworkSpec &network, const protocol::Settings &settings);

// The conditions that the ranges of the chosen numbers follow from (planning/numbers.h). A step and a load are those of
// the slowest stage on the slowest kind of device among the nodes.
Conditions conditions(const Demands &demands, const protocol::Layout &layout, const device::NetworkSpec &network,
	const protocol::Settings &settings, const device::Devices &devices);

}  // namespace planning
