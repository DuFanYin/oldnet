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
//   what the protocol keeps (max_memory_bytes); a step's scratch; a snapshot being installed; the rest of the
//   process; the page tables;
// - loading: its weights, the loader's buffers, the socket buffers, the protocol's tables, the ranges it pulls into its
//   storage, the rest of a loading process, the page tables.
//
// The nodes may be of several kinds of device (device/devices.h). What all nodes must agree on is settled once for the
// whole plan: the layers are divided for the smallest memory of any kind and at the nominal device's speed, and each
// number's range follows from the kind it is hardest on. Then each kind is judged on its own. A node may move to any
// shard, so a kind that cannot hold the heaviest stage makes the plan fail.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/indexed_vector.h"
#include "device/devices.h"
#include "device/network.h"
#include "planning/model_data.h"
#include "planning/numbers.h"
#include "planning/recovery_bound.h"
#include "planning/sockets.h"
#include "planning/speeds.h"
#include "planning/stage.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace planning {

// The rest of the process, running and loading: the program, its threads' stacks and what the heap has free. Set by
// hand from what a node was seen to take, with a margin: nothing here derives them.
constexpr uint64_t fixed_running = 2560ull << 10, fixed_loading = 3ull << 20;

struct NodeBudget {
	int stage_index = 0, first = 0, last = 0;  // the stage, and its first and last layer
	StageCost stage;  // weights, KV cache, scratch, bytes read a token, stored tables, load buffers
	// values_kept: the request's values held whole. values_in_flight: for the step being computed, the values that
	// arrive in pieces and the partial sums (max_run_values). network: network_bound.
	uint64_t values_kept = 0, values_in_flight = 0, graphs = 0, network = 0;
	// From MemoryBudget. for_peers: what the node makes and reads for others, and what waits for its uplink.
	// bookkeeping: the tables that grow with the number of nodes, and the request headers. to_storage: the ranges
	// that it pulls and a snapshot that it saved, on their way into its storage, while it runs and while it loads.
	uint64_t for_peers = 0, bookkeeping = 0, to_storage = 0;
	uint64_t snapshot_install = 0;  // snapshot_install_bytes; none while it loads
	// What it holds while it runs, but the page tables: each item by the name it is printed under. An item more is
	// one line more here.
	struct Item {
		std::string_view name;
		uint64_t bytes = 0;
	};
	std::array<Item, 12> running_items() const
	{
		return { {
			{ "weights", stage.weights },
			{ "kv_cache", stage.kv_cache },
			{ "kept", values_kept },
			{ "flight", values_in_flight },
			{ "graphs", graphs },
			{ "network", network },
			{ "serving", for_peers },
			{ "nodes", bookkeeping },
			{ "to_storage", to_storage },
			{ "snapshot_install", snapshot_install },
			{ "scratch", stage.scratch },
			{ "fixed", fixed_running },
		} };
	}
	uint64_t mapped() const  // running, without the page tables
	{
		uint64_t bytes = 0;
		for (const Item &item : running_items())
			bytes += item.bytes;
		return bytes;
	}
	uint64_t page_tables_bytes() const { return page_tables(mapped()); }
	uint64_t running() const { return mapped() + page_tables_bytes(); }
	uint64_t mapped_loading() const  // the same while it loads
	{
		return stage.weights + stage.load_bytes() + network + bookkeeping + to_storage + fixed_loading;
	}
	uint64_t loading_page_tables_bytes() const { return page_tables(mapped_loading()); }
	uint64_t loading() const { return mapped_loading() + loading_page_tables_bytes(); }
	uint64_t peak() const { return std::max(running(), loading()); }
};

// The most a node's storage holds: the weights of the shards the layout assigns to it, the tables of their stages
// (Layout::assigned_shards_by_node, assigned_tables), and the logs of one longest request. That request has n_ctx steps
// of one token each (step_values_budget), logged at the stage whose log is the largest.
// With snapshots also, for each of those shards, that request's snapshots kept (Snapshots::kept_count), each as the
// largest stage's with n_ctx positions, and the shard's partial sums of the handoff; two that are not whole yet; and
// the logs of the stages of those shards but one (kept_log_bytes).
struct NodeStored {
	int node = -1;   // the first of the nodes whose storage holds the most
	int shards = 0;  // how many shards are assigned to it
	uint64_t weights = 0, tables = 0, logs = 0;
	uint64_t logs_token = 0;  // bytes of logs per token: logs is n_ctx times this
	uint64_t snapshots = 0;   // with what is logged for them (0: the group takes no snapshots)
	// No request's snapshots take more than snapshots_fixed and snapshots_token for each of its tokens.
	uint64_t snapshots_fixed = 0, snapshots_token = 0;
	uint64_t all() const { return weights + tables + logs + snapshots; }
	std::string snapshots_text() const;  // ", snapshots GB" for a sentence; empty if there are none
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

// What a plan is made for, besides the model's data.
struct Deployment {
	protocol::Layout layout;
	device::NetworkSpec network = {};
	device::Devices devices = device::Devices();
	protocol::Settings settings = {};
	bool is_timeout_set = false;               // the failure timeout was set by hand, and the plan keeps it
	std::optional<uint64_t> graph_cap = {};    // the most bytes of kept graphs (none: no cap)
	common::IndexedVector<int> division = {};  // as make_division gives it (empty: the planning divides the layers)
	Speeds speeds() const { return { network, devices.nominal().memory_gbs }; }
};

// Gives the deployment its settings: `defaults`, then the times that follow from its network (set_from_network), then
// each "NAME=VALUE" of --set, in order. Throws if one is no setting, or gives no value of it.
void assign_settings(
	Deployment &deployment, const protocol::Settings &defaults, const std::vector<std::string> &assignments);

struct Budget {
	std::string layout_refused;        // layout_refusal of the layout
	common::IndexedVector<int> first;  // each stage's first layer, then the number of layers (G + 1 entries)
	common::IndexedVector<NodeBudget> node_by_stage;  // any of the stage's nodes (the most over the ranks)
	std::vector<int> table_stages;                    // the stages whose layers read a table (Layout::table_stages)
	std::vector<KindBudget> kinds;                    // the kinds of device among the nodes
	const KindBudget &kind_of(int node_id) const;
	std::optional<uint64_t> graph_cap;  // the most bytes of kept graphs (none: no cap)
	protocol::Settings settings;        // those that the run goes by (run_settings)
	Conditions conditions;
	Numbers numbers;         // the settings' numbers against the conditions (planning/numbers.h)
	RecoveryBound recovery;  // how long a recovery may take by this plan (plan_recovery_costs)
	const NodeBudget &heaviest() const;
	// "" if a group can run by this plan, else the first reason why not, with the kind of device it is about. The
	// plan is refused if the layout is (layout_refusal), if the heaviest node exceeds a kind's memory, if the
	// fullest storage exceeds the device's, if a number breaks a premise of the protocol
	// (Numbers::broken_premises), or if the socket buffers exceed the device's limits (buffers_refusal). A limit
	// that is unknown refuses nothing.
	std::string refusal() const;
	bool fits() const { return refusal().empty(); }
	// Prints the budget for people: a line per stage with each item in MiB; for each kind of device, whether the
	// heaviest node, the storage and the sockets fit; and the numbers against their conditions, in sentences. Then
	// what programs read, and they read nothing else of it:
	// - print_stage_bytes' lines;
	// - "figures: name value name value ..": the numbers (Numbers::figures); logs_token_bytes, the most bytes that
	//   a token of a request takes in a node's logs; with snapshots, snapshots_bytes, snapshots_fixed_bytes and
	//   snapshots_token_bytes (NodeStored's);
	// - "recovery: name value name value ..": how long a recovery may take (RecoveryBound), in seconds;
	// - "refused: WHY", if the plan is refused.
	void print(FILE *file) const;
	// Prints a line per stage: "stage_bytes: stage G first LAYER last LAYER name value ..", each item in bytes.
	void print_stage_bytes(FILE *file) const;
};

// The first layers of the stages after the first, as a run's plan and --division give them: "F1,F2,..", each at least
// 1, rising. Nothing if the text is not that.
std::optional<std::vector<int>> parse_division(std::string_view text);

// A division of the layers as the planning has it, each stage's first layer and then the number of layers, from the
// first layers of the stages after the first, which rise. Throws if the last of them is no layer of the model.
common::IndexedVector<int> make_division(const std::vector<int> &first_layers, int layer_count);
// The one that --division's text gives. Throws if the text gives none.
common::IndexedVector<int> read_division(const std::string &text, int layer_count);

// Makes the budget. The data must be made for the layout's P and S and the settings' n_ctx and chunk_len, else it
// throws. A plan that does not fit is returned all the same: see Budget::refusal.
Budget layout_budget(const ModelData &data, const Deployment &deployment);

}  // namespace planning
