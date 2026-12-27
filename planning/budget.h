// The planning: of a model's data (planning/model_data.h), a layout, the devices' and the network's profiles and the
// settings wanted, how the layers are divided among the stages, and a compute node's memory item by item: the most it
// holds of each, a bound held while it runs. No item is chosen by what is left of the memory: a plan whose heaviest node
// does not fit its memory is refused before anything starts. A real node and a simulation go by the same one.
// The items: its weights; for the request it computes, a KV cache of n_ctx positions,
// the graphs kept on it and the request's values kept and in flight; the network's buffers, what it makes for others and
// what waits for its link up, its tables that grow with the nodes, a step's scratch, the rest of the process, and their
// page tables (Node::held_most says the protocol's). Loading, it holds its weights, the loader's buffers, its network, its tables and a loading process's rest instead. Its budget is the larger of the two.
// Its storage holds what the layout has it hold, which it pulls back once that is gone, and a request's logs: a plan
// whose fullest storage does not fit the device's is refused before anything starts as well.
// Where the nodes are of several kinds of device (device/devices.h), what all go by alike is the plan's to settle, once:
// the layers divided for the least memory of the kinds', at the nominal device's speed; each number's range by the kind
// it is hardest on. And each kind is judged of its own: a node may come to serve any shard, so a kind that cannot hold
// the heaviest stage has no place in the plan.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "device/network.h"
#include "device/devices.h"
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
	// the requests' values (request_values_most): those held whole; of the step it
	// computes, what comes of it in pieces and its partial sums
	uint64_t values_kept = 0, values_in_flight = 0, graphs = 0, network = 0;
	// what it makes and reads for others and what waits for its link up (Node::HeldMost::serving); its tables that grow with the
	// nodes, and the requests' headers (Node::HeldMost::tables); what it pulls into its storage, running or loading (Node::HeldMost::pulled)
	uint64_t serving = 0, tables = 0, pulled = 0;
	uint64_t mapped() const	// running, but the page tables
	{
		return stage.held + stage.kv_cache + values_kept + values_in_flight + graphs + network + serving + tables +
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
// that read one (Layout::stores, tables_held), each as a node of its stage holds them (StageCost: held, tables), and
// a longest request's log at the stage whose log is the largest: n_ctx steps of a token, the most a request
// of n_ctx tokens has, each with a step's values (protocol's step_values)
struct NodeStored {
	int node = -1;		// the node (the first of those whose storage holds the most)
	int shards = 0;		// the shards the layout has it hold
	uint64_t weights = 0, tables = 0, logs = 0;
	uint64_t logs_token = 0;	// a token's share of the logs: n_ctx of them are the logs
	uint64_t all() const { return weights + tables + logs; }
};

// A kind of device the plan's nodes are of, and what it is to hold
struct KindBudget {
	std::string name;		// (empty: every node is of it)
	std::vector<int> nodes;		// those of it
	uint64_t memory = 0;		// a node's, the plan's (0: not said: nothing is refused)
	uint64_t storage = 0;		// a node's storage, the device's (0: not said: nothing is refused for it)
	NodeStored stored;		// of its nodes, the one whose storage holds the most
	UdpBuffers udp;			// a node's UDP sockets' buffers (planning/sockets.h, udp_room), under the device's limits
	std::string who() const;	// what a line that is of it begins with: its name and its nodes (empty: every node is of it)
};

// Why no group is to run on this layout, whatever its nodes hold; "": nothing is against it. The rules take a model that no
// node holds alone: of two shards at the least, so that while a request can be computed at all two nodes are there. A
// requester numbers its request past what a node says the numbers are at, and a node says so once it has heard another
// node since it started (Datagram::next): one alone never says it, and no request would ever begin
std::string layout_refusal(const protocol::Layout &layout);
inline constexpr int shards_least = 2;

struct Budget {
	int shards = 0;			// the plan's layout's
	std::string layout_refused;	// ... and its layout_refusal
	std::vector<int> first;		// the division: each stage's first layer, then the number of layers (G + 1)
	std::vector<NodeBudget> node;	// by stage: every node of it (the most of its ranks)
	std::vector<int> table_stages;	// the stages whose layers read a table, by the division (Layout::table_stages)
	std::vector<KindBudget> kinds;	// the kinds of device the nodes are of
	const KindBudget &kind_of(int node) const;	// ... node's
	uint64_t graph_cap = 0;		// the graph cache's cap (UINT64_MAX: none)
	// the numbers chosen (the settings') against the plan's conditions: their ranges, what
	// follows of them, and whether each is within its range (planning/numbers.h)
	Chosen chosen;
	Numbers numbers;
	const NodeBudget &heaviest() const;
	// "" if the layout is one a group can run on (layout_refusal) and on each kind of device the heaviest node fits the memory (if said), the fullest storage the device's (if said),
	// the sockets' buffers the device's limits (if said: udp.max, bufs_over), and no number chosen fails a premise of the
	// rules in the plan's conditions (Numbers::fails), else why not, and on which kind
	std::string refusal() const;
	bool fits() const { return refusal().empty(); }
	// a line a stage, item by item (MiB), and of each kind of device whether the heaviest node fits; then the numbers
	// against their conditions, in sentences, and last what of all this a program reads, on a line of names and values
	// ("figures: ..")
	void print(FILE *f) const;
	// ... "name value name value ..": the numbers' (Numbers::figures); the most a token of a request takes of a storage, in
	// its logs; and what a plan is refused by, each beside what it is held against: the shards, and what a node takes of its
	// memory, its storage and its sockets' buffers (as asked), in bytes, on the kind of device it takes the most of
	std::string figures() const;
};

// The budget of the layout and the settings set on the model of data m (made for the layout's P and S, the settings'
// n_ctx and chunk_len: else it throws), network net, with the graph cache's cap graph_cap (bytes; UINT64_MAX: none),
// nodes of these devices (each kind's memory, bytes, 0: not said; its storage's size; its socket limits; the nominal
// one's memory's bandwidth, which with the network reckons the layout's times); the layers divided by it (divide_layers),
// or as given (each stage's first layer, then the number of layers); then each kind's fullest storage (KindBudget::stored).
// A plan whose heaviest node or fullest storage does not fit is refused (Budget::refusal).
Budget layout_budget(const ModelData &m, const protocol::Layout &layout, const device::NetworkSpec &net, const protocol::Settings &set,
		     uint64_t graph_cap, const device::Devices &devices, const std::vector<int> *given = nullptr);

// What a model on a layout takes of its nodes, by stage: a plan's, by its data (demands_of), or a simulation's, by its
// profile (simulator/run/build.cpp)
struct Demands {
	protocol::ModelShape shape;		// its all-reduces, its handoff, what it hands on, a shard's weights as a storage holds them
	// a step of a token computed on the nominal device: its memory's read of it, and what its ops take beyond that (none: a
	// plan reckons none)
	std::vector<double> reads_s, ops_s;
};

// ... of a model of data m, the layers divided as `first` says (each stage's first layer, then the number of layers),
// on nodes of a memory of gbs GB/s: a step is its node's read of what a token reads
Demands demands_of(const ModelData &m, const protocol::Layout &layout, const std::vector<int> &first, double gbs);

// A step of T tokens on stage g, computed in compute_s: that, its all-reduces' and its handoff's time on the link, and the
// ask that starts it (a trip and a tick); and what it puts on a node's link up (protocol::step_up_bytes)
struct StageStep {
	double s = 0, up_bytes = 0;
};
StageStep stage_step(const protocol::ModelShape &shape, int g, double compute_s, int T, int P, const device::NetworkSpec &net,
		     const protocol::Settings &set);

// The conditions the ranges of the numbers chosen follow from (planning/numbers.h): the layout, the network and the
// devices, and what the model takes of them, each of the kind of device it takes the longest. A shard's load: the heaviest
// stage's weights read of the storage. A poll: a datagram with no piece, as long as one may be, on the link up, or the
// core's work on it and on its answer
Conditions conditions(const Demands &m, const protocol::Layout &layout, const device::NetworkSpec &net, const protocol::Settings &set,
		      const device::Devices &devices);

}	// namespace planning
