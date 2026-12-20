// What the cluster's parts stand on (simulated_cluster.h): the run's configuration (SimulationConfig) and its ground,
// SimulationEnvironment (its time, its record, the references, the counts the nodes keep). A node's machine
// (machine.h), its storage (fake_storage.h) and its compute side (fake_compute.h) use these; the cluster is made of them.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "device/spec.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/request_steps.h"
#include "simulator/cluster/fake_model.h"
#include "simulator/cluster/rng.h"
#include "simulator/cluster/event_queue.h"

namespace simulator {

using CheckpointKey = std::tuple<uint32_t, int, int32_t>;	// request, shard, step

// The made-up model a node computes, the compute side that runs it and its memory: what a step takes, what it
// sends and keeps, how long a shard takes to load and to fetch
struct FakeModel {
	int allreduces = 2;			// all-reduces a step (the real model: 6 a layer, model/step/stage_plan.h)
	double step_ms = 260;		// a decode step on a shard (224 shards of nodes equivalent to a Duo 256M: 3.68 s a token over 14 stages)
	size_t hidden_bytes = 32768;	// what a stage hands on, per token
	size_t handed_bytes = 32784;	// ... with a handoff (several shards a stage), but the handoff's sum (the real
					// model's: the residual streams and the FFN's inject of its last layer)
	size_t partial_bytes = 8192;	// a partial sum, per token (the real model's: 8192; a mix's projection 1040; at 16
					// shards a stage, the mixer's input 512 and the FFN's 1536)
	size_t own_bytes = 0;		// ... of it, the node's own, which the sum takes as it is (the real model's: the mixer's
					// input all of it, the FFN's 512 of 1536; Node::partial_out)
	int vocab = 248320;
	size_t head_in_bytes = 8192;	// the head's input, which the last stage hands every other stage (the real model's:
					// its last position mixed and normed, n_embd floats)
	double head_ms = 12;		// a shard's rows of the head on it, on a node of another stage (the real model's at 224
					// shards: 2.3 MiB of rows, about a twentieth of what a decode step reads)
	double cb_ms = 1;		// a compute side's answer reaches the protocol up to this long after it is
					// made, at random (the runtime posts it to the node's loop)
	bool warm = true;		// the run starts with every node's home shard already read
	// a node's process memory, MiB: the compute side at a step of T tokens
	// (mem_base + mem_tok_kb x T), each request's graph and KV cache (kv_cache_kb a token of it), the
	// values the protocol keeps. Over the device's memory (0: not watched) the node is out of memory: it goes off
	double mem_base = 168, mem_tok_kb = 224, graph_mb = 1, kv_cache_kb = 6;
	// a KV cache's bytes, as a snapshot or a checkpoint carries it (docs/compute.md): kv_cache_mb, and an
	// attention layer's cache, kv_cache_attn_mb at kv_cache_pos positions, in proportion to the positions
	// used (every shard taken to have one: the larger of the two sizes). tiny: 16 bytes
	double kv_cache_mb = 0.4, kv_cache_attn_mb = 2.6, kv_cache_pos = 2048;
	bool tiny = false;
	double load_ms = 15000;		// a shard loaded from storage: all of it the storage's read, in its turn (the runtime's)
	double fetch_ms = 12000;	// a shard fetched alone over a node's link (its weights: the tables are not
					// fetched, runtime/node/rows.h), and read as it comes: read when the fetch ends
	// a step's rows of the tables a token (model/tables.h): of the token embeddings and of the PLE table, how many
	// and the bytes of each (the model's), which a node of stage 0 that does not hold the tables asks for
	int rows_embd = 1, rows_ple = 16;
	double row_embd_bytes = 2176, row_ple_bytes = 72;
};

// A broken compute side, on purpose, to check the checks: each must be reported
struct PlantedBugs {
	bool hold = false;		// a broken compute side, to check the checks: a step waiting at an all-reduce
					// keeps the node from the other requests' steps (no yielding)
	double forgotten_answer = 0;		// a step forgotten (or its KV cache replaced, or the shard loaded again)
					// still calls back, at random, a little later, with what it had: its data
					// changed, so that a protocol that took it would go wrong
};

struct SimulationConfig {
	// The device each node is, the duo256m (device::duo256m):
	// - its memory's bandwidth: a snapshot of a request's state takes twice its bytes at it, as the runtime charges
	//   one (Runner::outside); a restore is not charged;
	// - its memory: none watched unless given;
	// - its storage, the duo256m's (emulator/devices.py): each read or write (of a checkpoint; of a table's row) its
	//   latency, then its bytes at its rate; neither: at once, and none lost with the process;
	// - its one core (device/core.h, Machine::core): a message the protocol takes in, a datagram it sends, a second
	//   of the node's life (its ticks), the duo256m's as a run's plan has them (emulator/devices.py, core_costs), in
	//   ns; all 0: none charged.
	device::DeviceSpec device = device::duo256m();
	FakeModel model;
	PlantedBugs bugs;
};

struct Reference {			// a request computed in one place
	std::vector<int32_t> prompt;
	int n_gen = 0;
	protocol::RequestSteps steps;
	std::vector<int32_t> tokens;
	std::vector<std::vector<uint64_t>> kv_cache_hash;	// by step, by shard: the KV cache's hash after it
	int32_t last() const { return steps.M() + n_gen - 2; }
};

// What every part of the cluster reads, and the counts the devices keep, each naming its writer: the event queue's time; the run's record (every event handled mixed into the hash, the lines logged); the
// run's configuration; the requests as computed in one place; and what follows from the configuration alone.
struct Machine;

struct SimulationEnvironment : EventQueue {
	protocol::Layout layout;
	protocol::Link link;		// a node's (the network's rate)
	protocol::Settings set;
	SimulationConfig host;
	uint64_t seed;
	std::vector<double> slow;		// by node: its compute this many times slower (empty: none)
	std::map<uint32_t, Reference> refs;	// by request (the cluster's, as a coordinator of it is added)
	uint64_t serial = 0;			// numbers the compute sides' steps, stretches and loads
	bool frozen = false;	// a counterfactual: no more faults, no requester starts, no shard load ends (the nodes
				// stay on their shards as the oracle's frozen run has them); its coordinators have spent
				// their recomputations by then (protocol::Coordinator::Simulation)
	// the record: the lines logged, each mixed into the hash
	bool verbose = false;
	uint64_t hash = 1469598103934665603ULL;	// of every event handled (FNV-1a)
	std::vector<std::string> wrong;		// lines logged as WRONG
	std::map<std::string, int> counts;	// by what the protocols and coordinators logged (shown, not checked)
	void log(const std::string &line);	// a protocol's or coordinator's line, or the simulation's event
	// after each event of a node's process, its node and device taken in (Machine::to_protocol): the cluster checks them
	// (SimulatedCluster::after_event)
	virtual void after_event(Machine &) {}
	virtual ~SimulationEnvironment() = default;
	void note(const std::string &line) const;	// the simulation's judging: not an event (not in the hash)
	void mix(uint64_t x);
	// the compute sides': steps whose rows of the tables came from another node, and those whose rows none gave
	// (FakeCompute::rows_ns); answers of work forgotten (PlantedBugs::forgotten_answer); when a step or a shard load last ended
	uint64_t rows_remote = 0, rows_none = 0, forgotten_answers = 0, last_work = 0;
	// the storages': checkpoints refused (too much waiting), their time reading back, incarnations learnt
	uint64_t checkpoints_refused = 0, read_back_ns = 0, incarnations_learnt = 0;
	uint64_t storage_waited_ns = 0;	// the storages' pieces waiting for others' (Machine::storage_use, storage_reserve)

	SimulationEnvironment(const protocol::Layout &l, const protocol::Link &k, const protocol::Settings &s, const SimulationConfig &h, uint64_t seed);
	int regular() const { return layout.P < 2 ? 0 : host.model.allreduces; }	// a step's all-reduces before the head's
	// The handoff (protocol/msg.h, handoff_allreduce): with several shards a stage, a stage before the last hands its
	// last all-reduce on (its partial sums of it, after what it hands on besides), and the next stage waits for its sum
	// first; the step's compute is the same
	bool hands_off(int g) const { return regular() > 0 && g < layout.G - 1; }
	bool hands_in(int g) const { return g > 0 && hands_off(g - 1); }
	int own_allreduces(int g) const { return regular() - (hands_off(g) ? 1 : 0); }	// the stage's own, by number
	// ... their partial sums' bytes a token, by stage (FakeModel's: own_bytes of partial_bytes its own); the handoff's,
	// partial_bytes all added (none: g hands none off)
	std::vector<std::vector<protocol::AllreduceBytes>> allreduce_bytes;
	protocol::AllreduceBytes handoff_bytes(int g) const;
	size_t handed_bytes() const { return regular() > 0 ? host.model.handed_bytes : host.model.hidden_bytes; }	// a token
	int n_allreduces(int shard, bool final) const;	// a step's own all-reduces on that shard, the head's included
	double stretch_ns(int T) const;			// a stretch of compute of a step of T tokens (on a node not made slower)
	size_t kv_cache_bytes(int32_t n_past) const;	// a KV cache's size (FakeModel::kv_cache_mb)
	size_t checkpoint_most() const;			// ... the largest (of kv_cache_pos positions)
	Reference reference(uint32_t request_id, const std::vector<int32_t> &prompt, int n_gen) const;
};

}	// namespace simulator
