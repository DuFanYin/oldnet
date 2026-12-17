// What the world's parts stand on (world.h): the run's ground, WorldEnvironment (its time, its record, its configuration,
// the references, the counts the devices keep), and a node's machine, Machine (its power, the lives of its process,
// the work that waits while it is stopped). A node's devices, its storage (fake_storage.h) and its compute side
// (fake_compute.h), use these and nothing above them; the world (world.h) is made of them.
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

#include "base/core.h"
#include "base/device.h"
#include "protocol/device/client_roles.h"
#include "protocol/node/node.h"
#include "protocol/request_steps.h"
#include "simulator/fake_model.h"
#include "simulator/rng.h"
#include "simulator/scheduler.h"

namespace simulator {

using CheckpointKey = std::tuple<uint32_t, int, int32_t>;	// request, shard, step

struct WorldConfig {
	int allreduces = 2;			// all-reduces a step (the real model: 6 a layer, model/stage_plan.h)
	double step_ms = 260;		// a decode step on a shard (224 shards of nodes equivalent to a Duo 256M: 3.68 s a token over 14 stages)
	size_t hidden_bytes = 32768;	// what a stage hands on, per token
	size_t partial_bytes = 8192;	// a partial sum, per token (the real model's: 8192; a mix's projection 1040; at 16
					// shards a stage, the mixer's input 512 and the FFN's 1536)
	size_t own_bytes = 0;		// ... of it, the node's own, which the sum takes as it is (the real model's: the mixer's
					// input all of it, the FFN's 512 of 1536; Node::partial_out)
	int vocab = 248320;
	size_t head_in_bytes = 8192;	// the head's input, which the last stage hands every other stage (the real model's:
					// its last position mixed and normed, n_embd floats)
	double head_ms = 12;		// a shard's rows of the head on it, on a node of another stage (the real model's at 224
					// shards: 2.3 MiB of rows, about a twentieth of what a decode step reads)
	double mem_gbs = 0.5;		// the device's memory bandwidth, GB/s (bytes a ns): a snapshot of a request's
					// state takes twice its bytes at it, as the runtime charges one (Runner::outside;
					// the compute nodes' spec, as src/emulator/devices.py has it; tests/test_padding.py
					// checks it). A restore is not charged
	double cb_ms = 1;		// a compute side's answer reaches the protocol up to this long after it is
					// made, at random (the runtime posts it to the node's loop)
	bool warm = true;		// the run starts with every node's home shard already read
	bool blind = false;		// broken clients, to check the checks (Client::simulation.blind)
	bool hold = false;		// a broken compute side, to check the checks: a step waiting at an all-reduce
					// keeps the node from the other requests' steps (no yielding)
	// a node's process memory, MiB: the compute side at a step of T tokens
	// (mem_base + mem_tok_kb x T), each request's graph and state (state_kb a token of it), the
	// values the protocol keeps. Over mem_mb (0: not watched) the node is out of memory: it goes off
	double mem_mb = 0, mem_base = 168, mem_tok_kb = 224, graph_mb = 1, state_kb = 6;
	// a state's bytes, as a snapshot or a checkpoint carries it (docs/compute.md): state_mb, and an
	// attention layer's cache, state_attn_mb at state_pos positions, in proportion to the positions
	// used (every shard taken to have one: the larger of the two sizes). tiny: 16 bytes
	double state_mb = 0.4, state_attn_mb = 2.6, state_pos = 2048;
	bool tiny = false;
	double forgotten_answer = 0;		// a step forgotten (or its state replaced, or the shard loaded again)
					// still calls back, at random, a little later, with what it had: its data
					// changed, so that a protocol that took it would go wrong
	base::StorageSpec storage = { 20, 0 };	// a node's storage: each write or read of a checkpoint its latency, then
					// its bytes at its rate (the device's 20 MB/s); neither: at once, and none
					// lost with the process
	double load_ms = 15000;		// a shard loaded from storage
	double fetch_ms = 12000;	// a shard fetched alone over a node's link (its weights: the tables are not
					// fetched, runtime/node/rows.h), and read as it comes: read when the fetch ends
	// a step's rows of the tables a token (model/tables.h): of the token embeddings and of the PLE table, how many
	// and the bytes of each (the model's), which a node of stage 0 that does not hold the tables asks for
	int rows_embd = 1, rows_ple = 16;
	double row_embd_bytes = 2176, row_ple_bytes = 72;
	// The device's one core (base/core.h, Machine::core), what its protocol's and kernel's network work takes, us of the
	// device: a message the protocol takes in, a datagram it sends, a second of the node's life (its ticks). The
	// duo256m's: src/emulator/devices.py's HOST_CORE_US x HOST_REF_GHZ / 0.25 GHz (tests/test_padding.py checks it); all 0:
	// none charged
	double core_in_us = 59.046576, core_out_us = 25.901472, core_per_s_us = 6585.12;
};

enum class Power { up, stopped, off };

struct Reference {			// a request computed in one place
	std::vector<int32_t> prompt;
	int n_gen = 0;
	protocol::RequestSteps steps;
	std::vector<int32_t> tokens;
	std::vector<std::vector<uint64_t>> state;	// by step, by shard: the state's hash after it
	int32_t last() const { return steps.M() + n_gen - 2; }
};

// What watches the world as it runs (the judge, simulator/judge/judge.h): told of a recomputation, of an assignment a
// node takes in, of each step a node's compute side makes, and every second. The world reads nothing of it: with one
// or without, the run is the same.
struct Watcher {
	// a client is about to recompute a request because of those shards: the run's k-th recomputation
	virtual void recomputing(const protocol::Client &c, const std::vector<int> &shards, int k) = 0;
	// a node is about to take in an assignment (nullptr: a message passed on that is none), then (assigned) it took
	// one, from node `by`, that moved it off shard was_on
	virtual void assigning(int node, const protocol::Msg *assign) = 0;
	virtual void assigned(int node, int was_on, int by) = 0;
	// node's compute side, on shard `shard`, made the state of request req_id after step `step`
	virtual void made(int node, int shard, uint32_t req_id, int32_t step) = 0;
	virtual void second() = 0;

protected:
	~Watcher() = default;
};

// What every part of the world reads, and the counts the devices keep, each naming its writer: the scheduler's time; the run's record (every event handled mixed into the hash, the lines logged); the
// run's configuration; the requests as computed in one place; and what follows from the configuration alone.
struct Machine;

struct WorldEnvironment : Scheduler {
	protocol::Layout lay;
	protocol::Link link;		// a node's (the network's rate)
	protocol::Settings set;
	WorldConfig host;
	uint64_t seed;
	std::vector<double> slow;		// by node: its compute this many times slower (empty: none)
	base::CoreCosts core_cost;		// a node's core's, ns (WorldConfig::core_in_us and the rest)
	std::map<uint32_t, Reference> refs;	// by request (the world's, as a client of it is added)
	uint64_t serial = 0;			// numbers the compute sides' steps, stretches and loads
	Watcher *watcher = nullptr;	// what watches the run (none: nothing is told)
	bool frozen = false;	// a counterfactual: no more faults, no more recomputations, no shard load
				// ends (the nodes stay on their shards as the judge's frozen run has them); the world's
	// the record: the lines logged, each mixed into the hash
	bool verbose = false;
	uint64_t hash = 1469598103934665603ULL;	// of every event handled (FNV-1a)
	std::vector<std::string> wrong;		// lines logged as WRONG
	std::map<std::string, int> counts;	// by what the protocols and clients logged (shown, not checked)
	void log(const std::string &line);	// a protocol's or client's line, or the simulation's event
	// after each event of a node's process, its node and device taken in (Machine::to_protocol): the world checks them
	// (World::after_event)
	virtual void after_event(Machine &) {}
	virtual ~WorldEnvironment() = default;
	void note(const std::string &line) const;	// the simulation's judging: not an event (not in the hash)
	void mix(uint64_t x);
	// the compute sides': steps whose rows of the tables came from another node, and those whose rows none gave
	// (FakeCompute::rows_ns); answers of work forgotten (WorldConfig::forgotten_answer); when a step or a shard load last ended
	uint64_t rows_remote = 0, rows_none = 0, forgotten_answers = 0, last_work = 0;
	// the storages': checkpoints refused (too much waiting), their time reading back, incarnations learnt
	uint64_t checkpoints_refused = 0, read_back_ns = 0, incarnations_learnt = 0;

	WorldEnvironment(const protocol::Layout &l, const protocol::Link &k, const protocol::Settings &s, const WorldConfig &h, uint64_t seed);
	int regular() const { return lay.P < 2 ? 0 : host.allreduces; }	// a step's all-reduces before the head's
	int n_allreduces(int shard, bool final) const;	// a step's all-reduces on that shard, the head's included
	double stretch_ns(int T) const;			// a stretch of compute of a step of T tokens (on a node not made slower)
	size_t state_bytes(int32_t n_past) const;	// a state's size (WorldConfig::state_mb)
	size_t checkpoint_most() const;			// ... the largest (of state_pos positions)
	Reference reference(uint32_t req_id, const std::vector<int32_t> &prompt, int n_gen) const;
};

// A node's machine and the lives of its process: what the world's faults change (power), what its process holds that
// a restart loses, and the one way its devices hand it work later: for the life it is in, waiting while it is stopped.
// Its process holds its node and the clients its device holds (ClientRoles), at endpoint Layout::client_of(id): they
// share its core, its link and its power.
struct Machine {
	WorldEnvironment &w;
	const int id;
	std::unique_ptr<protocol::NodeIo> io;
	std::unique_ptr<protocol::Node> protocol;
	std::unique_ptr<protocol::NodeNetwork> client_io;	// its clients' way out
	std::unique_ptr<protocol::ClientRoles> roles;
	Power power = Power::up;
	uint32_t incarnation = 0;	// 0: not started yet
	uint64_t life = 0;		// bumped at power off and at start: what was scheduled for the old life does nothing
	uint64_t t_ready = 0;		// when it last became ready
	std::deque<std::pair<int, protocol::Msg>> held;	// came while stopped, with the endpoint it came to (its node's, or
							// its clients')
	std::vector<std::function<void()>> on_resume;	// compute that waited while stopped
	uint64_t moves = 0, refused = 0;	// of its protocols before this one
	// the requesters whose address its process knows: a datagram from one came to it directly, or a message
	// from one that a node which knew it passed on (the address goes with it: relayed_from), the runtime's
	// Endpoint learns a requester's address so, and only so (runtime/endpoint.h); forgotten when it restarts
	std::set<int> requesters_known;
	Rng cb;				// its compute side's draws (WorldConfig::cb_ms, WorldConfig::forgotten_answer)
	// Its device's one core (base/core.h): the high work its protocol and its kernel's network work are charged
	// (WorldEnvironment::core_cost), which its compute waits behind (FakeCompute); each event of its protocol (a message, a
	// tick, a wake, an answer of its compute side or its storage) begins once the high work before it is done, in the order
	// they came (to_protocol)
	base::CoreTimeline core;
	std::deque<std::function<void()>> for_core;	// the events waiting for the core, in order
	bool core_drain = false;			// ... their turn scheduled
	uint64_t ticked = 0;				// when its protocol was last ticked (core_cost.per_s)

	Machine(WorldEnvironment &w, int id);
	void later_for(uint64_t dt, std::function<void()> fn);	// waits while the node is stopped
	void answer(std::function<void(protocol::Node &)> fn);	// a compute side's answer, a little later
	// an event of its protocol: now, if the core is free and none waits before it; else in its turn
	bool core_free() const { return for_core.empty() && core.free_at() <= w.now && power == Power::up; }
	void to_protocol(std::function<void()> fn);
	void drain_core();				// the events waiting, in turn (again when it runs once more: World::resume)
	uint64_t charge(uint64_t ns) { return core.high(w.now, ns); }	// high work from now: when it is done
	// n datagrams sent, each core_cost.out: when the first has left (they go to the network then: World::FakeNodeIo)
	uint64_t sends(size_t n);
	void core_anew();				// a new life, or none: the core idle, nothing waiting
};

}	// namespace simulator
