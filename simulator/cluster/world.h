// What every part of a run reads: time (the event queue), the layout, the settings, the configuration, the references;
// the run's record (its hash, the lines logged WRONG); the model on the layout; what the parts count for the report.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "protocol/base/layout.h"
#include "device/clock.h"
#include "protocol/io/compute.h"
#include "protocol/io/network.h"
#include "protocol/io/storage.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"
#include "simulator/cluster/config.h"
#include "simulator/cluster/event_queue.h"

namespace simulator {

struct Machine;

struct World {
	EventQueue queue;		// time: the events due
	protocol::Layout layout;
	protocol::Settings set;
	SimulationConfig host;
	uint64_t seed;
	std::vector<double> slow;	// by node: its compute this many times slower (empty: none)
	std::map<uint32_t, Reference> refs;	// by request, numbered from 1 as their requesters were made
	uint32_t request_no(const protocol::RequestId &r) const { return (uint32_t)(r.requester - layout.N) + 1; }	// each asks one
	uint64_t serial = 0;		// numbers the compute sides' steps, stretches and loads
	bool frozen = false;		// a counterfactual: no more faults, no requester starts
	bool verbose = false;
	const device::ThreadCounters *counters = nullptr;	// the protocol's own work is counted with them (none: not counted)

	// the record: every event mixed into the hash (FNV-1a); lines logged WRONG
	uint64_t hash = 1469598103934665603ULL;
	std::vector<std::string> wrong;
	void mix(uint64_t x)
	{
		for (int i = 0; i < 8; i++) {
			hash ^= (x >> (8 * i)) & 0xff;
			hash *= 1099511628211ULL;
		}
	}
	void log(const std::string &line);		// a protocol's, a coordinator's or the simulation's line
	void note(const std::string &line) const;	// the oracle's: no event

	// counted for the report
	uint64_t rows_remote = 0, forgotten_answers = 0, last_work = 0;
	// --account: of each step of each request, by stage, the step that ended last on a node of the stage: when its
	// node's protocol asked it of the compute side and when it ended; of the time between, how long it waited for the
	// stage before's handoff's sum and at its own all-reduces (the head's too), and at how many
	struct StepTimes {
		uint64_t asked = 0, ended = 0, waited_in = 0, waited = 0;
		int waits = 0, node = -1;
	};
	bool account = false;
	std::map<std::pair<uint32_t, int32_t>, std::vector<StepTimes>> step_times;	// by request and step: by stage
	uint64_t checkpoints_refused = 0, read_back_ns = 0, incarnations_learnt = 0, storage_waited_ns = 0;

	// the model on the layout. With several shards a stage, its all-reduces; the handoff: a stage before the last hands
	// its last all-reduce to the next stage, which waits for its sum first
	bool tensor_parallel() const { return layout.P > 1 && (!host.model.stage_allreduces.empty() || host.model.allreduces > 0); }
	bool hands_off(int g) const { return tensor_parallel() && g < layout.G - 1; }
	bool hands_in(int g) const { return g > 0 && hands_off(g - 1); }
	// ... as its nodes and its requesters are given it: by stage, the all-reduces a step waits at and the handoff's, the
	// tokens before a step's its rows are of, a shard's weights
	protocol::ModelShape shape;
	uint32_t group = 0;	// the group's identity, what its datagrams begin with
	int own_allreduces(int g) const { return (int)shape.stages[(size_t)g].allreduces.size(); }
	size_t handed_bytes() const { return tensor_parallel() ? host.model.handed_bytes : host.model.hidden_bytes; }
	int n_allreduces(int shard, bool final) const;		// its own, the head's included
	double stretch_ns(int g, int T) const;			// a stretch of compute of a step of T tokens on stage g
	double slowest_stretch_ns(int T) const;
	bool bulk(const std::vector<char> &datagram) const { return protocol::begins_bulk(datagram, group); }
	size_t kv_cache_bytes(int g, int32_t n_past) const;	// of a shard of stage g
	size_t kv_cache_most(int32_t n_past) const;		// ... of the heaviest stage's
	size_t checkpoint_most() const { return kv_cache_most(set.n_ctx); }	// a KV cache of every position (Settings::n_ctx)

	World(const protocol::Layout &l, const protocol::Settings &s, const SimulationConfig &h, uint64_t seed);
	std::function<void(Machine &)> after_event;	// after each input of a node's process: the cluster checks it (none: nothing)
};

}	// namespace simulator
