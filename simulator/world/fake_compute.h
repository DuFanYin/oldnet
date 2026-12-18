// A node's compute side (fake_compute.cpp says how it computes): one CPU, a step of each request at a time, the
// requests in turn. It does what the protocol's ComputeSide asks (protocol/io.h, through the world's FakeNodeIo), on the
// node's machine (world_environment.h) and its storage (fake_storage.h), and answers the protocol through the machine.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "simulator/world/fake_network.h"
#include "simulator/world/fake_storage.h"
#include "simulator/world/world_environment.h"

namespace simulator {

// what a compute side holds: the judge reads it (as facts), the compute side alone writes it
struct FakeComputeData {
	struct FakeState {
		int32_t n_past = 0;
		uint64_t hash = 0;
	};
	struct FakeStep {			// a step being computed, or the head's rows of a request (head)
		protocol::StepJob job;
		bool head = false;	// the head's rows of the last stage's input (ComputeSide::head): job.hidden, job.T = 1
		uint64_t no = 0;
		int allreduces_done = 0;	// the all-reduces passed
		uint32_t allreduce = 0;	// the one it waits at (HEAD_ALLREDUCE: the head's)
		size_t own = 0;		// the own bytes of its partial sum at the all-reduce it waits at
		uint64_t acc = 0;	// the step so far
		bool ready = false;	// wants the CPU
		bool waiting = false;	// at an all-reduce
		bool begun = false;
		bool cut = false;	// its stretch cut short by a step to go first: left ns of it to compute
		uint64_t left = 0;
		int32_t token = protocol::NO_TOKEN;
	};
	int shard = -1;
	uint32_t load_epoch = 0;
	std::map<uint32_t, FakeState> states;
	std::map<uint32_t, FakeStep> steps;
	std::map<uint32_t, FakeStep> heads;		// the head's rows being computed, by request (they take the CPU as steps do)
	bool busy = false, loading = false;
	bool ok = false;			// its shard loaded: it computes on its shard (the judge's fact)
	uint64_t stretch = 0, load_no = 0;	// stale timers do nothing
	uint32_t running = 0;			// busy: the request whose stretch is computed, and its step
	uint64_t running_no = 0;
	// ... the piece of it computed now: from when, how much (ns of the core to itself), and when it ends, the high work
	// charged to the machine's core so far having had the core first (Machine::core; looked at again then)
	uint64_t piece_start = 0, piece_dt = 0, piece_end = 0;
};

class FakeCompute : public FakeComputeData {
public:
	FakeCompute(WorldEnvironment &w, Machine &m, FakeStorage &store, FakeNetwork &net, const EndpointProcesses &hosts)
		: w(w), m(m), store(store), net(net), hosts(hosts)
	{
	}
	// what the protocol asks (protocol/io.h, ComputeSide). load: from >= 0, the node whose storage the shard is fetched
	// from, its machine and storage
	void compute(protocol::StepJob &&j);
	void head(uint32_t req_id, int32_t step, std::vector<char> &&input);
	void allreduce_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, protocol::AllreduceInput &&in);
	void forget(uint32_t req_id);
	void snapshot(uint32_t req_id, uint32_t state_version);
	void restore(uint32_t req_id, uint32_t state_version, int32_t n_past, std::vector<char> &&blob);
	void load(int shard, int from, uint32_t load_epoch, const Machine *src, const FakeStorage *src_store);
	// the world's two writes: the process goes or starts (what it held is gone), the corrupt fault (its states
	// changed: the checks must say so)
	void reset() { static_cast<FakeComputeData &>(*this) = FakeComputeData{}; }
	void corrupt();

private:
	WorldEnvironment &w;
	Machine &m;
	FakeStorage &store;
	FakeNetwork &net;
	const EndpointProcesses &hosts;

	// allreduce_in's three cases (AllreduceInput::Kind)
	void add(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials);
	void sum_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum);
	void add_slice(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, uint32_t slice,
		       std::vector<std::vector<char>> &&slices);
	// the step of req_id waiting at this all-reduce, of that state and step (nullptr: none)
	FakeStep *waiting_at(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce);
	void schedule();
	void stretch_done(uint32_t req_id, uint64_t step_no, uint64_t stretch_no);	// a stretch of a step computed
	void head_done(uint32_t req_id);
	void finish(uint32_t req_id);
	void late_callback(const FakeStep &r);	// WorldConfig::forgotten_answer
	// a step's rows of T tokens to this node on stage g, from the first node in its order (rows_order) that holds the
	// tables g reads, runs and talks with it both ways: a question and its answer a table (both: the simulation's
	// stage 0 reads both), over the links with nothing else on them (Layout::holds_tables, runtime/node/rows.h); none
	// such: nothing
	std::optional<uint64_t> rows_ns(int g, int T) const;
	std::vector<char> state_blob(int shard, const FakeState &st) const;
};

}	// namespace simulator
