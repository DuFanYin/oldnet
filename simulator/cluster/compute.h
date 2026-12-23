// A node's compute side (compute.cpp says how it computes): one CPU, a step of each request's run (protocol/io.h, RunId)
// at a time, the runs in turn. It does what the protocol's ComputeSide asks (protocol/io.h), on the
// node's machine (machine.h) and its storage (storage.h), and answers the protocol through the machine.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include "simulator/cluster/network.h"
#include "simulator/cluster/storage.h"

namespace simulator {

// what a compute side holds: the oracle reads it (as facts), the compute side alone writes it
struct FakeComputeData {
	struct FakeKvCache {
		int32_t n_past = 0;
		uint64_t hash = 0;
		protocol::RequestId request;
	};
	struct FakeStep {			// a step being computed, or the head's rows of a request (head)
		protocol::StepJob job;
		bool head = false;	// the head's rows of the last stage's input (ComputeSide::head): job.hidden, job.T = 1
		uint8_t copy = 0;	// a KV cache copied, the CPU taken as by the head's rows: 1 its snapshot, 2 its restore
		size_t copy_bytes = 0;
		uint64_t no = 0;
		int allreduces_done = 0;	// the stage's own all-reduces passed
		uint32_t allreduce = 0;	// the one it waits at (head_round: the head's; handoff_round: the stage before's)
		size_t own = 0;		// the own bytes of its partial sum at the all-reduce it waits at
		uint64_t acc = 0;	// the step so far
		bool ready = false;	// wants the CPU
		bool waiting = false;	// at an all-reduce
		bool begun = false;
		bool cut = false;	// its stretch cut short by a step to go first: left ns of it to compute
		uint64_t left = 0;
		int32_t token = protocol::no_token;
		uint64_t asked = 0, wait_from = 0, waited_in = 0, waited = 0;	// World::StepTimes
		int waits = 0;
	};
	int shard = -1;
	uint32_t load_epoch = 0;
	std::map<uint32_t, FakeKvCache> kv_caches;	// by run, as the steps, the head's rows and the copies
	std::map<uint32_t, FakeStep> steps;
	std::map<uint32_t, FakeStep> heads;		// the head's rows being computed (they take the CPU as steps do)
	std::map<uint32_t, FakeStep> copies;		// a KV cache's snapshot or restore (it takes the CPU before its steps)
	// the snapshots copied whose bytes are on their way to the protocol, by the copy's number: the run. The protocol
	// asked for them and has not heard: to it the snapshot is still being made
	std::map<uint64_t, uint32_t> snapshots_coming;
	bool snapshot_coming(uint32_t run_no) const
	{
		for (const auto &[no, run] : snapshots_coming)
			if (run == run_no)
				return true;
		return false;
	}
	bool mute = false;			// the mute fault: a snapshot copied is never given
	bool busy = false, loading = false;
	bool ok = false;			// its shard loaded: it computes on its shard (the oracle's fact)
	uint64_t stretch = 0, load_no = 0;	// stale timers do nothing
	uint32_t running = 0;			// busy: the run whose stretch is computed, and its step
	uint64_t running_no = 0;
	// ... the piece of it computed now: from when, how much (ns of the core to itself), and when it ends, the high work
	// charged to the machine's core so far having had the core first (Machine::core; looked at again then)
	uint64_t piece_start = 0, piece_dt = 0, piece_end = 0;
};

class FakeCompute : public FakeComputeData, public protocol::ComputeSide {
public:
	FakeCompute(World &w, Machine &m, FakeStorage &store) : w(w), m(m), store(store) {}
	// what the protocol asks (protocol/io.h, ComputeSide). load: a shard the storage holds (the protocol pulls one it does
	// not into it first), read in the model's load_ms
	void compute(protocol::StepJob &&j) override;
	void head(const protocol::RunId &run, int32_t step, std::vector<char> &&input) override;
	void allreduce_in(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, protocol::AllreduceInput &&in) override;
	void forget(uint32_t run_no) override;
	void snapshot(const protocol::RunId &run, uint32_t kv_cache_version) override;
	void restore(const protocol::RunId &run, uint32_t kv_cache_version, int32_t n_past, std::vector<char> &&blob) override;
	void load(int shard, uint32_t load_epoch) override;
	uint64_t shard_bytes(int) const override { return (uint64_t)(w.host.model.shard_mb * 1e6); }
	const std::vector<protocol::AllreduceBytes> &allreduce_bytes(int g) const override { return w.allreduce_bytes.at((size_t)g); }
	protocol::AllreduceBytes handoff_bytes(int g) const override { return w.handoff_bytes(g); }
	int rows_history(int g) const override { return w.layout.reads_tables(g) ? w.host.model.rows_history : 0; }
	// the cluster's writes: the process goes or starts (what it held is gone), the corrupt fault (its KV caches
	// changed: the checks must say so), the mute fault (FakeComputeData::mute)
	void reset() { static_cast<FakeComputeData &>(*this) = FakeComputeData{}; }
	void corrupt();

private:
	World &w;
	Machine &m;
	FakeStorage &store;

	// allreduce_in's three cases (AllreduceInput::Kind)
	void add(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials);
	void sum_in(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum);
	void add_slice(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, uint32_t slice,
		       std::vector<std::vector<char>> &&slices);
	// the run's step waiting at this all-reduce, of that KV cache and step (nullptr: none)
	FakeStep *waiting_at(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce);
	void begin(FakeStep &r);	// the step's start: its KV cache's place checked, what it computes from
	void schedule();
	void stretch_done(uint32_t run_no, uint64_t step_no, uint64_t stretch_no);	// a stretch of a step computed
	void head_done(uint32_t run_no);
	void copy(const protocol::RunId &run, uint32_t kv_cache_version, uint8_t kind, size_t bytes);
	void copy_done(uint32_t run_no);
	void finish(uint32_t run_no);
	void late_callback(const FakeStep &r);	// PlantedBugs::forgotten_answer
	// the storage reading a step's rows of T tokens of both tables, a read a row (the runtime's RowReader)
	uint64_t rows_read_ns(int T) const;
	std::vector<char> kv_cache_blob(int shard, const FakeKvCache &st) const;
};

}	// namespace simulator
