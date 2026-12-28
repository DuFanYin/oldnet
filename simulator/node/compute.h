// A node's made-up compute side (protocol/io/compute.h, ComputeSide). It has one CPU, and at most one step of each run
// is under way; the runs take turns. It uses the time of the node's device (device.h) and its storage (storage.h), and
// answers the protocol through the device.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/base/reduce.h"
#include "protocol/io/compute.h"
#include "simulator/node/storage.h"

namespace simulator {

// The times of the steps, for --account. For each step of a request and each stage, they are those of the node whose
// step ended last: when its protocol asked for the step, when the step ended, how long it waited for the handoff of the
// stage before, and how long and how often it waited at its other all-reduces, the head's included.
struct SimulatedStepTimes {
	struct StageStepTimes {
		uint64_t started_at = 0, ended_at = 0, handoff_wait_ns = 0, allreduce_wait_ns = 0;
		int allreduce_wait_count = 0, node = -1;
	};
	std::map<std::pair<uint32_t, int32_t>, std::vector<StageStepTimes>>
		steps;  // by request and step; then by stage
};

// What a compute side holds. The oracle reads it; only the compute side writes it.
struct FakeComputeState {
	struct FakeKvCache {
		int32_t position_count = 0;
		uint64_t hash = 0;
		protocol::RequestId request;
	};
	// A step under way, or a head job: this shard's head rows for another node.
	struct FakeStep {
		protocol::StepJob job;
		bool is_head_job = false;  // job.hidden_state is the head's input, job.token_count is 1
		uint64_t number = 0;
		int allreduces_done = 0;  // of the stage's own
		// The one it waits at. It may be head_allreduce, or handoff_allreduce, the handoff of the stage before.
		uint32_t allreduce = 0;
		size_t own_bytes = 0;     // how many bytes of its partial sum there are own
		uint64_t hash = 0;        // of the step so far
		bool is_ready = false;    // it wants the CPU
		bool is_waiting = false;  // at an all-reduce
		bool is_reading_rows = false;
		bool has_begun = false;
		// What is computed next. head_rows: the last stage's layers are done and the head's input is given.
		// handoff_partial_sum: the stage's output is produced and given.
		enum class Part { layers, handoff_partial_sum, head_rows };
		Part part = Part::layers;
		std::optional<uint64_t> remaining_ns;  // what is left of its stretch, if that was interrupted
		int32_t token = protocol::no_token;
		uint64_t waiting_since = 0;  // when it last began to wait at an all-reduce
		SimulatedStepTimes::StageStepTimes times;
	};
	int shard = -1;
	uint32_t load_epoch = 0;
	std::map<uint32_t, FakeKvCache> kv_caches;  // by run, as steps and heads
	std::map<uint32_t, FakeStep> steps;
	std::map<uint32_t, FakeStep> heads;  // the head jobs, which take turns on the CPU with the steps
	bool is_hung = false;                // the `hang` fault: nothing more is computed
	bool is_busy = false, is_loading = false;
	bool is_loaded = false;  // its shard is loaded, so it can compute
	// Whether its storage held the tables its stage reads when the shard was loaded. If so, it reads the rows of
	// its steps itself. If not, the rows come with each step, even if its storage has obtained the tables since.
	bool are_tables_loaded = false;
	uint64_t stretch_number = 0, load_number = 0;  // a timer with an older number does nothing
	uint32_t running_run = 0;                      // while is_busy: the run of the stretch, then its step
	uint64_t running_step_number = 0;
	int32_t running_step = protocol::no_step;        // ... as the request numbers it
	int32_t last_reported_step = protocol::no_step;  // as last written by write_core_event() (no_step: none)
	// The piece of the stretch being computed: when it began, and how long it takes with the core to itself, ns.
	uint64_t running_since = 0, running_ns = 0;
};

class FakeCompute : public FakeComputeState, public protocol::ComputeSide {
public:
	FakeCompute(SimulationEnvironment &env, SimulatedDevice &device, FakeStorage &storage)
		: env_(env),
		  device_(device),
		  storage_(storage)
	{
	}
	// What the protocol asks (protocol/io/compute.h, ComputeSide). load_shard reads at the storage's rate a shard
	// that the storage holds; the protocol pulls a shard into the storage before it asks for it.
	void compute_step(protocol::StepJob &&job) override;
	void compute_head(const protocol::RunId &run, int32_t step, std::vector<char> &&input) override;
	void give_allreduce_input(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
		protocol::AllreduceInput &&input) override;
	void drop_kv_cache(uint32_t run_number) override;
	void end_run(uint32_t run_number) override;
	void load_shard(int shard, uint32_t load_epoch) override;
	// Called by the cluster. reset(): the process goes or starts, and what it held is gone. This ends the `hang`
	// fault too: the new process computes again. corrupt_kv_caches(): the `corrupt` fault, which the checks must
	// report.
	void reset() { static_cast<FakeComputeState &>(*this) = FakeComputeState{}; }
	void corrupt_kv_caches();
	// For the report, over all its processes: the steps whose table rows came from another node, and the answers of
	// dropped steps (PlantedBugs::dropped_step_answer_probability).
	struct Counts {
		uint64_t remote_row_count = 0, dropped_step_answer_count = 0;
		uint64_t step_count = 0;  // steps computed to the end, even if the node no longer took the answer
	};
	Counts counts;

private:
	SimulationEnvironment &env_;
	SimulatedDevice &device_;
	FakeStorage &storage_;
	uint64_t serial_ = 0;  // numbers its steps, stretches and loads, over all its processes

	// ---- the core, which one step or head job has at a time

	void schedule();  // gives the core to the step that goes first, and writes what it is at
	void give_cpu();
	void write_core_event();
	FakeStep *first_ready();  // of those that want the core (nullptr: none)
	FakeStep *computing();    // whose stretch is, or was last, computed (nullptr: it is dropped)
	void begin_stretch(FakeStep &step);
	void interrupt(FakeStep &step);                   // stops its stretch; the rest is computed later
	uint64_t stretch_ns(const FakeStep &step) const;  // its next stretch, with the core to itself
	void end_stretch_at(uint64_t at);
	void stretch_done(uint64_t of_stretch);
	// Calls back once the core has no high-priority work. It is for adding a slice, which takes tens of
	// microseconds. They are not charged, but like a stretch the addition must wait for the work of the protocol
	// and the kernel.
	void when_core_is_free(std::function<void()> &&callback);

	// ---- a step, from its start to its end

	// Why the step may not be asked for now (nullptr: it may)
	const char *refusal(const protocol::StepJob &job) const;
	void check_rows(uint32_t request, const protocol::StepJob &job, bool needs_rows);
	void begin(FakeStep &step);  // checks where its KV cache is, and sets the hash it starts from
	void wait_for_handoff(FakeStep &step);
	// Something the step waited for has come. It wants the CPU once it has its table rows and the all-reduce's sum.
	void make_ready_if_complete(FakeStep &step);
	void go_on(FakeStep &step);  // a stretch of it is done: what comes next
	void give_head_input(FakeStep &step);
	void give_output(FakeStep &step);
	void wait_at_allreduce(FakeStep &step);
	void finish(uint32_t run_number);
	void check_kv_cache(uint32_t request, int32_t step, uint64_t hash);
	void keep_times(uint32_t request, const FakeStep &step);
	void head_done(uint32_t run_number);
	// The best of this shard's head rows, for a head input with this digest.
	protocol::LocalArgmax best_row(uint64_t head_input_digest) const;
	// The digest of the head's input, which a step of the last stage has once its layers are done.
	uint64_t head_input_digest(const FakeStep &step) const;
	FakeStep *find_step(uint32_t run_number, uint64_t step_number);  // nullptr: it is dropped

	// ---- what a step waiting at an all-reduce is given (AllreduceInput::Kind)

	// The run's step, if it waits at this all-reduce with this KV cache. nullptr: none.
	FakeStep *waiting_at(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint32_t allreduce);
	void add(FakeStep *waiting, int32_t step, uint32_t allreduce,
		const std::vector<std::vector<char>> &partial_sums);
	void add_slice(const FakeStep &waiting, uint32_t slice, const std::vector<std::vector<char>> &slices);
	void take_sum(FakeStep &waiting, const std::vector<char> &sum);

	// ---- its answers

	protocol::Ticket ticket_of(const protocol::StepJob &job) const;
	void give_sum(const protocol::Ticket &ticket, uint32_t allreduce, std::vector<char> &&sum);
	// The answers of dropped steps (PlantedBugs::dropped_step_answer_probability).
	void maybe_answer_dropped_step(const FakeStep &step);
	void answer_dropped_step(const protocol::Ticket &ticket, int allreduce, int token_count, bool yields_token,
		uint64_t running_hash);

	// ---- its shard

	void load_done(uint64_t number, int loaded_shard, uint32_t epoch);
	// How long the storage takes to read a step's rows of both tables, one read per row.
	uint64_t rows_read_ns(int token_count) const;
};

}  // namespace simulator
