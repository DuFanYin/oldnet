// A node's made-up compute side (protocol/io/compute.h, ComputeSide). At most one step of each run is under way, and
// the runs take turns on the one core. It records a failed check wherever the protocol breaks the contract of
// ComputeSide.
// A step is one stretch of compute more than it has all-reduces. At each all-reduce it waits for the stage's partial
// sums, and another run's step may have the core meanwhile. A step that takes the handoff of the stage before waits for
// that sum before it computes anything.
#pragma once
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/time.h"
#include "protocol/base/reduce.h"
#include "protocol/io/compute.h"
#include "simulator/node/storage.h"

namespace simulator {

// What a compute side holds. Others only read it.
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
		// At an all-reduce, for its sum.
		struct Wait {
			uint8_t allreduce = 0;  // handoff_allreduce: the handoff of the stage before
			size_t own_bytes = 0;   // how many bytes of its partial sum there are own
		};
		std::optional<Wait> wait;
		uint64_t hash = 0;      // of the step so far
		bool is_ready = false;  // it wants the core
		bool is_reading_rows = false;
		bool has_begun = false;  // never said of a head job
		// What is computed next. head_rows: the last stage's layers are done and the head's input is given.
		// handoff_partial_sum: the stage's output is produced and given.
		enum class Part { layers, handoff_partial_sum, head_rows };
		Part part = Part::layers;
		std::optional<uint64_t> remaining_ns;  // what is left of its stretch, if that was interrupted
		int32_t token = protocol::no_token;
	};
	int shard = -1;
	uint32_t load_epoch = 0;
	std::map<uint32_t, FakeKvCache> kv_caches;  // by run, as steps and heads
	std::map<uint32_t, FakeStep> steps;
	std::map<uint32_t, FakeStep> heads;  // the head jobs
	// A snapshot being loaded for a run's KV cache. The end of a load with another number does nothing.
	struct KvCacheLoad {
		uint64_t number = 0;
		uint64_t storage_job = 0;
	};
	std::map<uint32_t, KvCacheLoad> kv_cache_loads;  // by run
	uint64_t copy_ns_due = 0;         // the core's time for copying KV caches, added to the next stretch
	bool is_saving_snapshot = false;  // a saved state waits for the storage to write it
	bool is_hung = false;             // the `hang` fault: nothing more is computed
	enum class Weights : uint8_t { none, loading, loaded };
	Weights weights = Weights::none;  // of its shard
	uint64_t load_storage_job = 0;    // of the last load asked for
	uint64_t load_number = 0;         // the end of a load with an older number does nothing
	// Whether its storage held its stage's tables when the load began. If so, it reads the rows of its steps
	// itself. If not, the rows come with each step, even if its storage has obtained the tables since.
	bool are_tables_loaded = false;
	// What the core computes of a step, or what is left of it after an interruption.
	struct Stretch {
		uint64_t number = 0;  // a timer with an older number does nothing
		uint32_t run = 0;
		uint64_t step_number = 0;
		int32_t step = protocol::no_step;  // as the request numbers it
		Time since;
		uint64_t duration_ns = 0;  // with the core to itself
	};
	std::optional<Stretch> stretch;                  // nullopt: the core computes nothing
	int32_t last_reported_step = protocol::no_step;  // by write_core_event()
};

class FakeCompute : public FakeComputeState, public protocol::ComputeSide {
public:
	// For the report, over all its processes.
	struct Counts {
		uint64_t remote_row_step_count = 0;  // steps whose table rows came from another node
		uint64_t dropped_step_answer_count = 0;
		// The steps computed to the end, and their tokens: a step of several tokens is the prompt's. The real
		// compute side counts the same.
		uint64_t decode_steps = 0, decode_tokens = 0, prompt_steps = 0, prompt_tokens = 0;
		uint64_t step_count() const { return decode_steps + prompt_steps; }
	};

	FakeCompute(SimulationEnvironment &env, SimulatedDevice &device, FakeStorage &storage)
		: env_(env),
		  device_(device),
		  storage_(storage)
	{
	}
	void compute_step(protocol::StepJob &&job) override;
	void compute_head(const protocol::RunId &run, int32_t step, std::vector<char> &&input) override;
	void give_allreduce_input(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce,
		protocol::AllreduceInput &&input) override;
	void add_slices(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce, int slice,
		std::vector<std::vector<char>> &&slices) override;
	void drop_kv_cache(uint32_t run_number) override;
	void end_run(uint32_t run_number) override;
	void load_shard(int shard, uint32_t load_epoch) override;
	void drop_load() override;
	void save_kv_cache(uint32_t run_number, const protocol::ValueName &snapshot, uint64_t bytes) override;
	void load_kv_cache(
		const protocol::RunId &run, uint32_t kv_cache_version, const protocol::ValueName &snapshot) override;
	// The process goes or starts. This ends the `hang` fault too.
	void reset() { static_cast<FakeComputeState &>(*this) = FakeComputeState{}; }
	void corrupt_kv_caches();  // the `corrupt` fault, which the checks must report

	Counts counts;

private:
	// ---- the core, which one step or head job has at a time

	void schedule();
	void give_cpu();
	void write_core_event();
	FakeStep *find_first_ready();                      // of those that want the core (nullptr: none)
	FakeStep *find_computing(const Stretch &of_step);  // nullptr: the step is dropped
	void begin_stretch(FakeStep &step);
	void interrupt(FakeStep &step);
	uint64_t stretch_ns(const FakeStep &step) const;  // its next stretch, with the core to itself
	void end_stretch_at(Time at);
	void on_stretch_end(uint64_t of_stretch);
	// For adding partial sums, or a slice of each. Like a stretch it waits for the work of the protocol and the
	// kernel. The time of the adding itself is not charged.
	void when_core_is_free(std::function<void()> &&callback);

	// ---- a step, from its start to its end

	// Why the step, or the head rows, may not be asked for now (nullopt: they may).
	std::optional<std::string_view> find_refusal(const protocol::StepJob &job) const;
	std::optional<std::string_view> find_head_refusal(uint32_t run_number) const;
	void wait_for_inputs(FakeStep &step);  // its table rows and the handoff
	void check_rows(const protocol::StepJob &job, bool needs_rows);
	void read_rows(FakeStep &step);
	void begin(FakeStep &step);
	void wait_for_handoff(FakeStep &step);
	void make_ready_if_complete(FakeStep &step);  // it has its table rows and the all-reduce's sum
	void go_on(FakeStep &step);                   // after a stretch of it
	void give_head_input(FakeStep &step);
	void give_output(FakeStep &step);
	void wait_at_allreduce(FakeStep &step);
	void finish(uint32_t run_number);
	void check_kv_cache(uint32_t request, int32_t step, uint64_t hash);
	void finish_head(uint32_t run_number);
	protocol::LocalArgmax best_row(uint64_t head_input_digest) const;  // of this shard's head rows
	uint64_t head_input_digest(const FakeStep &step) const;            // for a step of the last stage
	FakeStep *find_step(uint32_t run_number, uint64_t step_number);    // nullptr: it is dropped

	// ---- what a step waiting at an all-reduce is given (AllreduceInput)

	// nullptr: no step waits there with this KV cache.
	FakeStep *find_waiting(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce);
	void add(
		FakeStep *waiting, int32_t step, uint8_t allreduce, const std::vector<std::vector<char>> &partial_sums);
	// The sum, 8 bytes at least, or why they cannot be added ("": they are none, or not of one size).
	std::expected<std::vector<char>, std::string> sum_of(
		const std::vector<std::vector<char>> &partial_sums, uint8_t allreduce, size_t own_bytes) const;
	std::optional<size_t> own_bytes_at(const protocol::StepJob &job, uint8_t allreduce) const;
	void take_sum(FakeStep &waiting, const std::vector<char> &sum);

	// ---- its answers

	protocol::Ticket ticket_of(const protocol::StepJob &job) const;
	void give_sum(const protocol::Ticket &ticket, uint8_t allreduce, std::vector<char> &&sum);
	// PlantedBugs::dropped_step_answer_probability
	void maybe_answer_dropped_step(const FakeStep &step);
	void answer_dropped_step(const protocol::Ticket &ticket, int allreduce, int token_count, bool yields_token,
		uint64_t running_hash);

	// ---- its shard

	void on_load_end(uint64_t number, int loaded_shard, uint32_t epoch);

	// ---- snapshots of its KV caches

	uint64_t copy_ns(uint64_t bytes) const;  // what copying a KV cache of so many bytes takes of the core
	void on_kv_cache_read(const protocol::RunId &run, const protocol::Ticket &ticket,
		const protocol::ValueName &snapshot, uint64_t number);

	SimulationEnvironment &env_;
	SimulatedDevice &device_;
	FakeStorage &storage_;
	uint64_t serial_ = 0;  // numbers its steps, stretches and loads, over all its processes
};

}  // namespace simulator
