// A node's compute side (the protocol's ComputeSide) on the model.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "common/line.h"
#include "model/kv_cache.h"
#include "model/run/compute_device.h"
#include "model/run/cpu_backend.h"
#include "model/run/runner.h"
#include "protocol/node/node.h"
#include "runtime/input_gate.h"
#include "runtime/log.h"
#include "runtime/node/allreduce_wait.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/shard.h"
#include "runtime/node/storage_thread.h"
#include "runtime/run_plan.h"

namespace runtime {

// One thread does what the protocol asks of its run, in order: its steps and its snapshots. It alone makes and drops
// the KV cache, so the next run's is made once the last one's is gone. What other nodes wait for, the head's rows for
// their steps and the slices of a sum, is done on another thread, because a step may be waiting at an all-reduce.
// Whichever computes holds the node's CPU, and with it the shard (ShardSlot::ShardOnCpu); a step yields it while it
// waits at an all-reduce, and between two ops to head rows that go first. Dropping the KV cache and loading a shard
// leave what was asked before: a step under way stops at its next all-reduce, and the read of a snapshot is given up.
class RealCompute final : public protocol::ComputeSide {
public:
	// storage_thread: the node's, where a load waits its turn. make_device: makes what a loaded shard's steps are
	// computed on. None: the host.
	RealCompute(const RunPlan &plan, int id, InputGate &gate, DiskStorage &storage, StorageThread &storage_thread,
		model::MakeComputeDevice make_device = {});
	// Its threads end, the KV cache dropped. What they still answer is not run.
	~RealCompute() override;

	// Its answers go to this node from now on, each an input at the gate. Called before the node starts.
	void start(protocol::Node &node);

	void compute_step(protocol::StepJob &&job) override;
	void compute_head(const protocol::RunId &run, int32_t step, std::vector<char> &&input) override;
	void give_allreduce_input(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce,
		protocol::AllreduceInput &&input) override;
	void add_slices(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint8_t allreduce, int slice,
		std::vector<std::vector<char>> &&slices) override;
	void drop_kv_cache(uint32_t run_number) override;
	void end_run(uint32_t run_number) override;
	void load_shard(int shard, uint32_t load_epoch) override;
	void drop_load() override { slot_.drop_load(); }
	void save_kv_cache(uint32_t run_number, const protocol::ValueName &snapshot, uint64_t bytes) override;
	void load_kv_cache(
		const protocol::RunId &run, uint32_t kv_cache_version, const protocol::ValueName &snapshot) override;

	const ShardSlot &shard_slot() const { return slot_; }
	bool holds_kv_cache() const { return run_number_.has_value(); }  // or is asked to make one
	size_t graphs_kept_bytes() const;                                // as the last step or drop left them
	// The counts line (runtime/log.h): the decode steps' times (decode_), the prompt's (prompt_), and the graphs
	// that the shard's Runner keeps, since the shard was loaded (graphs_, model/run/graph_cache.h).
	std::string counts_line() const;

private:
	struct SnapshotSave {
		protocol::ValueName snapshot;
		uint64_t bytes = 0;  // the size that the protocol reckons with
	};
	struct SnapshotLoad {
		uint32_t run_number = 0, kv_cache_version = 0;
		protocol::ValueName snapshot;
	};
	struct DropKvCache {};
	struct ComputeOp {
		uint64_t number = 0;
		std::variant<protocol::StepJob, SnapshotSave, SnapshotLoad, DropKvCache> work;
	};
	// A step under way, with the CPU held.
	struct Step {
		const uint64_t op_number;
		const protocol::StepJob &job;
		ShardSlot::ShardOnCpu &shard;
		const protocol::Ticket ticket;  // what its answers carry
		uint64_t began_at = 0;
		uint64_t head_wait_ns = 0;  // at the head's all-reduce, which comes after what the Runner does
		uint64_t cpu_wait_ns = 0;   // for the CPU: part of the waits
	};
	class StepExchange;   // a step's all-reduces and its output (compute.cpp)
	class MidGraphYield;  // it yields the CPU between two ops (compute.cpp)
	class CoreEvents;     // says what the node's core is at (compute.cpp)
	struct HeadJob {      // the head's rows for a step of another node
		protocol::RunId run;
		int32_t step = 0;
		uint32_t load_epoch = 0;  // it was asked for in
		std::vector<char> input;
	};
	struct SliceJob {  // a slice of each partial sum of an all-reduce, to add
		protocol::Ticket ticket;
		uint8_t allreduce = 0;
		int slice = 0;
		std::vector<std::vector<char>> slices;
	};
	using JobForOthers = std::variant<HeadJob, SliceJob>;

	// Where a step's time goes, by the steps done to their end. The time between steps is the rest.
	// - compute_ns: computing, on a small device its waits for its memory and its storage too.
	// - allreduce_ns: waiting for the others at all-reduces.
	// - cpu_ns: waiting for the CPU while the head's rows of another node's step have it.
	// Then the counts that the Runner gives (model/run/runner.h, STEP_TIMES_COUNTED).
#define STEP_COUNTS(X) X(steps) X(tokens) X(compute_ns) X(allreduce_ns) X(cpu_ns) STEP_TIMES_COUNTED(X)
	struct StepCounts {
#define X(n) std::atomic<uint64_t> n{ 0 };
		STEP_COUNTS(X)
#undef X
		template <class F> void each(F &&f) const
		{
#define X(n) f(#n, n.load());
			STEP_COUNTS(X)
#undef X
		}
	};

	// ---- the loop's thread
	template <class Work> void push(Work &&work);

	// ---- the ops' thread
	void do_ops();
	std::optional<ComputeOp> take_op();  // nothing: the thread ends
	bool is_left(const ComputeOp &op);
	void finish_drop(uint64_t op_number);
	void do_step(uint64_t op_number, const protocol::StepJob &job, ShardSlot::ShardOnCpu &shard);
	std::optional<model::StepInput> take_input(const Step &step);
	std::optional<int32_t> choose_token(Step &step, const std::vector<float> &head_input);
	std::optional<std::vector<char>> wait_for_sum(
		Step &step, uint8_t allreduce, std::vector<char> &&partial_sum, size_t added_bytes);
	void lose_kv_cache(const Step &step);
	void make_kv_cache(ShardSlot::ShardOnCpu &shard);  // an empty one of the shard's model, if there is none
	// state: what the storage read of the snapshot (nothing: it could not).
	void save_snapshot(const SnapshotSave &save, ShardSlot::ShardOnCpu &shard);
	void load_snapshot(
		const SnapshotLoad &load, const std::optional<std::vector<char>> &state, ShardSlot::ShardOnCpu &shard);
	void count_step(const Step &step, const model::StepTimes &times);

	// ---- the thread of what other nodes wait for
	void do_jobs_for_others();
	void compute_head_rows(const HeadJob &job);
	void add_slices_of(const SliceJob &job);

	// ---- whoever holds the CPU
	std::vector<char> best_of_head(const ShardSlot::ShardOnCpu &shard, std::span<const float> input,
		const protocol::RequestId &request, int32_t step);
	// The sum of the partial sums of an all-reduce, or of a slice of each. added_bytes: of each, how many are
	// added. Empty (logged): they cannot be added.
	std::vector<char> add_partial_sums(const ShardSlot::ShardOnCpu &shard, const protocol::Ticket &ticket,
		uint8_t allreduce, size_t added_bytes, const std::vector<std::vector<char>> &partial_sums);
	void record_graphs(const ShardSlot::ShardOnCpu &shard);

	void answer(protocol::ComputeAnswer &&answer);  // to the protocol: an input at the gate, on the loop's thread
	// An event: what the compute side was given for a step is not what the step takes.
	template <class... A> void log_wrong(std::format_string<A...> format, A &&...args)
	{
		log_own(common::Line("wrong").put("text", std::format(format, std::forward<A>(args)...)).str());
	}

	const RunPlan &plan_;
	const int id_;
	InputGate &gate_;
	DiskStorage &storage_;
	protocol::Node *node_ = nullptr;

	// the loop's
	std::optional<uint32_t> run_number_;  // whose KV cache is here (nullopt: it was dropped, or none was asked for)
	uint64_t op_count_ = 0;
	uint32_t asked_load_epoch_ = 0;  // of the last load asked for

	// what the ops' thread is to do, under ops_mutex_
	std::mutex ops_mutex_;
	std::condition_variable ops_changed_;
	std::deque<ComputeOp> ops_;
	uint64_t first_wanted_op_ = 0;  // the last that drops the KV cache: the ops before it are left
	uint64_t last_drop_done_ = 0;   // the last such op that is done
	bool has_all_ops_ = false;      // no more come
	AllreduceWait allreduce_wait_{ ops_mutex_, ops_changed_, first_wanted_op_ };

	// A saved state waits for the storage: no other is saved until the loop's thread hears that it is written. The
	// plan counts it with what is on its way into the storage (protocol::Snapshots::max_to_storage_bytes).
	std::atomic<bool> is_saving_snapshot_ = false;

	model::CpuBackend backend_;
	std::optional<model::CpuBackend> step_backend_;  // the steps', if they may yield the CPU mid-graph (CpuTurn)
	CpuTurns cpu_;
	ShardSlot slot_;
	std::unique_ptr<model::KvCache> kv_cache_;  // the ops' thread's
	std::thread ops_thread_;

	std::mutex others_mutex_;  // jobs_for_others_, is_stopping_
	std::condition_variable others_changed_;
	std::deque<JobForOthers> jobs_for_others_;
	bool is_stopping_ = false;
	std::thread others_thread_;

	StepCounts decode_counts_, prompt_counts_;
	mutable std::mutex graphs_mutex_;
	model::GraphStats graphs_;
};

}  // namespace runtime
