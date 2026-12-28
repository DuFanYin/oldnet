// A node's compute side (the protocol's ComputeSide) on the model.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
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

// Each request has a thread of its own, which does what the protocol asks of the request, in order. One of them at a
// time holds the node's CPU, and with it the shard (ShardSlot::ShardOnCpu). A step yields the CPU while it waits at an
// all-reduce, and between two ops when a step that goes first waits for it, so requests never wait for each other in a
// circle. The head's rows that other nodes' steps ask for are computed on one more thread.
//
// Dropping a request's KV cache, and loading a shard, leave what was asked before: a step under way stops at its next
// all-reduce.
class RealCompute final : public protocol::ComputeSide {
public:
	// storage_thread: the node's, where a load waits its turn. make_device: makes what a loaded shard's steps are
	// computed on. None: the host.
	RealCompute(const RunPlan &plan, int id, InputGate &gate, DiskStorage &storage, StorageThread &storage_thread,
		model::MakeComputeDevice make_device = {});
	// Every request's thread ends, its KV cache dropped. What they still answer is not run.
	~RealCompute() override;

	// Its answers go to this node from now on, each an input at the gate. Called before the node starts.
	void start(protocol::Node &node);

	void compute_step(protocol::StepJob &&job) override;
	void compute_head(const protocol::RunId &run, int32_t step, std::vector<char> &&input) override;
	void give_allreduce_input(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
		protocol::AllreduceInput &&input) override;
	void drop_kv_cache(uint32_t run_number) override;
	void end_run(uint32_t run_number) override;
	void load_shard(int shard, uint32_t load_epoch) override;

	const ShardSlot &shard_slot() const { return slot_; }
	size_t count_kv_caches() const { return requests_.size(); }  // the runs that it keeps a KV cache for
	size_t graphs_kept_bytes() const;                            // as the last step or drop left them
	// The counts line (runtime/log.h): the decode steps' times (decode_), the prompt's (prompt_), and the graphs
	// that the shard's Runner keeps, since the shard was loaded (graphs_, model/run/graph_cache.h).
	std::string counts_line() const;

private:
	// What a request's thread does: a step, or, with none, it drops the KV cache and ends.
	struct ComputeOp {
		uint64_t number = 0;
		std::optional<protocol::StepJob> job;
	};
	struct RequestThread {
		protocol::RunId run;
		std::mutex mutex;
		std::condition_variable changed;
		std::deque<ComputeOp> ops;
		uint64_t first_wanted_op = 0;  // the ops before this one are left
		AllreduceWait allreduce_wait{ mutex, changed, first_wanted_op };
		std::atomic<bool> is_finished{ false };
		std::thread thread;
		// the thread's own
		std::unique_ptr<model::KvCache> kv_cache;
		ggml_backend_t backend = nullptr;  // its steps', if they may yield the CPU mid-graph (CpuTurn)
	};
	// A step under way, on its request's thread, with the CPU held.
	struct Step {
		RequestThread &request;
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

	// Where a step's time goes, by the steps done to their end. The time between steps is the rest.
	// - compute_ns: computing, on a small device its waits for its memory and its storage too.
	// - allreduce_ns: waiting for the others at all-reduces.
	// - cpu_ns: waiting for the CPU while another request's step holds it.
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
	std::shared_ptr<RequestThread> request_of(const protocol::RunId &run);
	void push(RequestThread &request, std::optional<protocol::StepJob> &&job);
	void end_requests();  // each drops its KV cache and ends
	void join_finished();

	// ---- a request's thread
	void run(RequestThread &request);
	static ComputeOp take_op(RequestThread &request);
	void do_step(Step &&step);
	std::optional<model::StepInput> take_input(const Step &step);
	std::optional<int32_t> choose_token(Step &step, const std::vector<float> &head_input);
	std::optional<std::vector<char>> wait_for_sum(
		Step &step, uint32_t allreduce, std::vector<char> &&partial_sum, size_t added_bytes);
	std::vector<char> add_partial_sums(const Step &step, uint32_t allreduce, size_t added_bytes,
		const std::vector<std::vector<char>> &partial_sums);
	void lose_kv_cache(const Step &step);
	void count_step(const Step &step, const model::StepTimes &times);

	// ---- the head's thread
	void compute_heads();

	// ---- whoever holds the CPU
	std::vector<char> best_of_head(const ShardSlot::ShardOnCpu &shard, const float *input, size_t floats,
		const protocol::RequestId &request, int32_t step);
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
	std::map<uint32_t, std::shared_ptr<RequestThread>> requests_;  // by run
	std::vector<std::shared_ptr<RequestThread>> ending_;           // their threads not joined yet
	uint64_t op_count_ = 0;
	uint32_t asked_load_epoch_ = 0;  // of the last load asked for

	model::CpuBackend backend_;
	CpuTurns cpu_;
	ShardSlot slot_;

	std::mutex head_mutex_;  // head_jobs_, is_stopping_
	std::condition_variable head_changed_;
	std::deque<HeadJob> head_jobs_;
	bool is_stopping_ = false;
	std::thread head_thread_;

	StepCounts decode_counts_, prompt_counts_;
	mutable std::mutex graphs_mutex_;
	model::GraphStats graphs_;
};

}  // namespace runtime
