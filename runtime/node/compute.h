// A node's compute side (the protocol's ComputeSide) on the model: its shard (shard.h), the requests' KV caches and
// their steps. Each request has a thread of its own that does what the protocol asks in order; the node's CPU (its
// Runner) is held by one at a time (CpuTurns). A step gives the CPU up at each all-reduce while it waits for the
// stage's partial sums (allreduce_in), and between two ops when one to go first waits for it, so requests never wait
// on each other in a circle. At the last stage a step gives the head's input to the protocol (hidden_out) and computes
// the shard's rows of the head. forget, restore and load leave what was asked before them: a step under way stops at
// its next all-reduce.
#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "model/run/cpu_backend.h"
#include "model/kv_cache.h"
#include "model/run/runner.h"
#include "protocol/node/node.h"
#include "runtime/device.h"
#include "runtime/log.h"
#include "runtime/loop.h"
#include "runtime/node/shard.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/run_plan.h"

namespace runtime {

struct RealCompute : protocol::ComputeSide {
	RealCompute(const RunPlan &p, int id, Loop &loop, HostDevice &dev, DiskStorage &disk);
	// Its answers go to node (in the device's turns of its core) from now on: given once the node is made, before it
	// starts (its first ask, a load, comes as it starts)
	void start(protocol::Node &node);
	~RealCompute() override;

	void compute(protocol::StepJob &&j) override;
	void head(uint32_t request_id, int32_t step, std::vector<char> &&input) override;
	void allreduce_in(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, protocol::AllreduceInput &&in) override;
	void forget(uint32_t request_id) override;
	void snapshot(uint32_t request_id, uint32_t kv_cache_version) override;
	void restore(uint32_t request_id, uint32_t kv_cache_version, int32_t n_past, std::vector<char> &&blob) override;
	void load(int shard, uint32_t load_epoch_) override;
	uint64_t shard_bytes(int shard) const override;	// its stage's (the budget's: the most of its ranks)
	const std::vector<protocol::AllreduceBytes> &allreduce_bytes(int g) const override;	// the slot's
	protocol::AllreduceBytes handoff_bytes(int g) const override;
	int rows_history(int g) const override;	// the slot's: the PLE table's n-grams', on a stage that reads it

	// where a step's time goes, the steps done to their end: decode steps (one token) and prompt
	// steps (more), computing (the weights read and the rest of the CPU), waiting at the all-reduces for
	// the stage's partial sums (its own sent too), and, the sum in, waiting for the CPU while another
	// request's step holds it; the time between steps is the rest. Then the step's own counts as the Runner
	// gives them (model/run/runner.h, STEP_TIMES_COUNTED: late_ns and storage_wait_ns of compute_ns, gave's waits in cpu_ns).
#define STEP_COUNTS(X) X(steps) X(tokens) X(compute_ns) X(allreduce_ns) X(cpu_ns) STEP_TIMES_COUNTED(X)
	struct StepCounts {	// each named once, in STEP_COUNTS; each() gives every one with its name
#define X(n) std::atomic<uint64_t> n{ 0 };
		STEP_COUNTS(X)
#undef X
		template <class F> void each(F &&f) const
		{
#define X(n) f(#n, n.load());
			STEP_COUNTS(X)
#undef X
		}
	} times[2];
	// their counts line (runtime/log.h): the decode steps' (decode_), the prompt's (prompt_), and the graphs the
	// shard's Runner keeps, since the shard was loaded (graphs_, model/run/graph_cache.h)
	std::string counts_line() const;
	size_t graphs_kept_bytes() const	// the graphs the Runner keeps, as the last step or forget left them
	{
		std::lock_guard<std::mutex> l(graphs_mu);
		return graphs.bytes;
	}
	const Budget &budget() const { return slot.budget; }	// a node's memory in the plan's layout
	// for the storage: the rows of stage g's tables a node that holds them gives (ShardSlot::read_rows)
	bool read_rows(int g, int T, const std::vector<int32_t> &tokens, std::vector<char> &out, uint64_t &rows) const
	{
		return slot.read_rows(g, T, tokens, out, rows);
	}

private:
	mutable std::mutex graphs_mu;
	model::GraphStats graphs;		// the Runner's, as the last step or forget left them
	void note_graphs();		// with the CPU held
	struct ComputeOp {
		enum class Kind { step, snapshot, restore, forget } kind = Kind::step;
		ComputeOp() = default;
		explicit ComputeOp(Kind k) : kind(k) {}
		uint64_t no = 0;
		protocol::StepJob job;
		uint32_t kv_cache_version = 0;
		int32_t n_past = 0;
		std::vector<char> blob;
	};
	// a request's thread and what it shares with the loop's
	struct RequestThread {
		uint32_t id = 0;
		std::mutex mu;
		std::condition_variable cv;
		std::deque<ComputeOp> ops;
		uint64_t cut = 0;		// what was asked before this is left
		bool waiting = false;		// a step waits at this all-reduce for its sum
		uint32_t w_kv_cache_version = 0, w_allreduce = 0;
		int32_t w_step = 0;
		std::optional<protocol::AllreduceInput> given;	// the sum or the partial sums: the wait ends
		std::optional<protocol::AllreduceInput> slice;	// a slice of the partial sums to add meanwhile (the step waits on)
		std::atomic<bool> finished{ false };
		std::thread th;
		std::unique_ptr<model::KvCache> kv_cache;	// its thread's
		uint64_t claim = 0;		// on the CPU (CpuTurns) for what its thread does now
		std::unique_ptr<model::CpuBackend> be;	// its steps', with threads 1 (CpuTurn); its thread's
	};

	const RunPlan &plan;
	const int id;
	Loop &loop;
	HostDevice &dev;
	protocol::Node *node = nullptr;	// start's
	DiskStorage &disk;
	// the loop's thread
	std::map<uint32_t, std::shared_ptr<RequestThread>> requests;
	std::vector<std::shared_ptr<RequestThread>> dying;
	uint64_t op_no = 0;
	model::CpuBackend backend;
	CpuTurns cpu;
	ShardSlot slot;				// held with the CPU

	std::shared_ptr<RequestThread> request_of(uint32_t c);
	void push(RequestThread &c, ComputeOp &&op, bool cut);
	void reap();
	void run(std::shared_ptr<RequestThread> c);
	void step(RequestThread &c, ComputeOp &op);
	// where one step's time went (times counts it)
	struct StepTimeBreakdown {
		uint64_t start = 0;		// computing begun
		uint64_t waited = 0;		// at the all-reduces, the CPU taken again after them included
		uint64_t cpu_waited = 0;	// ... of it, for the CPU
		model::StepTimes step;			// the Runner's (its STEP_TIMES_COUNTED counted as they are)
	};
	bool take_input(const RequestThread &c, const protocol::StepJob &j, uint32_t load_epoch_, model::StepInput &in);
	bool compute_step(RequestThread &c, uint64_t no, const protocol::StepJob &j, uint32_t load_epoch_, model::StepInput &in, protocol::StepResult &d, StepTimeBreakdown &spent);
	void hand_back(const RequestThread &c, const protocol::StepJob &j, uint32_t load_epoch_, protocol::StepResult &&d, const StepTimeBreakdown &spent);
	// what a step waiting at an all-reduce is given: the sum, or the partial sums to add (added: the bytes of each
	// that are added, after its own)
	struct SizedAllreduceInput {
		protocol::AllreduceInput in;
		size_t added = 0;
	};
	bool wait_sum(RequestThread &c, uint64_t no, uint32_t load_epoch_, const protocol::StepJob &j, uint32_t allreduce, std::vector<char> &&partial_,
		      size_t own, size_t added, SizedAllreduceInput &given, uint64_t &cpu_ns);
	std::vector<char> sum_of(const RequestThread &c, uint32_t load_epoch_, const protocol::StepJob &j, uint32_t allreduce, bool head, SizedAllreduceInput &&given);
	std::vector<char> slice_sum(const RequestThread &c, const protocol::StepJob &j, uint32_t allreduce, size_t added, std::vector<std::vector<char>> &&slices);
	template <class... A> void logf(std::format_string<A...> fmt, A &&...a)	// whole, however long (a shard's costs)
	{
		log_own(std::format(fmt, std::forward<A>(a)...));
	}
	// what the compute side tells the protocol: on the loop's thread, in its turn of the device's core (HostDevice)
	template <class F> void later(F f)
	{
		dev.post([this, f = std::move(f)]() mutable { f(*node); });
	}
	// the step could not be done or the KV cache not taken: the protocol is told the KV cache is gone
	void kv_cache_lost(uint32_t load_epoch_, uint32_t request_id, uint32_t kv_cache_version)
	{
		later([load_epoch_, request_id, kv_cache_version](protocol::Node &k) { k.kv_cache_lost(device::device_ns(), load_epoch_, request_id, kv_cache_version); });
	}
	// this shard's rows of the head on its input (n_embd floats), the CPU held: their best token and its logit, 8
	// bytes (the head's partial sum); empty if the input is not of the model's size (logged)
	std::vector<char> head_best(const float *input, size_t floats, uint32_t request_id, int32_t step);
	// the head's rows asked of a node of a stage before the last (head), in the load epoch they were asked in
	struct HeadJob {
		uint32_t request_id = 0;
		int32_t step = 0;
		uint32_t load_epoch = 0;
		std::vector<char> input;
	};
	uint32_t asked_epoch = 0;		// the loop's: the load epoch of the last load asked
	std::mutex head_mu;
	std::condition_variable head_cv;
	std::deque<HeadJob> head_jobs;
	bool head_stop = false;
	std::thread head_th;
	void heads();				// the head's thread
};

}	// namespace runtime
