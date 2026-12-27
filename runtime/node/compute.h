// A node's compute side (the protocol's ComputeSide) on the model: its shard (shard.h), the requests' KV caches and
// their steps. Each request has a thread of its own that does what the protocol asks in order; the node's CPU (its
// Runner) is held by one at a time (CpuTurns). A step gives the CPU up at each all-reduce while it waits for the
// stage's partial sums (give_allreduce_input), and between two ops when one to go first waits for it, so requests never
// wait on each other in a circle. At the last stage a step gives the head's input to the protocol (on_stage_output) and
// computes the shard's rows of the head. A KV cache let go of and a load leave what was asked before them: a step under
// way stops at its next all-reduce.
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

#include "common/line.h"
#include "model/kv_cache.h"
#include "model/run/compute_device.h"
#include "model/run/cpu_backend.h"
#include "model/run/runner.h"
#include "protocol/node/node.h"
#include "runtime/event_gate.h"
#include "runtime/log.h"
#include "runtime/node/allreduce_handoff.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/shard.h"
#include "runtime/node/storage_thread.h"
#include "runtime/run_plan.h"

namespace runtime {

struct RealCompute : protocol::ComputeSide {
	// storage_thread: the node's, where a shard's load waits its turn. make_device: makes what a loaded shard's
	// steps are computed on; none, the host itself
	RealCompute(const RunPlan &p, int id, EventGate &gate, DiskStorage &disk, StorageThread &storage_thread,
		model::MakeComputeDevice make_device = {});
	// Its answers go to node, each an event at the gate, from now on: given once the node is made, before
	// it starts (its first ask, a load, comes as it starts)
	void start(protocol::Node &node);
	~RealCompute() override;

	void compute_step(protocol::StepJob &&job) override;
	void compute_head(const protocol::RunId &run, int32_t step, std::vector<char> &&input) override;
	void give_allreduce_input(uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
		protocol::AllreduceInput &&in) override;
	void drop_kv_cache(uint32_t run_number) override;
	void end_run(uint32_t run_number) override;
	void load_shard(int shard, uint32_t load_epoch_) override;

	// where a step's time goes, the steps done to their end: decode steps (one token) and prompt
	// steps (more), computing (the weights read and the rest of the CPU), waiting at the all-reduces for
	// the stage's partial sums (its own sent too), and, the sum in, waiting for the CPU while another
	// request's step holds it; the time between steps is the rest. Then the step's own counts as the Runner
	// gives them (model/run/runner.h, STEP_TIMES_COUNTED: late_ns and storage_wait_ns of compute_ns, gave's waits
	// in cpu_ns).
#define STEP_COUNTS(X) X(steps) X(tokens) X(compute_ns) X(allreduce_ns) X(cpu_ns) STEP_TIMES_COUNTED(X)
	struct StepCounts {  // each named once, in STEP_COUNTS; each() gives every one with its name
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
	size_t graphs_kept_bytes() const  // the graphs the Runner keeps, as the last step or forget left them
	{
		std::lock_guard<std::mutex> l(graphs_mu);
		return graphs.bytes;
	}
	size_t runs_held() const { return requests.size(); }  // the requests' runs it keeps a KV cache for
	// for the storage: the rows of stage g's tables a node that holds them gives (ShardSlot::read_rows)
	bool read_rows(int stage, int token_count, const std::vector<int32_t> &tokens, std::vector<char> &out,
		uint64_t &rows) const
	{
		return slot.read_rows(stage, token_count, tokens, out, rows);
	}

private:
	mutable std::mutex graphs_mu;
	model::GraphStats graphs;  // the Runner's, as the last step or forget left them
	void note_graphs(const ShardSlot::Held &h);
	struct ComputeOp {
		enum class Kind { step, forget } kind = Kind::step;
		ComputeOp() = default;
		explicit ComputeOp(Kind k)
			: kind(k)
		{
		}
		uint64_t no = 0;
		protocol::StepJob job;
	};
	// a request's run's thread and what it shares with the loop's
	struct RequestThread {
		protocol::RunId id;
		std::mutex mu;
		std::condition_variable cv;
		std::deque<ComputeOp> ops;
		uint64_t cut = 0;                         // what was asked before this is left
		AllreduceHandoff handoff{ mu, cv, cut };  // a step's wait at an all-reduce
		std::atomic<bool> finished{ false };
		std::thread th;
		std::unique_ptr<model::KvCache> kv_cache;  // its thread's
		uint64_t claim = 0;                        // on the CPU (CpuTurns) for what its thread does now
		std::unique_ptr<model::CpuBackend> be;     // its steps', with threads 1 (CpuTurn); its thread's
	};

	const RunPlan &plan;
	const int id;
	EventGate &gate;
	protocol::Node *node = nullptr;  // start's
	DiskStorage &disk;
	// the loop's thread
	std::map<uint32_t, std::shared_ptr<RequestThread>> requests;  // by run
	std::vector<std::shared_ptr<RequestThread>> dying;
	uint64_t op_no = 0;
	model::CpuBackend backend;
	CpuTurns cpu;
	ShardSlot slot;  // its model with the CPU (ShardSlot::with_cpu)

	std::shared_ptr<RequestThread> request_of(const protocol::RunId &run);
	void push(RequestThread &c, ComputeOp &&op, bool cut);
	void reap();
	void run(std::shared_ptr<RequestThread> c);
	void step(RequestThread &c, ComputeOp &op, ShardSlot::Held &h);
	// where one step's time went (times counts it)
	struct StepTimeBreakdown {
		uint64_t start = 0;       // computing begun
		uint64_t waited = 0;      // at the all-reduces, the CPU taken again after them included
		uint64_t cpu_waited = 0;  // ... of it, for the CPU
		model::StepTimes step;    // the Runner's (its STEP_TIMES_COUNTED counted as they are)
	};
	bool take_input(const RequestThread &c, const protocol::StepJob &job, const ShardSlot::Held &h,
		uint32_t load_epoch_, model::StepInput &in);
	bool compute_step(RequestThread &c, uint64_t number, const protocol::StepJob &job, ShardSlot::Held &h,
		uint32_t load_epoch_, model::StepInput &in, protocol::StepResult &d, StepTimeBreakdown &spent);
	void hand_back(const RequestThread &c, const protocol::StepJob &job, uint32_t load_epoch_,
		protocol::StepResult &&d, const StepTimeBreakdown &spent);
	// What its core is at, said by who holds the CPU as that changes (core, step: the step it computes for, its own
	// node's or the head's rows of another's; -1: none): the node's own events say which step it is at, and not
	// whether it computes or waits for others. Not said: a slice added while its step waits, some tens of us
	void say_core(int32_t step) { log_own(device::Line("core").put("step", step).str()); }
	struct AtCore {  // at that step from here to its end, but where it says otherwise
		RealCompute &rc;
		AtCore(RealCompute &rc_, int32_t step)
			: rc(rc_)
		{
			rc.say_core(step);
		}
		~AtCore() { rc.say_core(-1); }
	};
	bool wait_sum(RequestThread &c, uint64_t number, ShardSlot::Held &h, uint32_t load_epoch_,
		const protocol::StepJob &job, uint32_t allreduce, std::vector<char> &&partial_, size_t added,
		std::vector<char> &sum, uint64_t &cpu_ns);
	std::vector<char> add(const RequestThread &c, const ShardSlot::Held &h, uint32_t load_epoch_,
		const protocol::StepJob &job, uint32_t allreduce, size_t added,
		const std::vector<std::vector<char>> &partial_sums);
	template <class... A>
	void logf(std::format_string<A...> fmt, A &&...a)  // whole, however long (a shard's costs)
	{
		log_own(std::format(fmt, std::forward<A>(a)...));
	}
	// A check failed: what it was given for a step is not what the step takes. An event (wrong: text)
	template <class... A> void wrong(std::format_string<A...> fmt, A &&...a)
	{
		log_own(device::Line("wrong").put("text", std::format(fmt, std::forward<A>(a)...)).str());
	}
	// what the compute side tells the protocol: an event at the gate, on the loop's thread
	template <class F> void later(F f)
	{
		gate.post([this, f = std::move(f)]() mutable { f(*node); });
	}
	// the step could not be done or the KV cache not taken: the protocol is told the KV cache is gone, and an event
	// says so (kv_cache_lost: run, the number of the node's run)
	void kv_cache_lost(uint32_t load_epoch_, uint32_t run_number, uint32_t kv_cache_version)
	{
		log_own(device::Line("kv_cache_lost").put("run", run_number).str());
		later([load_epoch_, run_number, kv_cache_version](protocol::Node &k) {
			k.input(device::device_ns(),
				protocol::ComputeAnswer::kv_cache_lost({ load_epoch_, run_number, kv_cache_version }));
		});
	}
	// this shard's rows of the head on its input (n_embd floats), the CPU held: their best token and its logit, 8
	// bytes (the head's partial sum); empty if the input is not of the model's size (logged)
	std::vector<char> head_best(const ShardSlot::Held &h, const float *input, size_t floats,
		const protocol::RequestId &request, int32_t step);
	// the head's rows asked of a node of a stage before the last (compute_head), in the load epoch they were asked
	// in
	struct HeadJob {
		protocol::RunId run;
		int32_t step = 0;
		uint32_t load_epoch = 0;
		std::vector<char> input;
	};
	uint32_t asked_epoch = 0;  // the loop's: the load epoch of the last load asked
	std::mutex head_mu;
	std::condition_variable head_cv;
	std::deque<HeadJob> head_jobs;
	bool head_stop = false;
	std::thread head_th;
	void heads();  // the head's thread
};

}  // namespace runtime
