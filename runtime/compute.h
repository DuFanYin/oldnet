// A node's compute side (the protocol's Compute) on the model (model/): its shard's
// weights, the requests' states, and their steps.
//
// Each request with a state here has a thread of its own that does what the protocol asks of it in
// order: steps, snapshots, restores, and at last forgetting it. The node's CPU (its Runner) is held
// by one of them at a time, taken in turn (first come, first served). A step that reaches an all-reduce
// gives its partial sum to the protocol, gives up the CPU and waits for the sum (sum_in): meanwhile another
// request's step is computed. That is all that keeps several requests from waiting on
// each other in a circle (yielding, the design notes).
//
// forget, restore and load leave what was asked before them: a step under way stops at its next
// all-reduce (its state is given up), and one between its last all-reduce and its end finishes and calls back
// as usual (the protocol drops what is not of its request's state version and load epoch).
//
// A shard load begins once every request's thread is done; the old shard goes first.
// Every shard is read from the plan's one model file; storage_mbs makes a read from storage take as
// long as it would. A shard the storage does not hold is first fetched over the network from the
// node the protocol names (fetch.h): as many bytes as the shard's, as fast as the links and the source
// let them go; a fetch that fails is a read that fails.
#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "model/runner.h"
#include "protocol/node.h"
#include "runtime/endpoint.h"
#include "runtime/loop.h"
#include "runtime/plan.h"
#include "runtime/store.h"

struct RealCompute : Compute {
	RealCompute(const Plan &p, int id, Loop &loop, Endpoint &net, DiskStore &disk);
	~RealCompute() override;
	NodeProtocol *protocol = nullptr;

	void compute(Job &&j) override;
	std::vector<char> sum(uint32_t req_id, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials) override;
	void sum_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum) override;
	void forget(uint32_t req_id) override;
	void snapshot(uint32_t req_id, uint32_t state_version) override;
	void restore(uint32_t req_id, uint32_t state_version, int32_t n_past, std::vector<char> &&blob) override;
	void load(int shard, int from, uint32_t load_epoch_) override;

	// where a step's time goes, the steps done to their end: decode steps (one token) and prompt
	// steps (more), computing (the weights read and the rest of the CPU), waiting at the all-reduces for
	// the stage's partial sums (its own sent too), and, the sum in, waiting for the CPU while another
	// request's step holds it; the time between steps is the rest
	struct StepTimes {
		std::atomic<uint64_t> steps{ 0 }, tokens{ 0 }, compute_ns{ 0 }, allreduce_ns{ 0 }, cpu_ns{ 0 };
		std::atomic<uint64_t> late_ns{ 0 };	// padding slept: woken after the work was due (of compute_ns)
	} times[2];
	std::string times_line() const;

private:
	// the CPU, taken in turn
	struct Cpu {
		std::mutex mu;
		std::condition_variable cv;
		uint64_t next = 0, serving = 0;
		void lock();
		void unlock();
	};
	struct Op {
		enum Kind { STEP, SNAPSHOT, RESTORE, FORGET } kind = STEP;
		Op() = default;
		explicit Op(Kind k) : kind(k) {}
		uint64_t no = 0;
		Job job;
		uint32_t state_version = 0;
		int32_t n_past = 0;
		std::vector<char> blob;
	};
	// a request's thread and what it shares with the loop's
	struct RequestState {
		uint32_t id = 0;
		std::mutex mu;
		std::condition_variable cv;
		std::deque<Op> ops;
		uint64_t cut = 0;		// what was asked before this is left
		bool waiting = false;		// a step waits at this all-reduce for its sum
		uint32_t w_state_version = 0, w_allreduce = 0;
		int32_t w_step = 0;
		bool has_sum = false;
		std::vector<char> sum;
		std::atomic<bool> finished{ false };
		std::thread th;
		std::unique_ptr<State> st;	// its thread's
	};

	const Plan &plan;
	const int id;
	Loop &loop;
	Endpoint &net;
	DiskStore &disk;
	int n_layer = 0;
	int64_t n_vocab = 0;
	// the loop's thread
	std::map<uint32_t, std::shared_ptr<RequestState>> requests;
	std::vector<std::shared_ptr<RequestState>> dying;
	uint64_t op_no = 0;
	Slice slice_main;			// the shard being read or held: its all-reduces (sum)
	std::atomic<uint64_t> load_no{ 0 };
	// held with the CPU
	Cpu cpu;
	ggml_backend_t be = nullptr;
	std::unique_ptr<Model> model;
	std::unique_ptr<Runner> runner;
	Slice slice;
	uint32_t load_epoch = 0;
	std::mutex load_mu;		// one shard load at a time

	std::shared_ptr<RequestState> request_of(uint32_t c);
	void push(RequestState &c, Op &&op, bool cut);
	void reap();
	void run(std::shared_ptr<RequestState> c);
	void step(RequestState &c, Op &op);
	bool wait_sum(RequestState &c, uint64_t no, uint32_t load_epoch_, const Job &j, uint32_t allreduce, std::vector<char> &&partial_,
		      std::vector<char> &sum, uint64_t &cpu_ns);
	void load_shard(int shard, int from, uint32_t load_epoch_, uint64_t no, bool stored,
			std::vector<std::shared_ptr<RequestState>> wait_for);
	bool fetch(int shard, int from, uint64_t no, double bytes, double lazy);
	void load_failed(uint32_t load_epoch_);
	void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
	template <class F> void later(F f) { loop.post([this, f = std::move(f)]() mutable { f(*protocol); }); }
	// the step could not be done or the state not taken: the protocol is told the state is gone
	void lost(uint32_t load_epoch_, uint32_t req_id, uint32_t state_version)
	{
		later([load_epoch_, req_id, state_version](NodeProtocol &k) { k.lost(now_ns(), load_epoch_, req_id, state_version); });
	}
	// a shard's all-reduces of its layers: two a layer; the head's is the next
	static uint32_t head_allreduces(const Slice &p) { return 2 * (uint32_t)(p.last - p.first + 1); }
	Slice slice_of(int shard) const
	{
		return shard_slice(plan.lay.G, plan.lay.P, plan.lay.stage(shard), plan.lay.rank(shard), n_layer, n_vocab);
	}
};
