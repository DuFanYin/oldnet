// A node's compute side (the protocol core's Compute) on the model (model/): its share of the
// model, the conversations' states, and their steps.
//
// Each conversation with a state here has a thread of its own that does what the core asks of it in
// order: steps, snapshots, restores, and at last forgetting it. The node's CPU (its Runner) is held
// by one of them at a time, taken in turn (first come, first served). A step that reaches a sync
// gives its part to the core, gives up the CPU and waits for the sum (sum_in): meanwhile another
// conversation's step is computed. That is all that keeps several conversations from waiting on
// each other in a circle (yielding, the design notes).
//
// forget, restore and load leave what was asked before them: a step under way stops at its next
// sync (its state is given up), and one between its last sync and its end finishes and calls back
// as usual (the core drops what is not of its conversation's generation and epoch).
//
// A share read (load) begins once every conversation's thread is done; the old share goes first.
// Every share is read from the plan's one model file; storage_mbs and netcopy_mbs make a read from
// storage and a copy over the network take as long as they would.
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
#include "swarm/core/core.h"
#include "swarm/runtime/endpoint.h"
#include "swarm/runtime/loop.h"
#include "swarm/runtime/plan.h"
#include "swarm/runtime/store.h"

struct RealCompute : Compute {
	RealCompute(const Plan &p, int id, Loop &loop, Endpoint &net, DiskStore &disk);
	~RealCompute() override;
	Core *core = nullptr;

	void compute(Job &&j) override;
	std::vector<char> sum(uint32_t conv, int32_t step, uint32_t sync, std::vector<std::vector<char>> &&parts) override;
	void sum_in(uint32_t conv, uint32_t gen, int32_t step, uint32_t sync, std::vector<char> &&sum) override;
	void forget(uint32_t conv) override;
	void snapshot(uint32_t conv, uint32_t gen) override;
	void restore(uint32_t conv, uint32_t gen, int32_t n_past, std::vector<char> &&blob) override;
	void load(int seat, int from, uint32_t epoch) override;
	void unstore(int seat) override;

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
		uint32_t gen = 0;
		int32_t n_past = 0;
		std::vector<char> blob;
	};
	// a conversation's thread and what it shares with the loop's
	struct Conv {
		uint32_t id = 0;
		std::mutex mu;
		std::condition_variable cv;
		std::deque<Op> ops;
		uint64_t cut = 0;		// what was asked before this is left
		bool waiting = false;		// a step waits at this sync for its sum
		uint32_t w_gen = 0, w_sync = 0;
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
	int break_sum = 0;		// a broken compute side, to check the checks (SWARM_BREAK_SUM): 1 the
					// parts added in the reverse order (the same sum unless P > 2: a + b
					// is b + a), 2 the sum's first number one unit in the last place up
	// the loop's thread
	std::map<uint32_t, std::shared_ptr<Conv>> convs;
	std::vector<std::shared_ptr<Conv>> dying;
	uint64_t op_no = 0;
	Part part_main;			// the seat being read or held: its syncs (sum)
	std::atomic<uint64_t> load_no{ 0 };
	// held with the CPU
	Cpu cpu;
	ggml_backend_t be = nullptr;
	std::unique_ptr<Model> model;
	std::unique_ptr<Runner> runner;
	Part part;
	uint32_t epoch = 0;
	size_t blank_bytes = 0;		// a state's snapshot with no tokens
	std::mutex load_mu;		// one share read at a time

	std::shared_ptr<Conv> conv_of(uint32_t c);
	void push(Conv &c, Op &&op, bool cut);
	void reap();
	void run(std::shared_ptr<Conv> c);
	void step(Conv &c, Op &op);
	bool wait_sum(Conv &c, uint64_t no, uint32_t ep, const Job &j, uint32_t sync, std::vector<char> &&part_,
		      std::vector<char> &sum);
	void load_share(int seat, int from, uint32_t ep, uint64_t no, bool stored,
			std::vector<std::shared_ptr<Conv>> wait_for);
	void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
	template <class F> void later(F f) { loop.post([this, f = std::move(f)]() mutable { f(*core); }); }
};
