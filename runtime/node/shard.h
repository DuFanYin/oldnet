// A node's shard (compute.h): read on a thread of its own, held under the node's CPU.
//
// Every shard is read from the plan's one model file; the plan's storage (storage_mbs, storage_ms) makes a
// read from storage take as long as it would. A shard the storage does not hold is fetched over the network from
// the node the protocol names (fetch.h) and read as it comes, not from the storage once all of it is there: as many
// bytes as its stage's weights, as fast as the links and the source let them go, the read alongside; it is read
// when both are done, and a fetch that fails is a read that fails. The tables a shard of stage 0 reads rows of are
// not fetched: a node that does not hold them reads each step's rows from one that does (rows.h). A load begins
// once the requests' threads are done; the old shard goes first. A newer load leaves an older one where it is (its
// read, its fetch and its storage time stop; the protocol drops what is not of its load epoch), as a node asked to
// end does.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "model/run/runner.h"
#include "runtime/node/budget.h"
#include "runtime/node/rows.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/run_plan.h"

namespace runtime {

struct ShardSlot {
	// called on the reading thread
	struct Hooks {
		std::function<void(const std::string &)> log;
		std::function<void(uint32_t epoch, bool ok)> loaded;	// the load of epoch done, or failed
		std::function<void(int shard)> fetched;			// now in this node's storage
	};
	ShardSlot(const RunPlan &p, int id, ggml_backend_t be, CpuTurns &cpu, Hooks hooks);
	~ShardSlot();		// a load under way stops (stop()) and is waited for
	// A load under way stops where it is, within one read of the weights (model/weights.h), a product
	// measured, or a wait of its fetch; and no more loads begin. Its CPU goes back as it stops: called before the
	// requests' threads are waited for, which may wait for the CPU.
	void stop();

	// what shard is, of the plan's layout: its stage's layers as the budget divides them
	model::ShardSpec spec_of(int shard) const;
	Budget budget;			// a node's memory in the plan's layout, by stage (runtime/node/budget.h)
	// the model's tables, wherever they are read (model/tables.h), and its files: what a node holding them serves
	model::TableInfo tables[model::TAB_N];
	std::vector<std::string> paths;
	// Read shard for the load of epoch, from node from's storage first if this one's does not hold it
	// (stored false; from < 0: from nowhere, it fails), once ready() (asked now and then). The loop's
	// thread; a newer load replaces it.
	void load(int shard, int from, uint32_t epoch, bool stored, std::function<bool()> ready);

	// held with the CPU: the model and its Runner (none while a load is under way or after one failed),
	// what they hold and the load epoch they are of; where its rows come from, on a shard of stage 0 when this
	// node does not hold the tables (else its storage): when they could not be had, the shard cannot be computed
	// here (rows_lost)
	std::unique_ptr<RemoteRows> remote;
	bool rows_lost() const { return remote && remote->failed(); }
	std::unique_ptr<model::Model> model;
	std::unique_ptr<model::Runner> runner;
	model::ShardSpec spec;
	uint32_t epoch = 0;
	// the node's core, which its Runner's padding waits behind (model/run/pad.h, CpuPad::core): set before the first
	// load (none: not charged)
	base::SharedCore *core = nullptr;

private:
	struct Ask {
		int shard = -1, from = -1;
		uint32_t epoch = 0;
		bool stored = false;
		std::function<bool()> ready;
		uint64_t no = 0;
	};
	const RunPlan &plan;
	int id;
	model::MatmulCosts costs;		// the plan's (none: a node measures its own)
	model::OpCosts op_costs;		// the plan's (none: a node with the CPU emulated cannot start)
	ggml_backend_t be;
	CpuTurns &cpu;
	Hooks hooks;
	int64_t n_vocab = 0;
	std::mutex mu;			// asked, stopping
	std::condition_variable cv;
	Ask asked;			// the newest load asked, not taken yet (no 0: none)
	bool stopping = false;
	std::atomic<uint64_t> newest{ 0 };	// the newest load's number: an older one stops
	std::thread th;

	void run();
	void read(const Ask &a);
	bool fetch(const Ask &a, double bytes);
	void failed(uint32_t epoch_);
	bool wait_ns(uint64_t ns, uint64_t no);		// false: a newer load, or stopping, meanwhile
	bool stale(uint64_t no) const { return no != newest; }
	void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
};

}	// namespace runtime
