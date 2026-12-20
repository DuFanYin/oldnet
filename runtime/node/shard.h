// A node's shard (compute.h): read on a thread of its own, held under the node's CPU.
//
// Every shard is read from the plan's one model file, which stands for the device's storage: the read takes its turn
// there (device/shared_device.h). A shard the storage does not hold is fetched from the node the protocol names
// (fetch.h) and read as it comes; it is read when the fetch is done, and a fetch that fails is a read that fails. The
// tables a shard of stage 0 reads rows of are not fetched: a node that does not hold them asks one that does
// (rows.h). A load begins once the requests' threads are done; the old shard goes first. A newer load, or the node
// ending, stops an older one where it is (the protocol drops what is not of its load epoch).
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "model/run/runner.h"
#include "protocol/io.h"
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
	model::TableInfo tables[model::tab_n];
	std::vector<std::string> paths;
	// by stage, its step's all-reduces but the head's: their partial sums' bytes a token, as its plan has them
	// (model/step/stage_plan.h; the protocol's ComputeSide::allreduce_bytes)
	std::vector<std::vector<protocol::AllreduceBytes>> allreduce_bytes;
	std::vector<protocol::AllreduceBytes> handoff_bytes;	// ... of its handoff (none: it hands none on)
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
	// the node's device: its core, which its Runner's padding waits behind, and its storage, which the load and the
	// padding's reads wait their turns on (model/run/pad.h, CpuPad::shared); set before the first load
	device::SharedDevice *shared = nullptr;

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
	template <class... A> void logf(std::format_string<A...> fmt, A &&...a) { hooks.log(std::format(fmt, std::forward<A>(a)...)); }
};

}	// namespace runtime
