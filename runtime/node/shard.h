// A node's shard (compute.h): read on a thread of its own, held under the node's CPU.
//
// Every shard is read from the plan's one model file, which stands for the device's storage: the read takes its turn
// there (storage_thread.h). Only a shard the storage holds is read: the protocol pulls one it does not into the
// storage first, range by range (protocol/base/names.h, weights_name). A shard loaded with the tables its stage reads
// not in the storage has each step's rows given to it, of a storage that holds them (protocol/base/names.h,
// table_rows_name). A load begins once the requests' threads are done; the old
// shard goes first. A newer load, or the node ending, stops an older one where it is (the protocol drops what is not of
// its load epoch).
#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "device/clock.h"
#include "model/run/compute_device.h"
#include "model/run/runner.h"
#include "model/step/inputs.h"
#include "protocol/io/storage.h"
#include "runtime/node/budget.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/storage_thread.h"
#include "runtime/run_plan.h"

namespace runtime {

// Each row a step reads is in its table, of those there: std::logic_error if one is not
void check_rows(const model::TableInfo tables[model::tab_n], const model::StepRows &ids);

struct ShardSlot {
	// called on the reading thread
	struct Hooks {
		std::function<void(const std::string &)> log;
		std::function<void(uint32_t epoch, bool ok)> loaded;  // the load of epoch done, or failed
	};
	// storage_thread: the node's, where a load waits its turn. make_device: makes what a loaded shard's steps are
	// computed on; none, the host itself
	ShardSlot(const RunPlan &p, int id, ggml_backend_t be, CpuTurns &cpu, StorageThread &storage_thread,
		model::MakeComputeDevice make_device, Hooks hooks);
	~ShardSlot();  // a load under way stops (stop()) and is waited for
	// A load under way stops where it is, within one read of the weights (model/weights.h); and no more loads
	// begin. Its CPU goes back as it stops: called before the requests' threads are waited for, which may wait for
	// the CPU.
	void stop();

	// what shard is, of the plan's layout: its stage's layers as the budget divides them
	model::ShardSpec spec_of(int shard) const;
	ModelBudget budget;  // a node's memory in the plan's layout, by stage (runtime/node/budget.h)
	// the model's tables, wherever they are read (model/tables.h), and its files; by stage, whether it reads each
	// (the embeddings with layer 0, the PLE table with the PLE layer: model/model.cpp); how many tokens before a
	// step's its PLE rows are of (its n-grams': the budget's shape says it by stage)
	model::TableInfo tables[model::tab_n];
	std::vector<std::string> paths;
	std::vector<std::array<bool, model::tab_n>> stage_tables;
	int ple_history = 0;
	// The rows of the tables stage g reads, of the last T of tokens (those before: their history), as a node that
	// holds them gives them (model::read_step_rows), read of the model's files into out, and how many. false: the
	// files could not be read, and that alone. A stage or a row there is none of throws std::logic_error: a
	// requester asks for no request with a token the model has not (RunPlan::has_tokens). On the storage's thread
	// (protocol::NodeStorage::read_table_rows), one at a time
	bool read_rows(int stage, int token_count, const std::vector<int32_t> &tokens, std::vector<char> &out,
		uint64_t &rows) const;
	// Read shard for the load of epoch, which this node's storage holds (stored false: it fails), once ready()
	// (asked now and then). The loop's thread; a newer load replaces it.
	void load(int shard, uint32_t epoch, bool stored, bool tables, std::function<bool()> ready);

	// What the holder of the node's CPU has of its shard (with_cpu): the model and its Runner (none while a load is
	// under way or after one failed), what they hold and the load epoch they are of; and the ways it lets the CPU
	// go meanwhile
	class Held {
	public:
		model::Model *model() const { return s.model.get(); }
		model::Runner *runner() const { return s.runner.get(); }
		const model::ShardSpec &spec() const { return s.spec; }
		uint32_t epoch() const { return s.epoch; }
		// f without the CPU (a wait at an all-reduce), taken again with the same claim once f returns; f may
		// have it for a while: back(g) runs g with it. How long taking it waited is added to waited
		template <class F> void without(F &&f, uint64_t &waited)
		{
			s.cpu.unlock();
			struct Again {
				Held &h;
				uint64_t &waited;
				~Again() { h.take(waited); }
			} again{ *this, waited };
			f([&](auto &&g) {
				take(waited);
				struct Let {
					CpuTurns &cpu;
					~Let() { cpu.unlock(); }
				} let{ s.cpu };
				g();
			});
		}
		bool outranked() const
		{
			return s.cpu.outranked();
		}  // a claim before this one waits (cheap: between ops)
		void yield() { s.cpu.yield(); }  // the CPU to it, and taken again

	private:
		friend struct ShardSlot;
		Held(ShardSlot &s_, uint64_t claim_)
			: s(s_),
			  claim(claim_)
		{
		}
		ShardSlot &s;
		uint64_t claim;
		void take(uint64_t &waited)
		{
			const uint64_t t = device::device_ns();
			s.cpu.lock(claim);
			waited += device::device_ns() - t;
		}
	};
	// f(held) with the node's CPU, taken for claim (cpu_order, protocol/io/compute.h) and let go once f returns
	template <class F> decltype(auto) with_cpu(uint64_t claim, F &&f)
	{
		cpu.lock(claim);
		struct Let {
			CpuTurns &cpu;
			~Let() { cpu.unlock(); }
		} let{ cpu };
		Held h(*this, claim);
		return f(h);
	}

private:
	// with the CPU (Held): the model, what it is computed on and its Runner, what they hold and the load epoch they
	// are of
	std::unique_ptr<model::Model> model;
	std::unique_ptr<model::ComputeDevice> compute_device;
	std::unique_ptr<model::Runner> runner;
	model::ShardSpec spec;
	uint32_t epoch = 0;
	model::Hparams hp;
	mutable std::mutex rows_mu;
	mutable std::unique_ptr<model::FileRows> files;  // read_rows's
	struct LoadRequest {
		int shard = -1;
		uint32_t epoch = 0;
		bool stored = false, tables = false;  // what the storage holds: the shard; the tables its stage reads
		std::function<bool()> ready;
		uint64_t no = 0;
	};
	const RunPlan &plan;
	int id;
	ggml_backend_t be;
	CpuTurns &cpu;
	StorageThread &storage_thread;
	model::MakeComputeDevice make_device;
	Hooks hooks;
	int64_t n_vocab = 0;
	std::mutex mu;  // asked, stopping
	std::condition_variable cv;
	LoadRequest asked;  // the newest load asked, not taken yet (no 0: none)
	bool stopping = false;
	std::atomic<uint64_t> newest{ 0 };  // the newest load's number: an older one stops
	std::thread th;

	void run();
	void read(const LoadRequest &a);
	void failed(uint32_t epoch_);
	void drop_model();                           // with the CPU: what it holds of a shard
	bool wait_ns(uint64_t ns, uint64_t number);  // false: a newer load, or stopping, meanwhile
	bool stale(uint64_t number) const { return number != newest; }
	template <class... A> void logf(std::format_string<A...> fmt, A &&...a)
	{
		hooks.log(std::format(fmt, std::forward<A>(a)...));
	}
};

}  // namespace runtime
