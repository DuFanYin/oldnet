// A node's shard: read on a thread of its own, held under the node's CPU.
#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "model/model.h"
#include "model/run/compute_device.h"
#include "model/run/runner.h"
#include "model/step/inputs.h"
#include "runtime/node/budget.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/storage_thread.h"
#include "runtime/run_plan.h"

namespace runtime {

// Throws std::logic_error if a row that a step reads is not in its table, of those there.
void check_rows(const model::TableInfo tables[model::tab_n], const model::StepRows &rows);

// Every shard is read from the plan's one model file, which stands for the device's storage: a load waits its turn
// there (storage_thread.h). Only a shard that the storage holds is read. The old shard goes before the new one is read.
// A newer load, or the node's end, stops an older one where it is: the protocol drops what is not of its load epoch.
class ShardSlot {
public:
	// Called on the reading thread.
	struct Hooks {
		std::function<void(const std::string &)> log;
		std::function<void(uint32_t load_epoch, bool is_ok)> loaded;  // a load is done, or failed
	};
	// storage_thread: the node's. make_device: makes what a loaded shard's steps are computed on. None: the host.
	ShardSlot(const RunPlan &plan, int id, ggml_backend_t backend, CpuTurns &cpu, StorageThread &storage_thread,
		model::MakeComputeDevice make_device, Hooks hooks);
	~ShardSlot();  // stops a load under way, and waits for it

	// A load under way stops within one read of the weights, and gives its CPU back. No more loads begin. Called
	// before the requests' threads are waited for: they may wait for that CPU.
	void stop();

	// Reads the shard, once may_begin, asked now and then, says so. It fails if the node's storage does not hold
	// the shard. are_tables_stored: it holds the tables of the shard's stage. Called on the loop's thread.
	void load(int shard, uint32_t load_epoch, bool is_stored, bool are_tables_stored,
		std::function<bool()> may_begin);

	// The rows of a stage's tables for the last token_count of `tokens` (those before are their history), as a node
	// that holds the tables gives them (model::read_step_rows): read from the model's files into `rows`, and how
	// many. False: the files could not be read. A stage or a row that there is not throws std::logic_error: no
	// requester asks for a token that the model does not have (RunPlan::has_tokens). Called on the storage's thread
	// (protocol::NodeStorage::read_table_rows), one at a time.
	bool read_rows(int stage, int token_count, const std::vector<int32_t> &tokens, std::vector<char> &rows,
		uint64_t &row_count) const;

	// What the holder of the node's CPU has of the shard: the model and its Runner (none while a load is under way,
	// or after one failed), and the load epoch they are of.
	class Held {
	public:
		model::Model *model() const { return slot_.model_.get(); }
		model::Runner *runner() const { return slot_.runner_.get(); }
		const model::ShardSpec &spec() const { return slot_.spec_; }
		uint32_t load_epoch() const { return slot_.load_epoch_; }

		// Runs f without the CPU (a wait at an all-reduce), and takes the CPU again. f may have it for a while:
		// with_cpu(g) runs g with it. Returns the ns that the CPU was waited for.
		template <class F> uint64_t with_cpu_released(F &&f)
		{
			uint64_t waited_ns = 0;
			cpu_.let_go();
			f([&](auto &&g) {
				waited_ns += cpu_.take();
				g();
				cpu_.let_go();
			});
			return waited_ns + cpu_.take();
		}
		bool is_outranked() const { return slot_.cpu_.is_outranked(); }  // cheap: asked between ops
		void yield() { slot_.cpu_.yield(); }                             // to the claim before this one

	private:
		friend class ShardSlot;
		Held(ShardSlot &slot, uint64_t claim)
			: slot_(slot),
			  cpu_(slot.cpu_, claim)
		{
		}
		ShardSlot &slot_;
		CpuHold cpu_;
	};
	// f(held) with the node's CPU, taken for the claim (protocol/io/compute.h, cpu_turn_order).
	template <class F> decltype(auto) with_cpu(uint64_t claim, F &&f)
	{
		Held held(*this, claim);
		return f(held);
	}

private:
	struct LoadRequest {
		uint64_t number = 0;  // 0: none
		int shard = -1;
		uint32_t load_epoch = 0;
		bool is_stored = false, are_tables_stored = false;
		std::function<bool()> may_begin;
	};
	// Where a shard's steps read the rows of their stage's tables: the stage reads none, this node's storage, or
	// the nodes that hold them.
	enum class RowsSource : uint8_t { nowhere, here, remote };

	void run();
	void read(const LoadRequest &request);
	bool load_model(const LoadRequest &request);
	void make_runner(const LoadRequest &request);
	void drop_model();
	RowsSource rows_source(const LoadRequest &request) const;
	bool wait_ns(uint64_t ns, uint64_t number);  // false: a newer load came meanwhile, or stop
	bool is_wanted(uint64_t number);             // no newer load, and no stop
	void log_loaded(const LoadRequest &request, uint64_t began_at);

	const RunPlan &plan_;
	const int id_;
	ggml_backend_t backend_;
	CpuTurns &cpu_;
	StorageThread &storage_thread_;
	const model::MakeComputeDevice make_device_;
	const Hooks hooks_;

	// of the model and the plan's layout
	ModelBudget budget_;
	model::Hparams hparams_;
	int64_t vocab_ = 0;
	std::vector<std::string> paths_;  // the model's files
	model::TableInfo tables_[model::tab_n];
	std::vector<std::array<bool, model::tab_n>> stage_tables_;  // by stage: whether it reads each table

	// what the shard is made of: changed on the reading thread, with the CPU
	std::unique_ptr<model::Model> model_;
	std::unique_ptr<model::ComputeDevice> compute_device_;
	std::unique_ptr<model::Runner> runner_;
	model::ShardSpec spec_;
	uint32_t load_epoch_ = 0;

	mutable std::mutex rows_mutex_;
	mutable std::unique_ptr<model::FileRows> file_rows_;  // read_rows's

	std::mutex mutex_;  // asked_, is_stopping_
	std::condition_variable changed_;
	LoadRequest asked_;  // the newest load asked for, not taken yet
	bool is_stopping_ = false;
	std::atomic<uint64_t> newest_{ 0 };  // the newest load's number
	std::thread thread_;
};

}  // namespace runtime
