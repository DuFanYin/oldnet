#include "runtime/node/shard.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

#include "common/line.h"
#include "common/numbers.h"
#include "device/clock.h"
#include "model/run/row_reader.h"
#include "protocol/base/names.h"
#include "runtime/node/trim_memory.h"

using namespace device;
using namespace model;

namespace runtime {

ShardSlot::ShardSlot(const RunPlan &plan, int id, ggml_backend_t backend, CpuTurns &cpu, StorageThread &storage_thread,
	MakeComputeDevice make_device, Hooks hooks)
	: plan_(plan),
	  id_(id),
	  backend_(backend),
	  cpu_(cpu),
	  storage_thread_(storage_thread),
	  make_device_(std::move(make_device)),
	  hooks_(std::move(hooks))
{
	GgufModel gguf;
	gguf.open(plan_.model);
	for (int table = 0; table < tab_n; table++)
		tables_[table] = table_info(gguf.index, static_cast<TableId>(table));
	paths_ = gguf.index.paths;
	model_budget_ = plan_budget(gguf, plan_);
	hparams_.load(gguf);
	const Stages stages = model_budget_.stages();
	stage_tables_ = common::Grid<bool>(stages.G(), tab_n);
	for (int stage = 0; stage < stages.G(); stage++) {
		const int first = stages.begin(stage), end = stages.end(stage);
		stage_tables_[stage, tab_embd] = first == 0;
		stage_tables_[stage, tab_ple] = std::ranges::any_of(
			hparams_.ple_layers, [&](int64_t layer) { return layer >= first && layer < end; });
	}
	vocab_ = hparams_.n_vocab;
	thread_ = std::thread([this] { run(); });
}

ShardSlot::~ShardSlot()
{
	stop();
	thread_.join();
}

void ShardSlot::stop()
{
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		is_stopping_ = true;
	}
	changed_.notify_all();
}

// ---------------------------------------------------------------- the tables' rows

void check_rows(const TableInfo tables[tab_n], const StepRows &rows)
{
	for (int table = 0; table < tab_n; table++) {
		if (!tables[table].there)
			continue;
		for (const int32_t row : rows.ids[table])
			if (row < 0 || row >= tables[table].n_rows)
				throw std::logic_error(std::format("a step's rows: row {} of {}'s {}", row,
					table_names[table], tables[table].n_rows));
	}
}

std::optional<StoredRows> ShardSlot::read_rows(int stage, int token_count, const std::vector<int32_t> &tokens) const
{
	if (stage < 0 || stage >= plan_.layout.G || token_count < 1 || std::cmp_less(tokens.size(), token_count))
		throw std::logic_error(std::format("a step's rows: stage {} of {}, the last {} of {} tokens", stage,
			plan_.layout.G, token_count, tokens.size()));
	TableInfo tables[tab_n];
	for (int table = 0; table < tab_n; table++) {
		tables[table] = tables_[table];
		tables[table].there = stage_tables_[stage, table];
	}
	StepRows step;
	step_rows(hparams_, tables, tokens, token_count, step);
	check_rows(tables, step);
	const std::lock_guard<std::mutex> lock(rows_mutex_);
	if (!file_rows_)
		file_rows_ = std::make_unique<FileRows>(paths_, tables_);
	try {
		return read_step_rows(*file_rows_, tables, step);
	} catch (const std::runtime_error &error) {  // a file not opened, not read, or shorter than its rows
		hooks_.log(error.what());
		return std::nullopt;
	}
}

// ---------------------------------------------------------------- a load

void ShardSlot::load(int shard, uint32_t load_epoch, const Stored &stored, std::function<bool()> may_begin)
{
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		pending_load_ = LoadJob{ ++latest_number_, shard, load_epoch, stored, std::move(may_begin) };
	}
	changed_.notify_all();
}

void ShardSlot::drop_load()
{
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		pending_load_ = {};
		++latest_number_;
	}
	changed_.notify_all();
}

bool ShardSlot::wait_ns(uint64_t ns, uint64_t number)
{
	std::unique_lock<std::mutex> lock(mutex_);
	return !changed_.wait_for(lock, host_wait(ns), [&] { return is_stopping_ || number != latest_number_; });
}

bool ShardSlot::is_wanted(uint64_t number)
{
	const std::lock_guard<std::mutex> lock(mutex_);
	return !is_stopping_ && number == latest_number_;
}

void ShardSlot::run()
{
	for (;;) {
		LoadJob job;
		{
			std::unique_lock<std::mutex> lock(mutex_);
			changed_.wait(lock, [&] { return is_stopping_ || pending_load_.number; });
			if (is_stopping_)
				return;
			job = std::move(pending_load_);
			pending_load_ = {};
		}
		read(job);
	}
}

void ShardSlot::read(const LoadJob &job)
{
	while (!job.may_begin())
		if (!wait_ns(1'000'000, job.number))
			return;
	if (job.number != latest_number_)
		return;
	const uint64_t began_at = device_ns();
	{
		const CpuHold hold(cpu_);
		drop_model();
		load_epoch_ = job.load_epoch;
		if (job.stored.weights) {
			if (!load_model(job))
				return;
			make_runner(job);
		}
	}
	if (!job.stored.weights) {  // the protocol fetches a shard into the storage before it loads it
		hooks_.loaded({ .load_epoch = job.load_epoch, .ok = false });
		return;
	}
	trim_memory();  // what the load used and freed
	// The model's file stands for the storage: the time that reading it took is part of the storage's.
	const uint64_t now = device_ns();
	const StorageWork read{
		.accesses = model_->w.index.size(), .bytes = model_->w.bytes, .spent_ns = now - began_at
	};
	if (!storage_thread_.wait(protocol::Priority::background, now, read, [&] { return wait_ns(0, job.number); }))
		return;
	log_loaded(job, began_at);
	hooks_.loaded({ .load_epoch = job.load_epoch, .ok = true });
}

// False: a newer load came, or stop, between two reads of the weights. This thread holds the CPU meanwhile, which no
// step wants then.
bool ShardSlot::load_model(const LoadJob &job)
{
	const int stage = plan_.layout.stage(job.shard), rank = plan_.layout.rank(job.shard);
	model_ = std::make_unique<Model>();
	model_->open(plan_.model, shard_spec(model_budget_.stages(), plan_.layout.P, stage, rank, vocab_));
	trim_memory();  // the files' keys, read and freed: back to the system before the weights take their place
	if (model_->load_weights([&] { return !is_wanted(job.number); }))
		return true;
	model_.reset();
	return false;
}

void ShardSlot::make_runner(const LoadJob &job)
{
	if (make_device_)
		compute_device_ = make_device_(*model_);
	RunnerOptions options{ .device = compute_device_.get() };
	options.are_rows_given = rows_source(job) == RowsSource::remote;
	options.graph_cap = plan_.graph_cap.value_or(SIZE_MAX);
	runner_ = std::make_unique<Runner>(*model_, backend_, options);
	// A value's name has a byte for the number of its all-reduce in the step, and the head's is the last of them
	// (protocol/base/names.h).
	const size_t allreduce_count = runner_->plan().allreduces.size();
	if (plan_.layout.P > 1 && allreduce_count >= protocol::head_allreduce)
		throw std::runtime_error(std::format(
			"node: shard {}: {} all-reduces a step: a value's name numbers them 0 to {}, the head's {}",
			job.shard, allreduce_count, protocol::head_allreduce - 1, protocol::head_allreduce));
}

void ShardSlot::drop_model()
{
	runner_.reset();
	compute_device_.reset();
	model_.reset();
}

ShardSlot::RowsSource ShardSlot::rows_source(const LoadJob &job) const
{
	const int stage = plan_.layout.stage(job.shard);
	if (!plan_.layout.reads_tables(stage))
		return RowsSource::nowhere;
	return job.stored.tables && plan_.layout.assigns_tables(id_, stage) ? RowsSource::here : RowsSource::remote;
}

// An event: the shard's layers, its rows of the head, its bytes, where its steps read their tables' rows, and how long
// the load took, s.
void ShardSlot::log_loaded(const LoadJob &job, uint64_t began_at)
{
	static constexpr const char *source_names[] = { "nowhere", "here", "remote" };
	hooks_.log(common::Line("loaded")
			.put("shard", job.shard)
			.put("first", model_->shard().first)
			.put("last", model_->shard().last)
			.put("head_lo", model_->shard().head_lo)
			.put("head_hi", model_->shard().head_hi)
			.put("bytes", model_->w.bytes)
			.put("rows", source_names[std::to_underlying(rows_source(job))])
			.put("s", common::ns_to_s(device_ns() - began_at))
			.str());
}

}  // namespace runtime
