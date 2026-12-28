#include "runtime/node/shard.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <stdexcept>

#include "common/line.h"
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
		tables_[table] = table_info(gguf, (TableId)table, true);
	paths_ = gguf.paths;
	budget_ = plan_budget(gguf, plan_);
	hparams_.load(gguf);
	const Stages stages = budget_.stages();
	for (int stage = 0; stage < stages.G(); stage++) {
		const int first = stages.begin(stage), end = stages.end(stage);
		std::array<bool, tab_n> &reads = stage_tables_.emplace_back();
		reads[tab_embd] = first == 0;
		reads[tab_ple] = std::any_of(hparams_.ple_layers.begin(), hparams_.ple_layers.end(),
			[&](int64_t layer) { return layer >= first && layer < end; });
	}
	vocab_ = gguf.get("output.weight").meta->ne[1];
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

bool ShardSlot::read_rows(int stage, int token_count, const std::vector<int32_t> &tokens, std::vector<char> &rows,
	uint64_t &row_count) const
{
	if (stage < 0 || stage >= (int)stage_tables_.size() || token_count < 1 || (int)tokens.size() < token_count)
		throw std::logic_error(std::format("a step's rows: stage {} of {}, the last {} of {} tokens", stage,
			stage_tables_.size(), token_count, tokens.size()));
	TableInfo tables[tab_n];
	for (int table = 0; table < tab_n; table++) {
		tables[table] = tables_[table];
		tables[table].there = stage_tables_[(size_t)stage][(size_t)table];
	}
	StepRows step;
	step_rows(hparams_, tables, tokens, token_count, step);
	check_rows(tables, step);
	row_count = count_rows(tables, step);
	const std::lock_guard<std::mutex> lock(rows_mutex_);
	if (!file_rows_)
		file_rows_ = std::make_unique<FileRows>(paths_, tables_);
	try {
		read_step_rows(*file_rows_, tables, step, rows);
	} catch (const std::runtime_error &error) {  // a file not opened, not read, or shorter than its rows
		hooks_.log(error.what());
		return false;
	}
	return true;
}

// ---------------------------------------------------------------- a load

void ShardSlot::load(
	int shard, uint32_t load_epoch, bool is_stored, bool are_tables_stored, std::function<bool()> may_begin)
{
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		asked_ =
			LoadRequest{ ++newest_, shard, load_epoch, is_stored, are_tables_stored, std::move(may_begin) };
	}
	changed_.notify_all();
}

bool ShardSlot::wait_ns(uint64_t ns, uint64_t number)
{
	std::unique_lock<std::mutex> lock(mutex_);
	return !changed_.wait_for(
		lock, std::chrono::nanoseconds(host_span(ns)), [&] { return is_stopping_ || number != newest_; });
}

bool ShardSlot::is_wanted(uint64_t number)
{
	const std::lock_guard<std::mutex> lock(mutex_);
	return !is_stopping_ && number == newest_;
}

void ShardSlot::run()
{
	for (;;) {
		LoadRequest request;
		{
			std::unique_lock<std::mutex> lock(mutex_);
			changed_.wait(lock, [&] { return is_stopping_ || asked_.number; });
			if (is_stopping_)
				return;
			request = std::move(asked_);
			asked_ = {};
		}
		read(request);
	}
}

void ShardSlot::read(const LoadRequest &request)
{
	while (!request.may_begin())
		if (!wait_ns(1'000'000, request.number))
			return;
	if (request.number != newest_)
		return;
	const uint64_t began_at = device_ns();
	{
		const CpuHold hold(cpu_);
		drop_model();
		load_epoch_ = request.load_epoch;
		if (request.is_stored) {
			if (!load_model(request))
				return;
			make_runner(request);
		}
	}
	if (!request.is_stored) {  // the protocol fetches a shard into the storage before it loads it
		hooks_.loaded(request.load_epoch, false);
		return;
	}
	trim_memory();  // what the load used and freed
	// The model's file stands for the storage: the time that reading it took is part of the storage's.
	const uint64_t now = device_ns();
	const StorageWork read{
		.accesses = model_->w.index.size(), .bytes = model_->w.bytes, .spent_ns = now - began_at
	};
	if (!storage_thread_.wait(protocol::StorageTier::others, now, read, [&] { return wait_ns(0, request.number); }))
		return;
	log_loaded(request, began_at);
	hooks_.loaded(request.load_epoch, true);
}

// False: a newer load came, or stop, between two reads of the weights. This thread holds the CPU meanwhile, which no
// step wants then.
bool ShardSlot::load_model(const LoadRequest &request)
{
	const int stage = plan_.layout.stage(request.shard), rank = plan_.layout.rank(request.shard);
	spec_ = shard_spec(budget_.stages(), plan_.layout.P, stage, rank, vocab_);
	model_ = std::make_unique<Model>();
	if (model_->load(plan_.model, spec_, true, [&] { return !is_wanted(request.number); }))
		return true;
	model_.reset();
	return false;
}

void ShardSlot::make_runner(const LoadRequest &request)
{
	if (make_device_)
		compute_device_ = make_device_(*model_);
	RunnerOptions options{ .device = compute_device_.get() };
	options.are_rows_given = rows_source(request) == RowsSource::remote;
	if (plan_.graph_cap >= 0)
		options.graph_cap = (size_t)plan_.graph_cap;
	runner_ = std::make_unique<Runner>(*model_, backend_, options);
	// A value's name has a byte for the number of its all-reduce in the step, and the head's is the last of them
	// (protocol/base/names.h).
	const size_t allreduce_count = runner_->plan()->allreduces.size();
	if (plan_.layout.P > 1 && allreduce_count >= protocol::head_allreduce)
		throw std::runtime_error(std::format(
			"node: shard {}: {} all-reduces a step: a value's name numbers them 0 to {}, the head's {}",
			request.shard, allreduce_count, protocol::head_allreduce - 1, protocol::head_allreduce));
}

void ShardSlot::drop_model()
{
	runner_.reset();
	compute_device_.reset();
	model_.reset();
}

ShardSlot::RowsSource ShardSlot::rows_source(const LoadRequest &request) const
{
	const int stage = plan_.layout.stage(request.shard);
	if (!plan_.layout.reads_tables(stage))
		return RowsSource::nowhere;
	return request.are_tables_stored && plan_.layout.assigns_tables(id_, stage) ? RowsSource::here
										    : RowsSource::remote;
}

// An event: the shard's layers, its rows of the head, its bytes, where its steps read their tables' rows, and how long
// the load took, s.
void ShardSlot::log_loaded(const LoadRequest &request, uint64_t began_at)
{
	static constexpr const char *source_names[] = { "nowhere", "here", "remote" };
	hooks_.log(common::Line("loaded")
			.put("shard", request.shard)
			.put("first", spec_.first)
			.put("last", spec_.last)
			.put("head_lo", spec_.head_lo)
			.put("head_hi", spec_.head_hi)
			.put("bytes", (uint64_t)model_->w.bytes)
			.put("rows", source_names[(int)rows_source(request)])
			.put("s", (double)(device_ns() - began_at) / 1e9)
			.str());
}

}  // namespace runtime
