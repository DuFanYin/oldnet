#include "runtime/node/shard.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <format>
#include <stdexcept>

#include "common/line.h"
#include "device/clock.h"
#include "runtime/node/mem.h"

using namespace device;
using namespace model;
using namespace protocol;

namespace runtime {

ShardSlot::ShardSlot(const RunPlan &p, int id_, ggml_backend_t be_, CpuTurns &cpu_, StorageThread &storage_thread_,
	MakeComputeDevice make_device_, Hooks hooks_)
	: plan(p),
	  id(id_),
	  be(be_),
	  cpu(cpu_),
	  storage_thread(storage_thread_),
	  make_device(std::move(make_device_)),
	  hooks(std::move(hooks_))
{
	GgufModel g;
	g.open(plan.model);
	for (int t = 0; t < tab_n; t++)
		tables[t] = table_info(g, (TableId)t, true);
	paths = g.paths;
	budget = plan_budget(g, plan);
	hp.load(g);
	ple_history = hp.ple_ngram - 1;
	const Stages stages = budget.stages();
	for (int s = 0; s < stages.G(); s++) {
		std::array<bool, tab_n> &t = stage_tables.emplace_back();
		t[tab_embd] = stages.begin(s) == 0;
		t[tab_ple] = std::any_of(hp.ple_layers.begin(), hp.ple_layers.end(),
			[&](int64_t l) { return l >= stages.begin(s) && l < stages.end(s); });
	}
	n_vocab = g.get("output.weight").meta->ne[1];
	th = std::thread([this] { run(); });
}

void check_rows(const TableInfo tab[tab_n], const StepRows &ids)
{
	for (int t = 0; t < tab_n; t++)
		for (const int32_t row : tab[t].there ? ids.ids[t] : std::vector<int32_t>{})
			if (row < 0 || row >= tab[t].n_rows)
				throw std::logic_error(std::format(
					"a step's rows: row {} of {}'s {}", row, table_names[t], tab[t].n_rows));
}

bool ShardSlot::read_rows(
	int stage, int token_count, const std::vector<int32_t> &tokens, std::vector<char> &out, uint64_t &rows) const
{
	if (stage < 0 || stage >= (int)stage_tables.size() || token_count < 1 || (int)tokens.size() < token_count)
		throw std::logic_error(std::format("a step's rows: stage {} of {}, the last {} of {} tokens", stage,
			stage_tables.size(), token_count, tokens.size()));
	TableInfo tab[tab_n];
	for (int t = 0; t < tab_n; t++) {
		tab[t] = tables[t];
		tab[t].there = stage_tables[(size_t)stage][(size_t)t];
	}
	StepRows ids;
	step_rows(hp, tab, tokens, token_count, ids);
	check_rows(tab, ids);
	rows = 0;
	for (int t = 0; t < tab_n; t++)
		rows += tab[t].there ? ids.ids[t].size() : 0;
	std::lock_guard<std::mutex> l(rows_mu);
	if (!files)
		files = std::make_unique<FileRows>(paths, tables);
	try {
		read_step_rows(*files, tab, ids, out);
	} catch (const std::runtime_error &e) {  // a file not opened, not read, or shorter than its rows
		hooks.log(e.what());
		return false;
	}
	return true;
}

void ShardSlot::stop()
{
	{
		std::lock_guard<std::mutex> g(mu);
		stopping = true;
	}
	cv.notify_all();
}

ShardSlot::~ShardSlot()
{
	stop();
	th.join();
}

ShardSpec ShardSlot::spec_of(int shard) const
{
	return shard_spec(budget.stages(), plan.layout.P, plan.layout.stage(shard), plan.layout.rank(shard), n_vocab);
}

void ShardSlot::load(int shard, uint32_t epoch_, bool stored, bool tables, std::function<bool()> ready)
{
	{
		std::lock_guard<std::mutex> g(mu);
		asked = LoadRequest{ shard, epoch_, stored, tables, std::move(ready), ++newest };
	}
	cv.notify_all();
}

bool ShardSlot::wait_ns(uint64_t ns, uint64_t number)
{
	std::unique_lock<std::mutex> g(mu);
	return !cv.wait_for(g, std::chrono::nanoseconds(host_span(ns)), [&] { return stopping || stale(number); });
}

// the reading thread: the newest load asked, one at a time
void ShardSlot::run()
{
	for (;;) {
		LoadRequest a;
		{
			std::unique_lock<std::mutex> g(mu);
			cv.wait(g, [&] { return stopping || asked.no; });
			if (stopping)
				return;
			a = std::move(asked);
			asked = {};
		}
		read(a);
	}
}

void ShardSlot::read(const LoadRequest &a)
{
	while (!a.ready())  // the requests' threads first
		if (!wait_ns(1000000, a.no))
			return;
	if (stale(a.no))
		return;
	const uint64_t t0 = device_ns();
	cpu.lock();
	drop_model();
	epoch = a.epoch;
	if (!a.stored) {  // the protocol pulls a shard into the storage before it loads it: none to read
		cpu.unlock();
		failed(a.epoch);
		return;
	}
	spec = spec_of(a.shard);
	// asked between the weights' reads: a node asked to end, or a newer load, stops it there (the reading thread
	// holds the CPU meanwhile, which no step wants then)
	auto stop = [&] {
		std::lock_guard<std::mutex> g(mu);
		return stopping || stale(a.no);
	};
	model = std::make_unique<Model>();
	if (!model->load(plan.model, spec, true, stop)) {
		model.reset();
		cpu.unlock();
		return;
	}
	if (make_device)
		compute_device = make_device(*model);
	runner = std::make_unique<Runner>(*model, be, compute_device.get());
	// a value's name holds the number of its all-reduce in a step in a byte (protocol/base/names.h), below the
	// head's
	const size_t allreduces = runner->plan()->allreduces.size();
	if (plan.layout.P > 1 && allreduces >= head_allreduce)
		throw std::runtime_error(std::format(
			"node: shard {}: {} all-reduces a step: a value's name numbers them 0 to {}, the head's {}",
			a.shard, allreduces, head_allreduce - 1, head_allreduce));
	const int stage = plan.layout.stage(a.shard);
	runner->rows.given = plan.layout.reads_tables(stage) &&
		!(a.tables && plan.layout.assigns_tables(id, stage));  // its rows of those that hold them
	if (plan.graph_cap >= 0)
		runner->graph_cap = (size_t)plan.graph_cap;
	// the shard's weights, read from storage a read a tensor; its tables (tables.h: the token embeddings, the
	// n-gram table) are read a few rows a step, from this node's storage or another's
	const double read = (double)model->w.bytes;
	const uint64_t tensors = model->w.index.size();
	const ShardSpec s = spec;
	cpu.unlock();
	trim_memory();  // what the load used and freed goes back to the system
	// the model file stands for the storage: its read is part of the storage's time, a load's in the storage's
	// queue
	const uint64_t now = device_ns();
	if (!storage_thread.wait(
		    StorageTier::others, now, { tensors, (uint64_t)read, now - t0 }, [&] { return wait_ns(0, a.no); }))
		return;  // a newer load
	// An event: the shard's weights are loaded. Its layers, its rows of the head, its bytes; where its steps read
	// the tables' rows (nowhere: its stage reads none; here: its storage held the tables as it loaded; remote: from
	// the nodes that hold them); and how long the load took, s
	const char *rows = !plan.layout.reads_tables(plan.layout.stage(a.shard))         ? "nowhere"
		: a.tables && plan.layout.assigns_tables(id, plan.layout.stage(a.shard)) ? "here"
											 : "remote";
	hooks.log(device::Line("loaded")
			.put("shard", a.shard)
			.put("first", s.first)
			.put("last", s.last)
			.put("head_lo", s.head_lo)
			.put("head_hi", s.head_hi)
			.put("bytes", (uint64_t)read)
			.put("rows", rows)
			.put("s", (double)(device_ns() - t0) / 1e9)
			.str());
	hooks.loaded(a.epoch, true);
}

// the shard could not be had: none is held, and the protocol is told
void ShardSlot::failed(uint32_t epoch_)
{
	cpu.lock();
	drop_model();
	cpu.unlock();
	hooks.loaded(epoch_, false);
}

void ShardSlot::drop_model()
{
	runner.reset();
	compute_device.reset();
	model.reset();
}

}  // namespace runtime
