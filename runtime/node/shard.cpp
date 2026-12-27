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

ShardSlot::ShardSlot(const RunPlan &p, int id_, ggml_backend_t be_, CpuTurns &cpu_, Hooks hooks_)
	: plan(p),
	  id(id_),
	  be(be_),
	  cpu(cpu_),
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
	std::string why;
	if (!plan.products.empty() && !costs.parse(plan.products, why))
		throw std::runtime_error(std::format("the plan's products' costs: {}", why));
	if (!plan.ops.empty() && !op_costs.parse(plan.ops, why))
		throw std::runtime_error(std::format("the plan's ops' costs: {}", why));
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
	runner.reset();
	model.reset();
	epoch = a.epoch;
	if (!a.stored) {  // the protocol pulls a shard into the storage before it loads it: none to read
		cpu.unlock();
		failed(a.epoch);
		return;
	}
	spec = spec_of(a.shard);
	// asked between the weights' reads, and between the products measured: a node asked to end, or
	// a newer load, stops it there (the reading thread holds the CPU meanwhile, which no step wants then)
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
	runner = std::make_unique<Runner>(*model, be);
	// a value's name holds the number of its all-reduce in a step in a byte (protocol/base/names.h), below the
	// head's
	const size_t allreduces = runner->plan()->allreduces.size();
	if (plan.layout.P > 1 && allreduces >= head_allreduce)
		throw std::runtime_error(std::format(
			"node: shard {}: {} all-reduces a step: a value's name numbers them 0 to {}, the head's {}",
			a.shard, allreduces, head_allreduce - 1, head_allreduce));
	runner->pad.dev = plan.devices.at(id);
	runner->pad.shared = shared;
	const int stage = plan.layout.stage(a.shard);
	runner->rows.given = plan.layout.reads_tables(stage) &&
		!(a.tables && plan.layout.assigns_tables(id, stage));  // its rows of those that hold them
	// a product's compute (model/run/pad.h): the plan's table, made for every node of the run, or measured here
	const uint64_t c0 = device_ns();
	std::string told;  // for the log
	if (runner->pad.on() && !costs.kinds.empty()) {
		const std::string missing = runner->pad.use(costs, plan.set.chunk_len, model->hp.n_used);
		if (!missing.empty())
			throw std::runtime_error(std::format(
				"node: shard {}: the plan's products' costs have no kind of {}", a.shard, missing));
		told = "the plan's, " +
			(plan.calibrated.empty() ? std::string("not said where made")
						 : "calibrated " + plan.calibrated);
	} else if (runner->pad.on()) {
		const std::string sib = runner->pad.calibrate(be, plan.set.chunk_len, model->hp.n_used, stop);
		if (stop()) {
			runner.reset();
			model.reset();
			cpu.unlock();
			return;
		}
		told = std::format(
			"calibrated here, the plan having none, in {:.2f} s on {}, the host's in its cache: {}",
			(device_ns() - c0) / 1e9, sib, runner->pad.costs.str());
	}
	// the other ops' and the work's (by their instructions): the plan's, made for every node of the run
	if (runner->pad.on()) {
		if (op_costs.cols == 0)
			throw std::runtime_error(std::format(
				"node: shard {}: the plan has no ops' costs, by which the CPU is emulated (experiments.run: calibrate)",
				a.shard));
		const std::string wrong = runner->pad.use(op_costs, plan.set.chunk_len);
		if (!wrong.empty())
			throw std::runtime_error(
				std::format("node: shard {}: the plan's ops' costs: {}", a.shard, wrong));
	}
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
	const uint64_t all = shared->storage.ns(tensors, (uint64_t)read), host = device_ns() - t0;
	if (shared->storage.on() &&
		shared->storage_wait(protocol::StorageTier::others, device_ns(), all > host ? all - host : 0,
			[&] { return wait_ns(0, a.no); }) == 0)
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
	if (!told.empty())
		logf("products' costs: {}", told);
	hooks.loaded(a.epoch, true);
}

// the shard could not be had: none is held, and the protocol is told
void ShardSlot::failed(uint32_t epoch_)
{
	cpu.lock();
	runner.reset();
	model.reset();
	cpu.unlock();
	hooks.loaded(epoch_, false);
}

}  // namespace runtime
