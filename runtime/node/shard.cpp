#include "runtime/node/shard.h"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <format>
#include <future>
#include <stdexcept>

#include "device/clock.h"
#include "runtime/net.h"
#include "runtime/node/fetch.h"
#include "runtime/node/mem.h"

using namespace device;
using namespace model;
using namespace protocol;

namespace runtime {

ShardSlot::ShardSlot(const RunPlan &p, int id_, ggml_backend_t be_, CpuTurns &cpu_, Hooks hooks_)
	: plan(p), id(id_), be(be_), cpu(cpu_), hooks(std::move(hooks_))
{
	GgufModel g;
	g.open(plan.model);
	for (int t = 0; t < tab_n; t++)
		tables[t] = table_info(g, (TableId)t, true);
	paths = g.paths;
	budget = plan_budget(g, plan);
	Hparams hp;
	hp.load(g);
	auto bytes = [](const AllreduceSpec &a) { return AllreduceBytes{ (size_t)a.own * sizeof(float), (size_t)a.added * sizeof(float) }; };
	for (int s = 0; s < budget.stages.G(); s++) {
		const StagePlan sp = stage_plan(hp, plan.layout.P, budget.stages.splits, budget.stages.begin(s), budget.stages.end(s) - 1, true);
		std::vector<AllreduceBytes> &b = allreduce_bytes.emplace_back();
		for (const AllreduceSpec &a : sp.allreduces)
			b.push_back(bytes(a));
		handoff_bytes.push_back(sp.handoff ? bytes(*sp.handoff) : AllreduceBytes{});
	}
	n_vocab = g.get("output.weight").meta->ne[1];
	std::string why;
	if (!plan.products.empty() && !costs.parse(plan.products, why))
		throw std::runtime_error(std::format("the plan's products' costs: {}", why));
	if (!plan.ops.empty() && !op_costs.parse(plan.ops, why))
		throw std::runtime_error(std::format("the plan's ops' costs: {}", why));
	th = std::thread([this] { run(); });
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
	return shard_spec(budget.stages, plan.layout.P, plan.layout.stage(shard), plan.layout.rank(shard), n_vocab);
}

void ShardSlot::load(int shard, int from, uint32_t epoch_, bool stored, std::function<bool()> ready)
{
	{
		std::lock_guard<std::mutex> g(mu);
		asked = Ask{ shard, from, epoch_, stored, std::move(ready), ++newest };
	}
	cv.notify_all();
}

bool ShardSlot::wait_ns(uint64_t ns, uint64_t no)
{
	std::unique_lock<std::mutex> g(mu);
	return !cv.wait_for(g, std::chrono::nanoseconds(host_span(ns)), [&] { return stopping || stale(no); });
}

// the reading thread: the newest load asked, one at a time
void ShardSlot::run()
{
	for (;;) {
		Ask a;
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

void ShardSlot::read(const Ask &a)
{
	while (!a.ready())		// the requests' threads first
		if (!wait_ns(1000000, a.no))
			return;
	if (stale(a.no))
		return;
	const uint64_t t0 = device_ns();
	cpu.lock();
	runner.reset();
	remote.reset();
	model.reset();
	epoch = a.epoch;
	if (!a.stored && a.from < 0) {	// nothing to read it from
		cpu.unlock();
		failed(a.epoch);
		return;
	}
	spec = spec_of(a.shard);
	// A shard this node's storage does not hold is fetched from node from's (fetch.h) and read as it comes: its
	// weights taken from the network as they come (and kept in the storage), not read back from the storage once
	// all of them are there. The fetch goes on a thread of its own while the model file is read here (what the
	// reading does with what comes), as many bytes as a node of the stage holds of weights (its budget's); the shard
	// is read once both are done. The future waits for the fetch on every way out of here: one that stops this read
	// (a newer load, the node ending) stops the fetch too
	const bool fetching = !a.stored;
	std::future<bool> fetched;
	if (fetching) {
		const uint64_t bytes = budget.node.at(plan.layout.stage(a.shard)).stage.held;
		fetched = std::async(std::launch::async, [this, &a, bytes] { return fetch(a, (double)bytes); });
	}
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
	// a value's name holds the number of its all-reduce in a step in a byte (protocol/msg.h), below the head's
	const size_t allreduces = runner->plan().allreduces.size();
	if (plan.layout.P > 1 && allreduces >= head_allreduce)
		throw std::runtime_error(std::format("node: shard {}: {} all-reduces a step: a value's name numbers them 0 to {}, the head's {}", a.shard, allreduces,
		    head_allreduce - 1, head_allreduce));
	runner->pad.dev = plan.dev;
	runner->pad.shared = shared;
	const int g = plan.layout.stage(a.shard);
	if (plan.layout.reads_tables(g) && !plan.layout.holds_tables(id, g)) {	// its rows from those that hold them
		std::vector<std::pair<std::string, int>> locations;
		for (const int h : rows_order(plan.layout, id, g))
			locations.emplace_back(plan.addr[h].first, plan.addr[h].second + rows_port_offset);
		remote = std::make_unique<RemoteRows>(std::move(locations), model->tables, [this, no = a.no] {
			std::lock_guard<std::mutex> g(mu);
			return stopping || stale(no);
		});
		runner->rows.source = remote.get();
	}
	// a product's compute (model/run/pad.h): the plan's table, made for every node of the run, or measured here
	const uint64_t c0 = device_ns();
	std::string told;	// for the log
	if (runner->pad.on() && !costs.kinds.empty()) {
		const std::string missing = runner->pad.use(costs, plan.set.chunk_len, model->hp.n_used);
		if (!missing.empty())
			throw std::runtime_error(std::format("node: shard {}: the plan's products' costs have no kind of {}", a.shard, missing));
		told = "the plan's, " + (plan.calibrated.empty() ? std::string("not said where made") : "calibrated " + plan.calibrated);
	} else if (runner->pad.on()) {
		const std::string sib = runner->pad.calibrate(be, plan.set.chunk_len, model->hp.n_used, stop);
		if (stop()) {
			runner.reset();
			remote.reset();
			model.reset();
			cpu.unlock();
			return;
		}
		told = std::format("calibrated here, the plan having none, in {:.2f} s on {}, the host's in its cache: {}",
				   (device_ns() - c0) / 1e9, sib, runner->pad.costs.str());
	}
	// the other ops' and the work's (by their instructions): the plan's, made for every node of the run
	if (runner->pad.on()) {
		if (op_costs.cols == 0)
			throw std::runtime_error(std::format("node: shard {}: the plan has no ops' costs, by which the CPU is emulated (experiments.run: calibrate)",
			    a.shard));
		const std::string wrong = runner->pad.use(op_costs, plan.set.chunk_len);
		if (!wrong.empty())
			throw std::runtime_error(std::format("node: shard {}: the plan's ops' costs: {}", a.shard, wrong));
	}
	if (plan.graph_cap >= 0)
		runner->graph_cap = (size_t)plan.graph_cap;
	// the shard's weights, read from storage a read a tensor, or as they are fetched; its tables (tables.h: the
	// token embeddings, the n-gram table) are read a few rows a step, from this node's storage or another's
	const double read = (double)model->w.bytes;
	const uint64_t tensors = model->w.index.size();
	const ShardSpec s = spec;
	cpu.unlock();
	trim_memory();		// what the load used and freed goes back to the system
	if (fetching) {		// all of it come: no read from storage
		if (!fetched.get()) {
			failed(a.epoch);
			return;
		}
		hooks.fetched(a.shard);
	} else if (!shared->storage_wait(tensors, (uint64_t)read, device_ns() - t0, [&](uint64_t until) {
			   const uint64_t now = device_ns();
			   return until <= now || wait_ns(until - now, a.no);
		   }))		// the model file stands for the storage: its read is part of the storage's time
		return;			// a newer load
	logf("loaded shard {} (layers {}-{}, rows {}-{} of the head, {:.2f} GiB; the tables' rows read {}{}) in {:.1f} s",
	     a.shard, s.first, s.last, s.head_lo, s.head_hi, read / 1073741824.0,
	     !plan.layout.reads_tables(plan.layout.stage(a.shard))	    ? "nowhere"
	     : plan.layout.holds_tables(id, plan.layout.stage(a.shard)) ? "here"
								    : "from the nodes that hold them",
	     fetching ? "; read as it was fetched" : "", (device_ns() - t0) / 1e9);
	if (!told.empty())
		logf("products' costs: {}", told);
	hooks.loaded(a.epoch, true);
}

// the shard fetched from node from's storage, bytes of it (on a thread of its own, while the shard is read); false if
// it could not be, or a newer load was asked meanwhile, or the node is ending
bool ShardSlot::fetch(const Ask &a, double bytes)
{
	const uint64_t c0 = device_ns();
	const auto &[fip, fport] = plan.addr[a.from];
	if (!fetch_shard(fip, fport + fetch_port_offset, fetch_buf(plan.link, plan.set), a.shard, (uint64_t)bytes, tcp_timeout_ms / 1e3, *shared, [&] {
		    std::lock_guard<std::mutex> g(mu);
		    return stopping || stale(a.no);
	    })) {
		logf("could not fetch shard {} from node {} ({:.1f} s)", a.shard, a.from, (device_ns() - c0) / 1e9);
		return false;
	}
	logf("fetched shard {} from node {} ({:.2f} GiB) in {:.1f} s", a.shard, a.from, bytes / 1073741824.0,
	     (device_ns() - c0) / 1e9);
	return true;
}

// the shard could not be had: none is held, and the protocol is told
void ShardSlot::failed(uint32_t epoch_)
{
	cpu.lock();
	runner.reset();
	remote.reset();
	model.reset();
	cpu.unlock();
	hooks.loaded(epoch_, false);
}

}	// namespace runtime
