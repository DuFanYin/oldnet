#include "runtime/shard.h"

#include <chrono>
#include <cstdarg>

#include "runtime/fetch.h"
#include "runtime/mem.h"
#include "runtime/net.h"

ShardSlot::ShardSlot(const Plan &p, ggml_backend_t be_, Turns &cpu_, Hooks hooks_)
	: plan(p), be(be_), cpu(cpu_), hooks(std::move(hooks_))
{
	GgufModel g;
	g.open(plan.model);
	Hparams hp;
	hp.load(g);
	n_layer = hp.n_layer;
	n_vocab = g.get("output.weight").meta->ne[1];
	th = std::thread([this] { run(); });
}

ShardSlot::~ShardSlot()
{
	{
		std::lock_guard<std::mutex> g(mu);
		stopping = true;
	}
	cv.notify_all();
	th.join();
}

Slice ShardSlot::slice_of(int shard) const
{
	return shard_slice(plan.lay.G, plan.lay.P, plan.lay.stage(shard), plan.lay.rank(shard), n_layer, n_vocab);
}

void ShardSlot::load(int shard, int from, uint32_t epoch_, bool stored, std::function<bool()> ready)
{
	{
		std::lock_guard<std::mutex> g(mu);
		asked = Ask{ shard, from, epoch_, stored, std::move(ready), ++newest };
	}
	cv.notify_all();
}

void ShardSlot::logf(const char *fmt, ...)
{
	va_list ap, aq;
	va_start(ap, fmt);
	va_copy(aq, ap);
	const int n = vsnprintf(nullptr, 0, fmt, ap);
	va_end(ap);
	std::string buf(n > 0 ? n : 0, '\0');
	vsnprintf(buf.data(), buf.size() + 1, fmt, aq);
	va_end(aq);
	hooks.log(buf);
}

bool ShardSlot::wait_ns(uint64_t ns, uint64_t no)
{
	std::unique_lock<std::mutex> g(mu);
	return !cv.wait_for(g, std::chrono::nanoseconds(ns), [&] { return stopping || stale(no); });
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
	const uint64_t t0 = now_ns();
	cpu.lock();
	runner.reset();
	model.reset();
	epoch = a.epoch;
	if (!a.stored && a.from < 0) {	// nothing to read it from
		cpu.unlock();
		failed(a.epoch);
		return;
	}
	slice = slice_of(a.shard);
	model = std::make_unique<Model>();
	model->load(plan.model, slice, true);
	runner = std::make_unique<Runner>(*model, be);
	runner->pad.dev = plan.dev;
	const uint64_t c0 = now_ns();
	runner->pad.calibrate(be, plan.lay.set.chunk_len);	// a product's compute (model/pad.h)
	const std::string costs = runner->pad.on() ? runner->pad.costs.str() : "";
	const uint64_t calibrated = now_ns() - c0;
	if (plan.graph_cap >= 0)
		runner->graph_cap = (size_t)plan.graph_cap;
	// the shard in storage, and what of it is read at load: its tables (tables.h: the token embeddings,
	// the n-gram table) are read a few rows a token, so they are fetched but not read now; a read a tensor
	const double tables = (double)model->table_bytes(), read = (double)model->w.bytes, bytes = read + tables;
	const uint64_t tensors = model->w.index.size();
	const Slice s = slice;
	cpu.unlock();
	trim_memory();		// what the load used and freed goes back to the system
	// the model file stands for the storage: its read is part of the storage's time, counted from
	// when the shard is there to read (after a fetch)
	const uint64_t read_took = now_ns() - t0;
	uint64_t r0 = t0;		// when the shard was there to read
	if (!a.stored) {		// fetched from another node's storage first (fetch.h)
		if (!fetch(a, bytes, tables)) {
			failed(a.epoch);
			return;
		}
		r0 = now_ns() - read_took;
		hooks.fetched(a.shard);
	}
	const uint64_t want = plan.dev.storage.ns(tensors, (uint64_t)read);
	if (want > read_took && !wait_ns(want - read_took, a.no))
		return;			// a newer load
	logf("loaded shard %d (layers %d-%d, rows %lld-%lld of the head, %.2f GiB, and %.2f GiB of tables read by rows) "
	     "in %.1f s", a.shard, s.first, s.last, (long long)s.head_lo, (long long)s.head_hi, read / 1073741824.0,
	     tables / 1073741824.0, (now_ns() - r0) / 1e9);
	if (!costs.empty())
		logf("products calibrated in %.2f s, the host's in its cache: %s", calibrated / 1e9, costs.c_str());
	hooks.loaded(a.epoch, true);
}

// the shard fetched from node from's storage (as many bytes as the shard's); false if it could not be,
// or a newer load was asked meanwhile
bool ShardSlot::fetch(const Ask &a, double bytes, double tables)
{
	const uint64_t c0 = now_ns();
	const auto &[fip, fport] = plan.addr[a.from];
	if (!fetch_shard(fip, fport + FETCH_PORT_OFFSET, a.shard, (uint64_t)bytes, TCP_TIMEOUT_MS / 1e3, [&] {
		    std::lock_guard<std::mutex> g(mu);
		    return stopping || stale(a.no);
	    })) {
		logf("could not fetch shard %d from node %d (%.1f s)", a.shard, a.from, (now_ns() - c0) / 1e9);
		return false;
	}
	logf("fetched shard %d from node %d (%.2f GiB, %.2f GiB of it tables) in %.1f s", a.shard, a.from,
	     bytes / 1073741824.0, tables / 1073741824.0, (now_ns() - c0) / 1e9);
	return true;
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
