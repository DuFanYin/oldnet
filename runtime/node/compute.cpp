#include "runtime/node/compute.h"

#include <algorithm>
#include <cstdarg>
#include <cstring>

#include "protocol/reduce.h"
#include "ggml-cpu.h"
#include "runtime/log.h"

using namespace device;
using namespace model;
using namespace protocol;

namespace runtime {

RealCompute::RealCompute(const RunPlan &p, int id_, Loop &l, Endpoint &n, DiskStorage &d)
	: plan(p), id(id_), loop(l), net(n), disk(d), backend(p.threads),
	  slot(p, id_, backend.be, cpu,
	       { [this](const std::string &s) { logf("{}", s); },
		 [this](uint32_t epoch, bool ok) { later([epoch, ok](Node &k) { k.loaded(device_ns(), epoch, ok); }); },
		 [this](int shard) {
			 later([this, shard](Node &k) {
				 disk.add_shard(shard);
				 k.stored(device_ns(), shard);
			 });
		 } })
{
	slot.shared = &n.device.shared;
	head_th = std::thread([this] { heads(); });
}

// Every request's thread ends: what it was asked is left (a step under way stops at its next
// all-reduce), its KV cache forgotten. Then the shard's thread (slot), then the backend. What they post
// to the loop is not run.
RealCompute::~RealCompute()
{
	slot.stop();		// a load under way lets the CPU go (the requests' threads may wait for it)
	{
		std::lock_guard<std::mutex> g(head_mu);
		head_stop = true;
	}
	head_cv.notify_all();
	head_th.join();
	for (auto &[k, c] : requests) {
		push(*c, ComputeOp(ComputeOp::Kind::forget), true);
		dying.push_back(c);
	}
	requests.clear();
	for (auto &c : dying)
		c->th.join();
	dying.clear();
}

// ---------------------------------------------------------------- the loop's side

std::shared_ptr<RealCompute::RequestThread> RealCompute::request_of(uint32_t c)
{
	auto it = requests.find(c);
	if (it != requests.end())
		return it->second;
	auto cv = std::make_shared<RequestThread>();
	cv->id = c;
	cv->th = std::thread([this, cv] { run(cv); });
	requests[c] = cv;
	return cv;
}

void RealCompute::push(RequestThread &c, ComputeOp &&op, bool cut)
{
	op.no = ++op_no;
	{
		std::lock_guard<std::mutex> g(c.mu);
		if (cut)
			c.cut = op.no;
		c.ops.push_back(std::move(op));
	}
	c.cv.notify_all();
}

// the threads of requests forgotten that are done
void RealCompute::reap()
{
	for (size_t i = 0; i < dying.size();)
		if (dying[i]->finished) {
			dying[i]->th.join();
			dying[i] = dying.back();
			dying.pop_back();
		} else
			i++;
}

void RealCompute::compute(StepJob &&j)
{
	reap();
	auto c = request_of(j.request_id);
	ComputeOp op(ComputeOp::Kind::step);
	op.job = std::move(j);
	push(*c, std::move(op), false);
}

void RealCompute::head(uint32_t request_id, int32_t step, std::vector<char> &&input)
{
	{
		std::lock_guard<std::mutex> g(head_mu);
		head_jobs.push_back(HeadJob{ request_id, step, asked_epoch, std::move(input) });
	}
	head_cv.notify_all();
}

void RealCompute::forget(uint32_t request_id)
{
	reap();
	auto it = requests.find(request_id);
	if (it == requests.end())
		return;
	push(*it->second, ComputeOp(ComputeOp::Kind::forget), true);
	dying.push_back(it->second);
	requests.erase(it);
}

void RealCompute::snapshot(uint32_t request_id, uint32_t kv_cache_version)
{
	ComputeOp op(ComputeOp::Kind::snapshot);
	op.kv_cache_version = kv_cache_version;
	push(*request_of(request_id), std::move(op), false);
}

void RealCompute::restore(uint32_t request_id, uint32_t kv_cache_version, int32_t n_past, std::vector<char> &&blob)
{
	ComputeOp op(ComputeOp::Kind::restore);
	op.kv_cache_version = kv_cache_version;
	op.n_past = n_past;
	op.blob = std::move(blob);
	push(*request_of(request_id), std::move(op), true);
}

// What the protocol gives the step waiting at an all-reduce: taken if the step waits at it (request_id's, of that KV cache,
// step and all-reduce) and has neither its sum nor the partial sums yet, a slice if it has none to add yet; the step
// woken
void RealCompute::allreduce_in(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, AllreduceInput &&in)
{
	auto it = requests.find(request_id);
	if (it == requests.end())
		return;
	RequestThread &c = *it->second;
	{
		std::lock_guard<std::mutex> g(c.mu);
		std::optional<AllreduceInput> &to = in.what == AllreduceInput::Kind::slice ? c.slice : c.given;
		if (!c.waiting || c.given || c.w_kv_cache_version != kv_cache_version || c.w_step != step || c.w_allreduce != allreduce || to)
			return;
		to = std::move(in);
	}
	c.cv.notify_all();
}

const std::vector<AllreduceBytes> &RealCompute::allreduce_bytes(int g) const
{
	return slot.allreduce_bytes.at((size_t)g);
}

AllreduceBytes RealCompute::handoff_bytes(int g) const
{
	return slot.handoff_bytes.at((size_t)g);
}

void RealCompute::load(int shard, int from, uint32_t load_epoch_)
{
	reap();
	asked_epoch = load_epoch_;
	for (auto &[k, c] : requests) {
		push(*c, ComputeOp(ComputeOp::Kind::forget), true);
		dying.push_back(c);
	}
	requests.clear();
	slot.load(shard, from, load_epoch_, disk.holds(shard), [wait_for = dying] {
		for (const auto &c : wait_for)
			if (!c->finished)
				return false;
		return true;
	});
}

// ---------------------------------------------------------------- the head's thread

// The head's rows asked, one at a time: each with the CPU, on the shard of the load epoch it was asked in (none if
// another is loaded or loading now: the protocol has dropped what it asked of the shard before), the best of them to the
// protocol (head_made)
void RealCompute::heads()
{
	for (;;) {
		HeadJob h;
		{
			std::unique_lock<std::mutex> g(head_mu);
			head_cv.wait(g, [&] { return head_stop || !head_jobs.empty(); });
			if (head_stop)
				return;
			h = std::move(head_jobs.front());
			head_jobs.pop_front();
		}
		cpu.lock(CpuTurns::claim(1, h.request_id));
		std::vector<char> best;
		const uint32_t epoch = slot.epoch;
		if (slot.runner && epoch == h.load_epoch && slot.model->shard.has_head)
			best = head_best((const float *)h.input.data(), h.input.size() / sizeof(float), h.request_id, h.step);
		cpu.unlock();
		if (!best.empty())
			later([epoch, h = std::move(h), best = std::move(best)](Node &k) mutable {
				k.head_made(device_ns(), epoch, h.request_id, h.step, std::move(best));
			});
	}
}

std::vector<char> RealCompute::head_best(const float *input, size_t floats, uint32_t request_id, int32_t step)
{
	const Hparams &hp = slot.model->hp;
	if (floats != (size_t)hp.n_embd) {
		logf("WRONG: request {} step {}: the head's input of {} floats, not {}", request_id, step, floats, hp.n_embd);
		return {};
	}
	std::vector<float> logits;
	slot.runner->head(input, 1, logits);
	const int rows = (int)(slot.model->shard.head_hi - slot.model->shard.head_lo);
	if ((int)logits.size() != rows) {
		logf("WRONG: request {} step {}: {} logits for {} rows", request_id, step, logits.size(), rows);
		return {};
	}
	int i = 0;
	slot.runner->outside([&] {	// the best of them: work of the head's, after its graph
		i = greedy(logits.data(), rows);
		return (uint64_t)rows * sizeof(float);
	});
	const int32_t token = (int32_t)(slot.model->shard.head_lo + i);
	std::vector<char> best(8);
	memcpy(best.data(), &token, 4);
	memcpy(best.data() + 4, &logits[i], 4);
	return best;
}

// ---------------------------------------------------------------- a request's thread

void RealCompute::run(std::shared_ptr<RequestThread> cp)
{
	RequestThread &c = *cp;
	struct Own {
		std::unique_ptr<CpuBackend> &be;
		~Own() { be.reset(); }
	} own{ c.be };
	if (plan.threads == 1)	// its steps let the CPU go mid-graph (CpuTurn)
		c.be = std::make_unique<CpuBackend>(1);
	for (;;) {
		ComputeOp op;
		{
			std::unique_lock<std::mutex> g(c.mu);
			c.cv.wait(g, [&] { return !c.ops.empty(); });
			op = std::move(c.ops.front());
			c.ops.pop_front();
			if (op.no < c.cut)	// asked before a forget, restore or load
				continue;
		}
		c.claim = CpuTurns::claim(op.kind == ComputeOp::Kind::step ? op.job.T : 1, c.id);
		cpu.lock(c.claim);
		bool cut;
		{
			std::lock_guard<std::mutex> g(c.mu);
			cut = op.no < c.cut;	// or while it waited for the CPU
		}
		if (cut) {
			cpu.unlock();
			continue;
		}
		if (op.kind == ComputeOp::Kind::forget) {
			c.kv_cache.reset();	// its graphs go with it (KvCacheWatch)
			note_graphs();
			cpu.unlock();
			c.finished = true;
			return;
		}
		if (!slot.runner) {	// no shard: nothing to compute on
			cpu.unlock();
			continue;
		}
		const uint32_t load_epoch_ = slot.epoch;
		if (!c.kv_cache) {
			c.kv_cache = std::make_unique<KvCache>();
			c.kv_cache->init(*slot.model, backend.be, plan.set.n_ctx);
		}
		if (op.kind == ComputeOp::Kind::step) {
			step(c, op);
			note_graphs();
			cpu.unlock();
		} else if (op.kind == ComputeOp::Kind::snapshot) {	// the device's CPU and memory: the KV cache read, the bytes written
			std::vector<char> blob;
			slot.runner->outside([&] {
				c.kv_cache->save(blob);
				return 2 * (uint64_t)blob.size();
			});
			const int32_t n_past = c.kv_cache->n_past;
			cpu.unlock();
			later([load_epoch_, request_id = c.id, kv_cache_version = op.kv_cache_version, n_past, blob = std::move(blob)](Node &k) mutable {
				k.snapshot_ready(device_ns(), load_epoch_, request_id, kv_cache_version, n_past, std::move(blob));
			});
		} else {		// RESTORE
			const int32_t at = KvCache::n_past_of(op.blob.data(), op.blob.size());
			if (!c.kv_cache->fits(op.blob.data(), op.blob.size()) || at != op.n_past) {
				logf("WRONG: request {}: {} bytes at {} to restore at {}, not a KV cache of this shard", c.id,
				     op.blob.size(), at, op.n_past);
				c.kv_cache.reset();
				kv_cache_lost(load_epoch_, c.id, op.kv_cache_version);
			} else
				slot.runner->outside([&] {
					c.kv_cache->load(op.blob.data(), op.blob.size());
					return 2 * (uint64_t)op.blob.size();
				});
			cpu.unlock();
		}
	}
}

// Wait at an all-reduce, the CPU held: the partial sum to the protocol (own: its first bytes that are its own, not
// added; the head's best all of it; added, the bytes of each partial sum that are added: at the stage before's handoff
// this node gives none of its own, and they are the handoff's), the CPU given up, the sum or the partial sums taken (or
// the step left: false), the CPU taken again.
bool RealCompute::wait_sum(RequestThread &c, uint64_t no, uint32_t load_epoch_, const StepJob &j, uint32_t allreduce, std::vector<char> &&partial_,
			   size_t own, size_t added, SizedAllreduceInput &out, uint64_t &cpu_ns)
{
	own = std::min(own, partial_.size());
	out.added = added;
	{
		std::lock_guard<std::mutex> g(c.mu);
		if (no < c.cut)
			return false;
		c.waiting = true;
		c.given.reset();
		c.slice.reset();
		c.w_kv_cache_version = j.kv_cache_version;
		c.w_step = j.step;
		c.w_allreduce = allreduce;
	}
	later([load_epoch_, request_id = c.id, kv_cache_version = j.kv_cache_version, step = j.step, allreduce, own, p = std::move(partial_)](Node &k) mutable {
		k.partial_out(device_ns(), load_epoch_, request_id, kv_cache_version, step, allreduce, std::move(p), own);
	});
	cpu.unlock();
	bool got;
	for (;;) {
		std::vector<std::vector<char>> slices;
		uint32_t slice;
		{
			std::unique_lock<std::mutex> g(c.mu);
			c.cv.wait(g, [&] { return c.given || c.slice || no < c.cut; });
			if (c.given || no < c.cut) {
				got = c.given.has_value();
				if (got)
					out.in = std::move(*c.given);
				c.waiting = false;
				c.given.reset();
				c.slice.reset();
				break;
			}
			slices = std::move(c.slice->parts);
			slice = c.slice->slice;
			c.slice.reset();
		}
		// a slice of the partial sums: added with the CPU held, as the node's work, and given back; the step waits on
		const uint64_t c0 = device_ns();
		cpu.lock(c.claim);
		cpu_ns += device_ns() - c0;
		std::vector<char> s;
		slot.runner->outside([&] {
			s = slice_sum(c, j, allreduce, slice_of(out.added, (int)slice, plan.layout.P).size, std::move(slices));
			return (uint64_t)(plan.layout.P + 1) * s.size();	// the slices read, the sum written
		});
		cpu.unlock();
		if (!s.empty())
			later([load_epoch_, request_id = c.id, kv_cache_version = j.kv_cache_version, step = j.step, allreduce, s = std::move(s)](Node &k) mutable {
				k.sum_out(device_ns(), load_epoch_, request_id, kv_cache_version, step, allreduce, std::move(s));
			});
	}
	const uint64_t c0 = device_ns();
	cpu.lock(c.claim);
	cpu_ns += device_ns() - c0;
	return got;
}

// A slice of the partial sums added as sum_of adds them: that slice of the sum, its own rank's own bytes before it
// (empty: they cannot be added, logged). added: the slice's bytes of what is added
std::vector<char> RealCompute::slice_sum(const RequestThread &c, const StepJob &j, uint32_t allreduce, size_t added, std::vector<std::vector<char>> &&slices)
{
	std::string why;
	std::vector<char> s = reduce_floats(slices, added, why);
	if (s.empty())
		logf("WRONG: request {} step {} all-reduce {}: a slice: {}", c.id, j.step, allreduce, why);
	return s;
}

// The all-reduce's sum: as given, or the partial sums given added (reduce_floats, the head's argmax_of), and then given back to the
// protocol (empty: they cannot be added, logged)
std::vector<char> RealCompute::sum_of(const RequestThread &c, uint32_t load_epoch_, const StepJob &j, uint32_t allreduce, bool head, SizedAllreduceInput &&given)
{
	if (given.in.what == AllreduceInput::Kind::sum)
		return std::move(given.in.sum);
	std::vector<std::vector<char>> &parts = given.in.parts;
	std::string why;
	std::vector<char> s = head ? argmax_of(parts, why) : reduce_floats(parts, given.added, why);
	if (s.empty()) {
		logf("WRONG: request {} step {} all-reduce {}: {}", c.id, j.step, allreduce, why);
		return s;
	}
	later([load_epoch_, request_id = c.id, kv_cache_version = j.kv_cache_version, step = j.step, allreduce, s2 = s](Node &k) mutable {
		k.sum_out(device_ns(), load_epoch_, request_id, kv_cache_version, step, allreduce, std::move(s2));
	});
	return s;
}

// the model's handoff, as the protocol numbers it
static_assert(model::handoff_number == protocol::handoff_allreduce);

// A step, the CPU held: its input taken, computed, its result handed back to the protocol
void RealCompute::step(RequestThread &c, ComputeOp &op)
{
	const StepJob &j = op.job;
	const uint32_t load_epoch_ = slot.epoch;
	StepInput in;
	if (!take_input(c, j, load_epoch_, in))
		return;
	StepResult d;
	StepTimeBreakdown spent;
	if (!compute_step(c, op.no, j, load_epoch_, in, d, spent))
		return;
	hand_back(c, j, load_epoch_, std::move(d), spent);
}

// The step's input: its tokens, and the hidden state of the stage before unless the shard is of stage 0, at the
// state's position (false: not, logged, and the protocol told the KV cache is gone)
bool RealCompute::take_input(const RequestThread &c, const StepJob &j, uint32_t load_epoch_, StepInput &in)
{
	const KvCache &kv = *c.kv_cache;
	const Hparams &hp = slot.model->hp;
	const ShardSpec &spec = slot.spec;
	if (kv.n_past != j.pos) {
		logf("WRONG: request {} step {} given at {}, the KV cache is at {}", c.id, j.step, j.pos, kv.n_past);
		kv_cache_lost(load_epoch_, c.id, j.kv_cache_version);
		return false;
	}
	const size_t hidden_bytes = (size_t)handed_floats(hp, plan.layout.P) * j.T * sizeof(float);
	if ((int)j.tokens.size() != j.T || (spec.first > 0 && j.hidden.size() != hidden_bytes)) {
		logf("WRONG: request {} step {}: {} tokens for {}, {} bytes of input", c.id, j.step, j.tokens.size(), j.T,
		     j.hidden.size());
		kv_cache_lost(load_epoch_, c.id, j.kv_cache_version);
		return false;
	}
	in.tokens = j.tokens.data();
	in.hidden = spec.first > 0 ? (const float *)j.hidden.data() : nullptr;
	in.T = j.T;
	in.again = j.again;
	in.next = j.next.empty() ? nullptr : j.next.data();
	in.next_T = (int)j.next.size();
	return true;
}

// The step computed on the shard, the CPU let go at its all-reduces and mid-graph: what it gives the protocol (the
// hidden state for the next stage, or at the last stage the head's input and the step's token: the best of every
// shard's rows of the head, at one more all-reduce) and where its time went (false: left at an all-reduce, or no token)
bool RealCompute::compute_step(RequestThread &c, uint64_t no, const StepJob &j, uint32_t load_epoch_, StepInput &in, StepResult &d, StepTimeBreakdown &spent)
{
	const bool last = slot.model->shard.has_head_mix, final = last && j.final;
	struct Ex : Communicator {
		RealCompute &rc;
		RequestThread &c;
		uint64_t no;
		uint32_t load_epoch;
		const StepJob &j;
		StepTimeBreakdown &spent;
		bool bad = false;	// a sum not of this all-reduce: the step is left
		SizedAllreduceInput given;
		Ex(RealCompute &rc_, RequestThread &c_, uint64_t no_, uint32_t load_epoch_, const StepJob &j_, StepTimeBreakdown &spent_)
			: rc(rc_), c(c_), no(no_), load_epoch(load_epoch_), j(j_), spent(spent_) {}
		size_t own = 0;		// the partial sum's own floats
		bool handed = false;	// what the stage hands on is given
		bool sum(uint32_t number, std::vector<float> &v, size_t own_) override
		{
			own = own_;
			std::vector<char> p((const char *)v.data(), (const char *)(v.data() + v.size()));
			const size_t added = (v.size() - own) * sizeof(float);
			const uint64_t w0 = device_ns();
			const bool ok = rc.wait_sum(c, no, load_epoch, j, number, std::move(p), own * sizeof(float), added, given, spent.cpu_waited);
			spent.waited += device_ns() - w0;
			return ok;
		}
		// the stage before's handoff: nothing of its own, its partial sums of the value's size (finish adds them)
		bool handed_sum(std::vector<float> &v) override
		{
			own = 0;
			const uint64_t w0 = device_ns();
			const bool ok = rc.wait_sum(c, no, load_epoch, j, handoff_allreduce, {}, 0, v.size() * sizeof(float), given, spent.cpu_waited);
			spent.waited += device_ns() - w0;
			return ok;
		}
		void hand_on(const std::vector<float> &h) override
		{
			handed = true;
			rc.later([load_epoch = load_epoch, request_id = c.id, kv_cache_version = j.kv_cache_version, step = j.step,
				  b = std::vector<char>((const char *)h.data(), (const char *)(h.data() + h.size()))](Node &k) mutable {
				k.hidden_out(device_ns(), load_epoch, request_id, kv_cache_version, step, std::move(b));
			});
		}
		void give(std::vector<float> &&p) override
		{
			rc.later([load_epoch = load_epoch, request_id = c.id, kv_cache_version = j.kv_cache_version, step = j.step,
				  b = std::vector<char>((const char *)p.data(), (const char *)(p.data() + p.size()))](Node &k) mutable {
				k.partial_out(device_ns(), load_epoch, request_id, kv_cache_version, step, handoff_allreduce, std::move(b), 0);
			});
		}
		bool finish(uint32_t number, std::vector<float> &v) override	// the CPU held, padded
		{
			const std::vector<char> s = rc.sum_of(c, load_epoch, j, number, false, std::move(given));
			const size_t want = (v.size() + (size_t)(rc.plan.layout.P - 1) * own) * sizeof(float);	// every node's own
			if (s.size() != want) {
				if (!s.empty())
					rc.logf("WRONG: request %u step %d: a sum of %zu bytes for %zu", c.id, j.step, s.size(), want);
				bad = true;
				return false;
			}
			v.resize(want / sizeof(float));
			memcpy(v.data(), s.data(), s.size());
			return true;
		}
	} ex(*this, c, no, load_epoch_, j, spent);
	// mid-graph, the CPU to a step to go first (CpuTurns::outranked), on the request's own backend
	struct Mid final : CpuTurn {
		CpuTurns &cpu;
		StepTimeBreakdown &spent;
		Mid(CpuTurns &cpu_, StepTimeBreakdown &spent_) : cpu(cpu_), spent(spent_) {}
		bool wanted() override { return cpu.outranked(); }
		void give() override
		{
			const uint64_t w0 = device_ns();
			cpu.yield();
			const uint64_t w = device_ns() - w0;
			spent.waited += w;
			spent.cpu_waited += w;
		}
	} mid(cpu, spent);
	mid.be = c.be ? c.be->be : nullptr;
	in.skip_head = !final;
	in.turn = c.be ? &mid : nullptr;
	StepOutput out;
	spent.start = device_ns();
	slot.runner->step(*c.kv_cache, in, out, plan.layout.P > 1 ? &ex : nullptr);
	if (out.left) {		// left at an all-reduce, or its rows not had: the KV cache is half written
		c.kv_cache.reset();
		if (ex.bad)	// not for a forget, restore or load: the protocol has gone on from it
			kv_cache_lost(load_epoch_, c.id, j.kv_cache_version);
		if (slot.rows_lost()) {	// none of the nodes that hold the tables gave them (rows.h): the shard
					// cannot be computed here, as one whose load failed (the protocol goes back
					// to its home shard, and the coordinator puts another node on this one)
			logf("request {} step {}: the tables' rows could not be had: the shard cannot be computed here",
			     c.id, j.step);
			kv_cache_lost(load_epoch_, c.id, j.kv_cache_version);
			later([load_epoch_](Node &k) { k.loaded(device_ns(), load_epoch_, false); });
		}
		return false;
	}
	spent.step = out.times;
	if (!last && !ex.handed)	// what it hands on, made at the step's end (with a handoff, given as it was made)
		ex.hand_on(out.hidden);
	else if (final) {
		// the head's input to the protocol at once (every other shard's rows take it), then this shard's rows of it
		later([load_epoch_, request_id = c.id, kv_cache_version = j.kv_cache_version, step = j.step,
		       e = std::vector<char>((const char *)out.head_input.data(), (const char *)(out.head_input.data() + out.head_input.size()))](
			      Node &k) mutable { k.hidden_out(device_ns(), load_epoch_, request_id, kv_cache_version, step, std::move(e)); });
		std::vector<char> p = head_best(out.head_input.data(), out.head_input.size(), c.id, j.step);
		if (p.empty()) {
			kv_cache_lost(load_epoch_, c.id, j.kv_cache_version);
			return false;
		}
		int32_t token;
		memcpy(&token, p.data(), 4);
		if (plan.layout.S > 1) {	// every shard's best: one more all-reduce, the head's
			const uint64_t w0 = device_ns();
			SizedAllreduceInput given;
			const bool ok = wait_sum(c, no, load_epoch_, j, head_allreduce, std::move(p), 8, 0, given, spent.cpu_waited);
			spent.waited += device_ns() - w0;
			if (!ok)
				return false;
			const std::vector<char> s = sum_of(c, load_epoch_, j, head_allreduce, true, std::move(given));
			if (s.size() != 8) {
				if (!s.empty())
					logf("WRONG: request {} step {}: the head's sum of {} bytes", c.id, j.step, s.size());
				c.kv_cache.reset();
				kv_cache_lost(load_epoch_, c.id, j.kv_cache_version);
				return false;
			}
			memcpy(&token, s.data(), 4);
		}
		d.has_token = true;
		d.token = token;
	}
	return true;
}

// The step's result handed back to the protocol, its time counted
void RealCompute::hand_back(const RequestThread &c, const StepJob &j, uint32_t load_epoch_, StepResult &&d, const StepTimeBreakdown &spent)
{
	StepCounts &tm = times[j.T > 1];
	tm.steps++;
	tm.tokens += (uint64_t)j.T;
	tm.allreduce_ns += spent.waited - spent.cpu_waited;
	tm.cpu_ns += spent.cpu_waited;
	tm.compute_ns += device_ns() - spent.start - spent.waited;
#define X(n) tm.n += spent.step.n;
	STEP_TIMES_COUNTED(X)
#undef X
	later([load_epoch_, request_id = c.id, kv_cache_version = j.kv_cache_version, stp = j.step, d = std::move(d)](Node &k) mutable {
		k.done(device_ns(), load_epoch_, request_id, kv_cache_version, stp, std::move(d));
	});
}

void RealCompute::note_graphs()
{
	if (!slot.runner)
		return;
	const GraphStats g = slot.runner->graph_stats();
	std::lock_guard<std::mutex> l(graphs_mu);
	graphs = g;
}

std::string RealCompute::counts_line() const
{
	GraphStats g;
	{
		std::lock_guard<std::mutex> l(graphs_mu);
		g = graphs;
	}
	CountsLine l("steps");
	l.add(times[0], "decode_");
	l.add(times[1], "prompt_");
	l.add(g, "graphs_");
	return l.s;
}

}	// namespace runtime
