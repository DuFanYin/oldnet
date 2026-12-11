#include "runtime/compute.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstring>

#include "ggml-cpu.h"
#include "model/util.h"
#include "runtime/fetch.h"
#include "runtime/mem.h"

void RealCompute::Cpu::lock()
{
	std::unique_lock<std::mutex> g(mu);
	const uint64_t t = next++;
	cv.wait(g, [&] { return serving == t; });
}

void RealCompute::Cpu::unlock()
{
	{
		std::lock_guard<std::mutex> g(mu);
		serving++;
	}
	cv.notify_all();
}

RealCompute::RealCompute(const Plan &p, int id_, Loop &l, Endpoint &n, DiskStore &d)
	: plan(p), id(id_), loop(l), net(n), disk(d)
{
	GgufModel g;
	g.open(plan.model);
	Hparams hp;
	hp.load(g);
	n_layer = hp.n_layer;
	n_vocab = g.get("output.weight").meta->ne[1];
	be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, plan.threads);
}

RealCompute::~RealCompute()
{
	// the process ends: the threads are left as they are
}

void RealCompute::logf(const char *fmt, ...)
{
	char buf[512];
	int k = snprintf(buf, sizeof(buf), "node %d: ", id);
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf + k, sizeof(buf) - k, fmt, ap);
	va_end(ap);
	net.log(buf);
}

// ---------------------------------------------------------------- the loop's side

std::shared_ptr<RealCompute::RequestState> RealCompute::request_of(uint32_t c)
{
	auto it = requests.find(c);
	if (it != requests.end())
		return it->second;
	auto cv = std::make_shared<RequestState>();
	cv->id = c;
	cv->th = std::thread([this, cv] { run(cv); });
	requests[c] = cv;
	return cv;
}

void RealCompute::push(RequestState &c, Op &&op, bool cut)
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

void RealCompute::compute(Job &&j)
{
	reap();
	auto c = request_of(j.req_id);
	Op op(Op::STEP);
	op.job = std::move(j);
	push(*c, std::move(op), false);
}

void RealCompute::forget(uint32_t req_id)
{
	reap();
	auto it = requests.find(req_id);
	if (it == requests.end())
		return;
	push(*it->second, Op(Op::FORGET), true);
	dying.push_back(it->second);
	requests.erase(it);
}

void RealCompute::snapshot(uint32_t req_id, uint32_t state_version)
{
	Op op(Op::SNAPSHOT);
	op.state_version = state_version;
	push(*request_of(req_id), std::move(op), false);
}

void RealCompute::restore(uint32_t req_id, uint32_t state_version, int32_t n_past, std::vector<char> &&blob)
{
	Op op(Op::RESTORE);
	op.state_version = state_version;
	op.n_past = n_past;
	op.blob = std::move(blob);
	push(*request_of(req_id), std::move(op), true);
}

void RealCompute::sum_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<char> &&s)
{
	auto it = requests.find(req_id);
	if (it == requests.end())
		return;
	RequestState &c = *it->second;
	{
		std::lock_guard<std::mutex> g(c.mu);
		if (!c.waiting || c.has_sum || c.w_state_version != state_version || c.w_step != step || c.w_allreduce != allreduce)
			return;
		c.sum = std::move(s);
		c.has_sum = true;
	}
	c.cv.notify_all();
}

// An all-reduce's sum, the same on every node: partial sums added in rank order (add_partials, as the
// reference adds them); of the head's partial sums (the best token of each shard's rows and its logit), the
// one with the highest logit, the lower rank of equals. Partial sums of different sizes: none (the protocol
// asks for them again).
std::vector<char> RealCompute::sum(uint32_t req_id, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials)
{
	if (partials.empty())
		return {};
	const bool head = allreduce >= head_allreduces(slice_main);
	const size_t size = head ? 8 : partials[0].size();
	for (const auto &p : partials)
		if (p.size() != size || size % sizeof(float)) {
			logf("request %u step %d all-reduce %u: a partial sum of %zu bytes, not %zu", req_id, step, allreduce, p.size(), size);
			return {};
		}
	if (head) {
		size_t best = 0;
		for (size_t r = 1; r < partials.size(); r++) {
			float l, b;
			memcpy(&l, partials[r].data() + 4, 4);
			memcpy(&b, partials[best].data() + 4, 4);
			if (l > b)
				best = r;
		}
		return partials[best];
	}
	const size_t n = size / sizeof(float);
	std::vector<const float *> in;
	for (const auto &p : partials)
		in.push_back((const float *)p.data());
	if (plan.break_sum == 1)
		std::reverse(in.begin(), in.end());
	std::vector<char> out(size);
	float *v = (float *)out.data();
	add_partials(v, in, n);
	if (plan.break_sum == 2 && n)
		v[0] = nextafterf(v[0], INFINITY);
	return out;
}

void RealCompute::load(int shard, int from, uint32_t load_epoch_)
{
	reap();
	std::vector<std::shared_ptr<RequestState>> wait_for;
	for (auto &[k, c] : requests) {
		push(*c, Op(Op::FORGET), true);
		dying.push_back(c);
	}
	requests.clear();
	wait_for = dying;
	slice_main = slice_of(shard);
	net.join_group(plan.lay.stage(shard));
	const uint64_t no = ++load_no;
	const bool stored = disk.holds(shard);
	std::thread([this, shard, from, load_epoch_, no, stored, wait_for] { load_shard(shard, from, load_epoch_, no, stored, wait_for); }).detach();
}

// ---------------------------------------------------------------- the reading thread

void RealCompute::load_shard(int shard, int from, uint32_t load_epoch_, uint64_t no, bool stored,
			     std::vector<std::shared_ptr<RequestState>> wait_for)
{
	std::lock_guard<std::mutex> lm(load_mu);
	if (no != load_no)	// another was asked meanwhile
		return;
	for (auto &c : wait_for)
		while (!c->finished)
			sleep_ns(1000000);
	const uint64_t t0 = now_ns();
	cpu.lock();
	runner.reset();
	model.reset();
	load_epoch = load_epoch_;
	if (!stored && from < 0) {	// nothing to read it from
		cpu.unlock();
		load_failed(load_epoch_);
		return;
	}
	slice = slice_of(shard);
	model = std::make_unique<Model>();
	model->load(plan.model, slice, true);
	runner = std::make_unique<Runner>(*model, be);
	runner->pad.ops = plan.pad_ops;
	runner->pad.sw = plan.pad_sw;
	runner->pad.bw = plan.pad_bw;
	runner->pad.sleep = plan.pad_sleep;
	// the shard in storage, and what of it is read at load: the lazy tensors (the n-gram table, the
	// token embeddings) are read a few rows a token, so they are fetched but not read now
	const double bytes = (double)model->w.bytes, lazy = (double)model->w.lazy, read = bytes - lazy;
	cpu.unlock();
	trim_memory();		// what the load used and freed goes back to the system
	// the model file stands for the storage: its read is part of the storage's time, counted from
	// when the shard is there to read (after a fetch)
	const uint64_t read_took = now_ns() - t0;
	uint64_t r0 = t0;		// when the shard was there to read
	if (!stored) {			// fetched from another node's storage first (fetch.h)
		if (!fetch(shard, from, no, bytes, lazy)) {
			load_failed(load_epoch_);
			return;
		}
		r0 = now_ns() - read_took;
		later([this, shard](NodeProtocol &k) {
			disk.add_shard(shard);
			k.stored(now_ns(), shard);
		});
	}
	const uint64_t want = plan.storage_mbs > 0 ? (uint64_t)(read / (plan.storage_mbs * 1e6) * 1e9) : 0;
	if (want > read_took)
		sleep_ns(want - read_took);
	logf("loaded shard %d (layers %d-%d, rows %lld-%lld of the head, %.2f GiB, and %.2f GiB to read on demand) "
	     "in %.1f s", shard, slice.first, slice.last, (long long)slice.head_lo, (long long)slice.head_hi, read / 1073741824.0,
	     lazy / 1073741824.0, (now_ns() - r0) / 1e9);
	later([load_epoch_](NodeProtocol &k) { k.loaded(now_ns(), load_epoch_, true); });
}

// the shard fetched from node from's storage (as many bytes as the shard's); false if it could not be,
// or a newer load was asked meanwhile
bool RealCompute::fetch(int shard, int from, uint64_t no, double bytes, double lazy)
{
	const uint64_t c0 = now_ns();
	const auto &[fip, fport] = plan.addr[from];
	if (!fetch_shard(fip, fport + FETCH_PORT_OFFSET, shard, (uint64_t)bytes, TCP_TIMEOUT_MS / 1e3,
			[&] { return no != load_no; })) {
		logf("could not fetch shard %d from node %d (%.1f s)", shard, from, (now_ns() - c0) / 1e9);
		return false;
	}
	logf("fetched shard %d from node %d (%.2f GiB, %.2f GiB of it read on demand) in %.1f s", shard, from,
	     bytes / 1073741824.0, lazy / 1073741824.0, (now_ns() - c0) / 1e9);
	return true;
}

// the shard could not be had: none is held, and the protocol is told
void RealCompute::load_failed(uint32_t load_epoch_)
{
	cpu.lock();
	runner.reset();
	model.reset();
	cpu.unlock();
	later([load_epoch_](NodeProtocol &k) { k.loaded(now_ns(), load_epoch_, false); });
}

// ---------------------------------------------------------------- a request's thread

void RealCompute::run(std::shared_ptr<RequestState> cp)
{
	RequestState &c = *cp;
	for (;;) {
		Op op;
		{
			std::unique_lock<std::mutex> g(c.mu);
			c.cv.wait(g, [&] { return !c.ops.empty(); });
			op = std::move(c.ops.front());
			c.ops.pop_front();
			if (op.no < c.cut)	// asked before a forget, restore or load
				continue;
		}
		cpu.lock();
		bool cut;
		{
			std::lock_guard<std::mutex> g(c.mu);
			cut = op.no < c.cut;	// or while it waited for the CPU
		}
		if (cut) {
			cpu.unlock();
			continue;
		}
		if (op.kind == Op::FORGET) {
			if (c.st && runner)
				runner->forget(*c.st);
			c.st.reset();
			cpu.unlock();
			c.finished = true;
			return;
		}
		if (!runner) {		// no shard: nothing to compute on
			cpu.unlock();
			continue;
		}
		const uint32_t load_epoch_ = load_epoch;
		if (!c.st) {
			c.st = std::make_unique<State>();
			c.st->init(*model, be, plan.lay.set.ctx);
		}
		if (op.kind == Op::STEP) {
			step(c, op);
			cpu.unlock();
		} else if (op.kind == Op::SNAPSHOT) {
			std::vector<char> blob;
			c.st->save(blob);
			const int32_t n_past = c.st->n_past;
			cpu.unlock();
			later([load_epoch_, req_id = c.id, state_version = op.state_version, n_past, blob = std::move(blob)](NodeProtocol &k) mutable {
				k.snapshot_ready(now_ns(), load_epoch_, req_id, state_version, n_past, std::move(blob));
			});
		} else {		// RESTORE
			const int32_t at = State::n_past_of(op.blob.data(), op.blob.size());
			if (!c.st->fits(op.blob.data(), op.blob.size()) || at != op.n_past) {
				logf("WRONG: request %u: %zu bytes at %d to restore at %d, not a state of this shard", c.id,
				     op.blob.size(), at, op.n_past);
				runner->forget(*c.st);
				c.st.reset();
				lost(load_epoch_, c.id, op.state_version);
			} else
				c.st->load(op.blob.data(), op.blob.size());
			cpu.unlock();
		}
	}
}

// Wait at an all-reduce, the CPU held: the partial sum to the protocol, the CPU given up, the sum taken (or the step
// left: false), the CPU taken again.
bool RealCompute::wait_sum(RequestState &c, uint64_t no, uint32_t load_epoch_, const Job &j, uint32_t allreduce, std::vector<char> &&partial_,
			   std::vector<char> &out, uint64_t &cpu_ns)
{
	{
		std::lock_guard<std::mutex> g(c.mu);
		if (no < c.cut)
			return false;
		c.waiting = true;
		c.has_sum = false;
		c.w_state_version = j.state_version;
		c.w_step = j.step;
		c.w_allreduce = allreduce;
	}
	later([load_epoch_, req_id = c.id, state_version = j.state_version, step = j.step, allreduce, p = std::move(partial_)](NodeProtocol &k) mutable {
		k.partial_out(now_ns(), load_epoch_, req_id, state_version, step, allreduce, std::move(p));
	});
	cpu.unlock();
	bool got;
	{
		std::unique_lock<std::mutex> g(c.mu);
		c.cv.wait(g, [&] { return c.has_sum || no < c.cut; });
		got = c.has_sum;
		c.waiting = false;
		c.has_sum = false;
		out = std::move(c.sum);
	}
	const uint64_t c0 = now_ns();
	cpu.lock();
	cpu_ns += now_ns() - c0;
	return got;
}

void RealCompute::step(RequestState &c, Op &op)
{
	const Job &j = op.job;
	const uint32_t load_epoch_ = load_epoch;
	State &st = *c.st;
	const Hparams &hp = model->hp;
	if (st.n_past != j.pos) {
		logf("WRONG: request %u step %d given at %d, the state is at %d", c.id, j.step, j.pos, st.n_past);
		lost(load_epoch_, c.id, j.state_version);
		return;
	}
	const size_t hidden_bytes = (size_t)hp.n_embd * hp.hc * j.T * sizeof(float);
	if ((int)j.tokens.size() != j.T || (slice.first > 0 && j.hidden.size() != hidden_bytes)) {
		logf("WRONG: request %u step %d: %zu tokens for %d, %zu bytes of input", c.id, j.step, j.tokens.size(), j.T,
		     j.hidden.size());
		lost(load_epoch_, c.id, j.state_version);
		return;
	}
	const bool head = slice.head_lo < slice.head_hi, final = head && j.final;
	struct Ex : Exchange {
		RealCompute &rc;
		RequestState &c;
		uint64_t no;
		uint32_t load_epoch;
		const Job &j;
		int first;
		bool bad = false;	// a sum not of this all-reduce: the step is left
		uint64_t waited = 0;	// at the all-reduces, the CPU taken again after them included
		uint64_t cpu_waited = 0;	// ... of it, for the CPU
		Ex(RealCompute &rc_, RequestState &c_, uint64_t no_, uint32_t load_epoch_, const Job &j_, int first_)
			: rc(rc_), c(c_), no(no_), load_epoch(load_epoch_), j(j_), first(first_) {}
		bool sum(int il, int k, std::vector<float> &v) override
		{
			std::vector<char> p((const char *)v.data(), (const char *)(v.data() + v.size())), s;
			const uint64_t w0 = now_ns();
			const bool ok = rc.wait_sum(c, no, load_epoch, j, (uint32_t)(2 * (il - first) + k), std::move(p), s, cpu_waited);
			waited += now_ns() - w0;
			if (!ok)
				return false;
			if (s.size() != v.size() * sizeof(float)) {
				rc.logf("WRONG: request %u step %d: a sum of %zu bytes for %zu", c.id, j.step, s.size(),
					v.size() * sizeof(float));
				bad = true;
				return false;
			}
			memcpy(v.data(), s.data(), s.size());
			return true;
		}
	} ex(*this, c, op.no, load_epoch_, j, slice.first);
	StepIn in;
	in.tokens = j.tokens.data();
	in.hidden = slice.first > 0 ? (const float *)j.hidden.data() : nullptr;
	in.T = j.T;
	in.skip_head = !final;
	StepOut out;
	const uint64_t s0 = now_ns();
	runner->step(st, in, out, plan.lay.P > 1 ? &ex : nullptr);
	if (out.left) {		// left at an all-reduce: the state is half written
		runner->forget(st);
		c.st.reset();
		if (ex.bad)	// not for a forget, restore or load: the protocol has gone on from it
			lost(load_epoch_, c.id, j.state_version);
		return;
	}
	Done d;
	if (!head)
		d.hidden.assign((const char *)out.hidden.data(), (const char *)(out.hidden.data() + out.hidden.size()));
	else if (final) {
		const int rows = (int)(slice.head_hi - slice.head_lo);
		if ((int)out.logits.size() != rows) {
			logf("WRONG: request %u step %d: %zu logits for %d rows", c.id, j.step, out.logits.size(), rows);
			lost(load_epoch_, c.id, j.state_version);
			return;
		}
		const int i = greedy(out.logits.data(), rows);
		int32_t token = (int32_t)(slice.head_lo + i);
		if (plan.lay.P > 1) {	// the stage's best: one more all-reduce
			std::vector<char> p(8), s;
			memcpy(p.data(), &token, 4);
			memcpy(p.data() + 4, &out.logits[i], 4);
			const uint64_t w0 = now_ns();
			const bool ok = wait_sum(c, op.no, load_epoch_, j, head_allreduces(slice), std::move(p), s, ex.cpu_waited);
			ex.waited += now_ns() - w0;
			if (!ok)
				return;
			if (s.size() != 8) {
				logf("WRONG: request %u step %d: the head's sum of %zu bytes", c.id, j.step, s.size());
				runner->forget(st);
				c.st.reset();
				lost(load_epoch_, c.id, j.state_version);
				return;
			}
			memcpy(&token, s.data(), 4);
		}
		d.has_token = true;
		d.token = token;
	}
	StepTimes &tm = times[j.T > 1];
	tm.steps++;
	tm.tokens += (uint64_t)j.T;
	tm.allreduce_ns += ex.waited - ex.cpu_waited;
	tm.cpu_ns += ex.cpu_waited;
	tm.compute_ns += now_ns() - s0 - ex.waited;
	tm.late_ns += out.times.late;
	later([load_epoch_, req_id = c.id, state_version = j.state_version, stp = j.step, d = std::move(d)](NodeProtocol &k) mutable {
		k.done(now_ns(), load_epoch_, req_id, state_version, stp, std::move(d));
	});
}

std::string RealCompute::times_line() const
{
	const StepTimes &d = times[0], &p = times[1];
	char b[360];
	snprintf(b, sizeof(b),
		 "steps: decode %llu (computing %.3f s, at all-reduces %.3f s, for the CPU %.3f s); prompt %llu of %llu tokens "
		 "(computing %.3f s, at all-reduces %.3f s, for the CPU %.3f s); late %.3f s",
		 (unsigned long long)d.steps, d.compute_ns / 1e9, d.allreduce_ns / 1e9, d.cpu_ns / 1e9, (unsigned long long)p.steps,
		 (unsigned long long)p.tokens, p.compute_ns / 1e9, p.allreduce_ns / 1e9, p.cpu_ns / 1e9,
		 (d.late_ns + p.late_ns) / 1e9);
	return b;
}
