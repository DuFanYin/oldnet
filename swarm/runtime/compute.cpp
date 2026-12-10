#include "swarm/runtime/compute.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstring>

#include "ggml-cpu.h"
#include "model/util.h"
#include "swarm/runtime/copy.h"
#include "swarm/runtime/mem.h"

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

std::shared_ptr<RealCompute::Conv> RealCompute::conv_of(uint32_t c)
{
	auto it = convs.find(c);
	if (it != convs.end())
		return it->second;
	auto cv = std::make_shared<Conv>();
	cv->id = c;
	cv->th = std::thread([this, cv] { run(cv); });
	convs[c] = cv;
	return cv;
}

void RealCompute::push(Conv &c, Op &&op, bool cut)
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

// the threads of conversations forgotten that are done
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
	auto c = conv_of(j.conv);
	Op op(Op::STEP);
	op.job = std::move(j);
	push(*c, std::move(op), false);
}

void RealCompute::forget(uint32_t conv)
{
	reap();
	auto it = convs.find(conv);
	if (it == convs.end())
		return;
	push(*it->second, Op(Op::FORGET), true);
	dying.push_back(it->second);
	convs.erase(it);
}

void RealCompute::snapshot(uint32_t conv, uint32_t gen)
{
	Op op(Op::SNAPSHOT);
	op.gen = gen;
	push(*conv_of(conv), std::move(op), false);
}

void RealCompute::restore(uint32_t conv, uint32_t gen, int32_t n_past, std::vector<char> &&blob)
{
	Op op(Op::RESTORE);
	op.gen = gen;
	op.n_past = n_past;
	op.blob = std::move(blob);
	push(*conv_of(conv), std::move(op), true);
}

void RealCompute::sum_in(uint32_t conv, uint32_t gen, int32_t step, uint32_t sync, std::vector<char> &&s)
{
	auto it = convs.find(conv);
	if (it == convs.end())
		return;
	Conv &c = *it->second;
	{
		std::lock_guard<std::mutex> g(c.mu);
		if (!c.waiting || c.has_sum || c.w_gen != gen || c.w_step != step || c.w_sync != sync)
			return;
		c.sum = std::move(s);
		c.has_sum = true;
	}
	c.cv.notify_all();
}

// A sync's sum, the same on every node: partial sums added in rank order (add_parts, as the
// reference adds them); of the head's parts (the best token of each seat's rows and its logit), the
// one with the highest logit, the lower rank of equals. Parts of different sizes: none (the core
// asks for them again).
std::vector<char> RealCompute::sum(uint32_t conv, int32_t step, uint32_t sync, std::vector<std::vector<char>> &&parts)
{
	if (parts.empty())
		return {};
	const bool head = sync >= head_syncs(part_main);
	const size_t size = head ? 8 : parts[0].size();
	for (const auto &p : parts)
		if (p.size() != size || size % sizeof(float)) {
			logf("conversation %u step %d sync %u: a part of %zu bytes, not %zu", conv, step, sync, p.size(), size);
			return {};
		}
	if (head) {
		size_t best = 0;
		for (size_t r = 1; r < parts.size(); r++) {
			float l, b;
			memcpy(&l, parts[r].data() + 4, 4);
			memcpy(&b, parts[best].data() + 4, 4);
			if (l > b)
				best = r;
		}
		return parts[best];
	}
	const size_t n = size / sizeof(float);
	std::vector<const float *> in;
	for (const auto &p : parts)
		in.push_back((const float *)p.data());
	if (plan.break_sum == 1)
		std::reverse(in.begin(), in.end());
	std::vector<char> out(size);
	float *v = (float *)out.data();
	add_parts(v, in, n);
	if (plan.break_sum == 2 && n)
		v[0] = nextafterf(v[0], INFINITY);
	return out;
}

void RealCompute::load(int seat, int from, uint32_t ep)
{
	reap();
	std::vector<std::shared_ptr<Conv>> wait_for;
	for (auto &[k, c] : convs) {
		push(*c, Op(Op::FORGET), true);
		dying.push_back(c);
	}
	convs.clear();
	wait_for = dying;
	part_main = part_main_of(seat);
	net.join_group(plan.lay.group(seat));
	const uint64_t no = ++load_no;
	const bool stored = disk.holds(seat);
	std::thread([this, seat, from, ep, no, stored, wait_for] { load_share(seat, from, ep, no, stored, wait_for); }).detach();
}

// ---------------------------------------------------------------- the reading thread

void RealCompute::load_share(int seat, int from, uint32_t ep, uint64_t no, bool stored,
			     std::vector<std::shared_ptr<Conv>> wait_for)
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
	epoch = ep;
	if (!stored && from < 0) {	// nothing to read it from
		cpu.unlock();
		load_failed(ep);
		return;
	}
	part = part_main_of(seat);
	model = std::make_unique<Model>();
	model->load(plan.model, part, true);
	runner = std::make_unique<Runner>(*model, be);
	runner->pad.ops = plan.pad_ops;
	runner->pad.sw = plan.pad_sw;
	runner->pad.bw = plan.pad_bw;
	// the share in storage, and what of it is read at load: the lazy tensors (the n-gram table, the
	// token embeddings) are read a few rows a token, so they are copied but not read now
	const double bytes = (double)model->w.bytes, lazy = (double)model->w.lazy, read = bytes - lazy;
	cpu.unlock();
	trim_memory();		// what the load used and freed goes back to the system
	// the model file stands for the storage: its read is part of the storage's time, counted from
	// when the share is there to read (after a copy)
	const uint64_t read_took = now_ns() - t0;
	uint64_t r0 = t0;		// when the share was there to read
	if (!stored) {			// copied from another node's storage first (copy.h)
		if (!copy_in(seat, from, no, bytes, lazy)) {
			load_failed(ep);
			return;
		}
		r0 = now_ns() - read_took;
		later([this, seat](Core &k) {
			disk.add_seat(seat);
			k.stored(now_ns(), seat);
		});
	}
	const uint64_t want = plan.storage_mbs > 0 ? (uint64_t)(read / (plan.storage_mbs * 1e6) * 1e9) : 0;
	if (want > read_took)
		sleep_ns(want - read_took);
	logf("read seat %d's share (layers %d-%d, rows %lld-%lld of the head, %.2f GiB, and %.2f GiB to read on demand) "
	     "in %.1f s", seat, part.first, part.last, (long long)part.head_lo, (long long)part.head_hi, read / 1073741824.0,
	     lazy / 1073741824.0, (now_ns() - r0) / 1e9);
	later([ep](Core &k) { k.loaded(now_ns(), ep, true); });
}

// the share copied from node from's storage (as many bytes as the share's); false if it could not be,
// or a newer load was asked meanwhile
bool RealCompute::copy_in(int seat, int from, uint64_t no, double bytes, double lazy)
{
	const uint64_t c0 = now_ns();
	const auto &[fip, fport] = plan.addr[from];
	if (!copy_share(fip, fport + COPY_PORT_OFFSET, seat, (uint64_t)bytes, TCP_TIMEOUT_MS / 1e3,
			[&] { return no != load_no; })) {
		logf("could not copy seat %d's share from node %d (%.1f s)", seat, from, (now_ns() - c0) / 1e9);
		return false;
	}
	logf("copied seat %d's share from node %d (%.2f GiB, %.2f GiB of it read on demand) in %.1f s", seat, from,
	     bytes / 1073741824.0, lazy / 1073741824.0, (now_ns() - c0) / 1e9);
	return true;
}

// the share could not be had: none is held, and the core is told
void RealCompute::load_failed(uint32_t ep)
{
	cpu.lock();
	runner.reset();
	model.reset();
	cpu.unlock();
	later([ep](Core &k) { k.loaded(now_ns(), ep, false); });
}

// ---------------------------------------------------------------- a conversation's thread

void RealCompute::run(std::shared_ptr<Conv> cp)
{
	Conv &c = *cp;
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
		if (op.kind == Op::FORGET) {
			if (c.st && runner)
				runner->forget(*c.st);
			c.st.reset();
			cpu.unlock();
			c.finished = true;
			return;
		}
		if (!runner) {		// no share: nothing to compute on
			cpu.unlock();
			continue;
		}
		const uint32_t ep = epoch;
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
			later([ep, conv = c.id, gen = op.gen, n_past, blob = std::move(blob)](Core &k) mutable {
				k.snapshot_ready(now_ns(), ep, conv, gen, n_past, std::move(blob));
			});
		} else {		// RESTORE
			const int32_t at = State::n_past_of(op.blob.data(), op.blob.size());
			if (!c.st->fits(op.blob.data(), op.blob.size()) || at != op.n_past) {
				logf("WRONG: conversation %u: %zu bytes at %d to restore at %d, not a state of this seat", c.id,
				     op.blob.size(), at, op.n_past);
				runner->forget(*c.st);
				c.st.reset();
				lost(ep, c.id, op.gen);
			} else
				c.st->load(op.blob.data(), op.blob.size());
			cpu.unlock();
		}
	}
}

// Wait at a sync, the CPU held: the part to the core, the CPU given up, the sum taken (or the step
// left: false), the CPU taken again.
bool RealCompute::wait_sum(Conv &c, uint64_t no, uint32_t ep, const Job &j, uint32_t sync, std::vector<char> &&part_,
			   std::vector<char> &out, uint64_t &cpu_ns)
{
	{
		std::lock_guard<std::mutex> g(c.mu);
		if (no < c.cut)
			return false;
		c.waiting = true;
		c.has_sum = false;
		c.w_gen = j.gen;
		c.w_step = j.step;
		c.w_sync = sync;
	}
	later([ep, conv = c.id, gen = j.gen, step = j.step, sync, p = std::move(part_)](Core &k) mutable {
		k.part_out(now_ns(), ep, conv, gen, step, sync, std::move(p));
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

void RealCompute::step(Conv &c, Op &op)
{
	const Job &j = op.job;
	const uint32_t ep = epoch;
	State &st = *c.st;
	const Hparams &hp = model->hp;
	if (st.n_past != j.pos) {
		logf("WRONG: conversation %u step %d given at %d, the state is at %d", c.id, j.step, j.pos, st.n_past);
		lost(ep, c.id, j.gen);
		return;
	}
	const size_t hidden_bytes = (size_t)hp.n_embd * hp.hc * j.T * sizeof(float);
	if ((int)j.tokens.size() != j.T || (part.first > 0 && j.hidden.size() != hidden_bytes)) {
		logf("WRONG: conversation %u step %d: %zu tokens for %d, %zu bytes of input", c.id, j.step, j.tokens.size(), j.T,
		     j.hidden.size());
		lost(ep, c.id, j.gen);
		return;
	}
	const bool head = part.head_lo < part.head_hi, final = head && j.final;
	struct Ex : Exchange {
		RealCompute &rc;
		Conv &c;
		uint64_t no;
		uint32_t ep;
		const Job &j;
		int first;
		bool bad = false;	// a sum not of this sync: the step is left
		uint64_t waited = 0;	// at the syncs, the CPU taken again after them included
		uint64_t cpu_waited = 0;	// ... of it, for the CPU
		Ex(RealCompute &rc_, Conv &c_, uint64_t no_, uint32_t ep_, const Job &j_, int first_)
			: rc(rc_), c(c_), no(no_), ep(ep_), j(j_), first(first_) {}
		bool sum(int il, int k, std::vector<float> &v) override
		{
			std::vector<char> p((const char *)v.data(), (const char *)(v.data() + v.size())), s;
			const uint64_t w0 = now_ns();
			const bool ok = rc.wait_sum(c, no, ep, j, (uint32_t)(2 * (il - first) + k), std::move(p), s, cpu_waited);
			waited += now_ns() - w0;
			if (!ok)
				return false;
			if (s.size() != v.size() * sizeof(float)) {
				rc.logf("WRONG: conversation %u step %d: a sum of %zu bytes for %zu", c.id, j.step, s.size(),
					v.size() * sizeof(float));
				bad = true;
				return false;
			}
			memcpy(v.data(), s.data(), s.size());
			return true;
		}
	} ex(*this, c, op.no, ep, j, part.first);
	StepIn in;
	in.tokens = j.tokens.data();
	in.hidden = part.first > 0 ? (const float *)j.hidden.data() : nullptr;
	in.T = j.T;
	in.skip_head = !final;
	StepOut out;
	const uint64_t s0 = now_ns();
	runner->step(st, in, out, plan.lay.P > 1 ? &ex : nullptr);
	if (out.left) {		// left at a sync: the state is half written
		runner->forget(st);
		c.st.reset();
		if (ex.bad)	// not for a forget, restore or load: the core has gone on from it
			lost(ep, c.id, j.gen);
		return;
	}
	Done d;
	if (!head)
		d.hidden.assign((const char *)out.hidden.data(), (const char *)(out.hidden.data() + out.hidden.size()));
	else if (final) {
		const int rows = (int)(part.head_hi - part.head_lo);
		if ((int)out.logits.size() != rows) {
			logf("WRONG: conversation %u step %d: %zu logits for %d rows", c.id, j.step, out.logits.size(), rows);
			lost(ep, c.id, j.gen);
			return;
		}
		const int i = greedy(out.logits.data(), rows);
		int32_t token = (int32_t)(part.head_lo + i);
		if (plan.lay.P > 1) {	// the group's best: one more sync
			std::vector<char> p(8), s;
			memcpy(p.data(), &token, 4);
			memcpy(p.data() + 4, &out.logits[i], 4);
			const uint64_t w0 = now_ns();
			const bool ok = wait_sum(c, op.no, ep, j, head_syncs(part), std::move(p), s, ex.cpu_waited);
			ex.waited += now_ns() - w0;
			if (!ok)
				return;
			if (s.size() != 8) {
				logf("WRONG: conversation %u step %d: the head's sum of %zu bytes", c.id, j.step, s.size());
				runner->forget(st);
				c.st.reset();
				lost(ep, c.id, j.gen);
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
	tm.sync_ns += ex.waited - ex.cpu_waited;
	tm.cpu_ns += ex.cpu_waited;
	tm.compute_ns += now_ns() - s0 - ex.waited;
	later([ep, conv = c.id, gen = j.gen, stp = j.step, d = std::move(d)](Core &k) mutable {
		k.done(now_ns(), ep, conv, gen, stp, std::move(d));
	});
}

std::string RealCompute::times_line() const
{
	const StepTimes &d = times[0], &p = times[1];
	char b[360];
	snprintf(b, sizeof(b),
		 "steps: decode %llu (computing %.3f s, at syncs %.3f s, for the CPU %.3f s); prompt %llu of %llu tokens "
		 "(computing %.3f s, at syncs %.3f s, for the CPU %.3f s)",
		 (unsigned long long)d.steps, d.compute_ns / 1e9, d.sync_ns / 1e9, d.cpu_ns / 1e9, (unsigned long long)p.steps,
		 (unsigned long long)p.tokens, p.compute_ns / 1e9, p.sync_ns / 1e9, p.cpu_ns / 1e9);
	return b;
}
