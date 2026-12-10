#include "swarm/runtime/compute.h"

#include <cmath>
#include <cstdarg>
#include <cstring>

#include "ggml-cpu.h"
#include "model/util.h"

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
	const char *b = getenv("SWARM_BREAK_SUM");
	break_sum = b ? atoi(b) : 0;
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

// A sync's sum, the same on every node: partial sums added in rank order (as model/check's
// LocalExchange: the first, then each next one added to it); of the head's parts (the best token of
// each seat's rows and its logit), the one with the highest logit, the lower rank of equals.
std::vector<char> RealCompute::sum(uint32_t conv, int32_t step, uint32_t sync, std::vector<std::vector<char>> &&parts)
{
	if (parts.empty())
		return {};
	const uint32_t head = 2 * (uint32_t)(part_main.last - part_main.first + 1);
	if (sync >= head) {
		std::vector<char> out = parts[0];
		float best = 0;
		bool any = false;
		for (const auto &p : parts) {
			float l;
			if (p.size() != 8)
				continue;
			memcpy(&l, p.data() + 4, 4);
			if (!any || l > best) {
				best = l;
				out = p;
				any = true;
			}
		}
		return out;
	}
	const size_t n = parts[0].size() / sizeof(float);
	for (const auto &p : parts)
		if (p.size() != parts[0].size()) {
			logf("WRONG: conversation %u step %d sync %u: parts of %zu and %zu bytes", conv, step, sync, parts[0].size(),
			     p.size());
			return parts[0];
		}
	const bool rev = break_sum == 1;
	std::vector<char> out = parts[rev ? parts.size() - 1 : 0];
	float *v = (float *)out.data();
	for (size_t r = 1; r < parts.size(); r++) {
		const float *a = (const float *)parts[rev ? parts.size() - 1 - r : r].data();
		for (size_t i = 0; i < n; i++)
			v[i] += a[i];
	}
	if (break_sum == 2 && n)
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
	part_main = seat_part(plan.lay, seat, n_layer, n_vocab);
	net.join_group(plan.lay.group(seat));
	const uint64_t no = ++load_no;
	const bool stored = disk.stores.count(seat) > 0;
	std::thread([this, seat, from, ep, no, stored, wait_for] { load_share(seat, from, ep, no, stored, wait_for); }).detach();
}

void RealCompute::unstore(int seat)
{
	std::set<int> s = disk.stores;
	s.erase(seat);
	disk.set_stores(s);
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
		later([ep](Core &k) { k.loaded(now_ns(), ep, false); });
		return;
	}
	part = seat_part(plan.lay, seat, n_layer, n_vocab);
	model = std::make_unique<Model>();
	model->load(plan.model, part, true);
	runner = std::make_unique<Runner>(*model, be);
	runner->pad.ops = plan.pad_ops;
	runner->pad.sw = plan.pad_sw;
	runner->pad.bw = plan.pad_bw;
	{
		State st;
		st.init(*model, be, plan.ctx);
		std::vector<char> b;
		st.save(b);
		blank_bytes = b.size();
	}
	const double bytes = (double)model->w.bytes;
	cpu.unlock();
	uint64_t want = 0;
	if (!stored) {			// copied from another node's storage first
		if (plan.netcopy_mbs > 0)
			want += (uint64_t)(bytes / (plan.netcopy_mbs * 1e6) * 1e9);
		const uint64_t took = now_ns() - t0;
		if (want > took)
			sleep_ns(want - took);
		later([this, seat](Core &k) {
			std::set<int> s = disk.stores;
			s.insert(seat);
			disk.set_stores(s);
			k.stored(now_ns(), seat);
		});
	}
	if (plan.storage_mbs > 0)
		want += (uint64_t)(bytes / (plan.storage_mbs * 1e6) * 1e9);
	const uint64_t took = now_ns() - t0;
	if (want > took)
		sleep_ns(want - took);
	logf("read seat %d's share (layers %d-%d, rows %lld-%lld of the head, %.2f GiB) in %.1f s", seat, part.first,
	     part.last, (long long)part.head_lo, (long long)part.head_hi, bytes / 1073741824.0, (now_ns() - t0) / 1e9);
	later([ep](Core &k) { k.loaded(now_ns(), ep, true); });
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
			c.st->init(*model, be, plan.ctx);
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
			int32_t head[2] = { -1, -1 };
			if (op.blob.size() >= sizeof(head))
				memcpy(head, op.blob.data(), sizeof(head));
			if (head[1] < 0 || op.blob.size() != blank_bytes + (size_t)head[1] * sizeof(int32_t) || head[0] != op.n_past) {
				logf("WRONG: conversation %u: a state of %zu bytes at %d to restore at %d", c.id, op.blob.size(),
				     head[0], op.n_past);
				runner->forget(*c.st);
				c.st.reset();
			} else
				c.st->load(op.blob.data(), op.blob.size());
			cpu.unlock();
		}
	}
}

// Wait at a sync, the CPU held: the part to the core, the CPU given up, the sum taken (or the step
// left: false), the CPU taken again.
bool RealCompute::wait_sum(Conv &c, uint64_t no, uint32_t ep, const Job &j, uint32_t sync, std::vector<char> &&part_,
			   std::vector<char> &out)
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
	cpu.lock();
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
		return;
	}
	const size_t hidden_bytes = (size_t)hp.n_embd * hp.hc * j.T * sizeof(float);
	if ((int)j.tokens.size() != j.T || (part.first > 0 && j.hidden.size() != hidden_bytes)) {
		logf("WRONG: conversation %u step %d: %zu tokens for %d, %zu bytes of input", c.id, j.step, j.tokens.size(), j.T,
		     j.hidden.size());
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
		Ex(RealCompute &rc_, Conv &c_, uint64_t no_, uint32_t ep_, const Job &j_, int first_)
			: rc(rc_), c(c_), no(no_), ep(ep_), j(j_), first(first_) {}
		bool sum(int il, int k, std::vector<float> &v) override
		{
			std::vector<char> p((const char *)v.data(), (const char *)(v.data() + v.size())), s;
			if (!rc.wait_sum(c, no, ep, j, (uint32_t)(2 * (il - first) + k), std::move(p), s))
				return false;
			if (s.size() != v.size() * sizeof(float)) {
				rc.logf("WRONG: conversation %u step %d: a sum of %zu bytes for %zu", c.id, j.step, s.size(),
					v.size() * sizeof(float));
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
	runner->step(st, in, out, plan.lay.P > 1 ? &ex : nullptr);
	if (out.left) {		// left at a sync: the state is half written
		runner->forget(st);
		c.st.reset();
		return;
	}
	Done d;
	if (!head)
		d.hidden.assign((const char *)out.hidden.data(), (const char *)(out.hidden.data() + out.hidden.size()));
	else if (final) {
		const int rows = (int)(part.head_hi - part.head_lo);
		if ((int)out.logits.size() != rows) {
			logf("WRONG: conversation %u step %d: %zu logits for %d rows", c.id, j.step, out.logits.size(), rows);
			return;
		}
		const int i = greedy(out.logits.data(), rows);
		int32_t token = (int32_t)(part.head_lo + i);
		if (plan.lay.P > 1) {	// the group's best: one more sync
			std::vector<char> p(8), s;
			memcpy(p.data(), &token, 4);
			memcpy(p.data() + 4, &out.logits[i], 4);
			const uint32_t sync = 2 * (uint32_t)(part.last - part.first + 1);
			if (!ex.rc.wait_sum(c, op.no, ep, j, sync, std::move(p), s))
				return;
			if (s.size() != 8) {
				logf("WRONG: conversation %u step %d: the head's sum of %zu bytes", c.id, j.step, s.size());
				return;
			}
			memcpy(&token, s.data(), 4);
		}
		d.has_token = true;
		d.token = token;
	}
	later([ep, conv = c.id, gen = j.gen, stp = j.step, d = std::move(d)](Core &k) mutable {
		k.done(now_ns(), ep, conv, gen, stp, std::move(d));
	});
}
