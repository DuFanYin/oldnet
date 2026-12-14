#include "runtime/compute.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstring>

#include "base/util.h"
#include "ggml-cpu.h"
#include "runtime/log.h"

static ggml_backend_t cpu_backend(int threads)
{
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, threads);
	return be;
}

RealCompute::RealCompute(const Plan &p, int id_, Loop &l, Endpoint &n, DiskStore &d)
	: plan(p), id(id_), loop(l), net(n), disk(d), backend{ cpu_backend(p.threads) },
	  slot(p, id_, backend.be, cpu,
	       { [this](const std::string &s) { logf("%s", s.c_str()); },
		 [this](uint32_t epoch, bool ok) { later([epoch, ok](NodeProtocol &k) { k.loaded(now_ns(), epoch, ok); }); },
		 [this](int shard) {
			 later([this, shard](NodeProtocol &k) {
				 disk.add_shard(shard);
				 k.stored(now_ns(), shard);
			 });
		 } })
{
	head_th = std::thread([this] { heads(); });
}

// Every request's thread ends: what it was asked is left (a step under way stops at its next
// all-reduce), its state forgotten. Then the shard's thread (slot), then the backend. What they post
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
		push(*c, Op(Op::FORGET), true);
		dying.push_back(c);
	}
	requests.clear();
	for (auto &c : dying)
		c->th.join();
	dying.clear();
}

void RealCompute::logf(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	const std::string s = vstrf(fmt, ap);
	va_end(ap);
	net.log("node " + std::to_string(id) + ": " + s);	// whole, however long (a shard's calibrated costs)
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

void RealCompute::push(RequestThread &c, Op &&op, bool cut)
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

void RealCompute::head(uint32_t req_id, int32_t step, std::vector<char> &&input)
{
	{
		std::lock_guard<std::mutex> g(head_mu);
		head_jobs.push_back(HeadJob{ req_id, step, asked_epoch, std::move(input) });
	}
	head_cv.notify_all();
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

// What the protocol gives the step waiting at an all-reduce (req_id's, of that state, step and all-reduce, given
// neither its sum nor partial sums to add yet): put in by put under the request's lock (false: not taken), and the
// step woken
template <class F>
void RealCompute::give_to_waiting(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, F &&put)
{
	auto it = requests.find(req_id);
	if (it == requests.end())
		return;
	RequestThread &c = *it->second;
	{
		std::lock_guard<std::mutex> g(c.mu);
		if (!c.waiting || c.has_sum || c.has_partials || c.w_state_version != state_version || c.w_step != step ||
		    c.w_allreduce != allreduce || !put(c))
			return;
	}
	c.cv.notify_all();
}

void RealCompute::sum_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<char> &&s)
{
	give_to_waiting(req_id, state_version, step, allreduce, [&](RequestThread &c) {
		c.sum = std::move(s);
		c.has_sum = true;
		return true;
	});
}

void RealCompute::add_slice(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, uint32_t slice,
			    std::vector<std::vector<char>> &&slices)
{
	give_to_waiting(req_id, state_version, step, allreduce, [&](RequestThread &c) {
		if (c.has_slices)	// once
			return false;
		c.slices = std::move(slices);
		c.slice = slice;
		c.has_slices = true;
		return true;
	});
}

void RealCompute::add(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials)
{
	give_to_waiting(req_id, state_version, step, allreduce, [&](RequestThread &c) {
		c.partials = std::move(partials);
		c.has_partials = true;
		return true;
	});
}

void RealCompute::load(int shard, int from, uint32_t load_epoch_)
{
	reap();
	asked_epoch = load_epoch_;
	for (auto &[k, c] : requests) {
		push(*c, Op(Op::FORGET), true);
		dying.push_back(c);
	}
	requests.clear();
	net.join_group(plan.lay.stage(shard));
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
		cpu.lock(Turns::claim(1, h.req_id));
		std::vector<char> best;
		const uint32_t epoch = slot.epoch;
		if (slot.runner && epoch == h.load_epoch && slot.model->has_head)
			best = head_best((const float *)h.input.data(), h.input.size() / sizeof(float), h.req_id, h.step);
		cpu.unlock();
		if (!best.empty())
			later([epoch, h = std::move(h), best = std::move(best)](NodeProtocol &k) mutable {
				k.head_made(now_ns(), epoch, h.req_id, h.step, std::move(best));
			});
	}
}

std::vector<char> RealCompute::head_best(const float *input, size_t floats, uint32_t req_id, int32_t step)
{
	const Hparams &hp = slot.model->hp;
	if (floats != (size_t)hp.n_embd) {
		logf("WRONG: request %u step %d: the head's input of %zu floats, not %d", req_id, step, floats, hp.n_embd);
		return {};
	}
	std::vector<float> logits;
	slot.runner->head(input, 1, logits);
	const int rows = (int)(slot.model->head_hi - slot.model->head_lo);
	if ((int)logits.size() != rows) {
		logf("WRONG: request %u step %d: %zu logits for %d rows", req_id, step, logits.size(), rows);
		return {};
	}
	int i = 0;
	slot.runner->outside([&] {	// the best of them: work of the head's, after its graph
		i = greedy(logits.data(), rows);
		return (uint64_t)rows * sizeof(float);
	});
	const int32_t token = (int32_t)(slot.model->head_lo + i);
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
		ggml_backend_t &be;
		~Own()
		{
			if (be)
				ggml_backend_free(be);
			be = nullptr;
		}
	} own{ c.be };
	if (plan.threads == 1)	// its steps let the CPU go mid-graph (Turn)
		c.be = cpu_backend(1);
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
		c.claim = Turns::claim(op.kind == Op::STEP ? op.job.T : 1, c.id);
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
		if (op.kind == Op::FORGET) {
			c.st.reset();	// its graphs go with it (StateWatch)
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
		if (!c.st) {
			c.st = std::make_unique<State>();
			c.st->init(*slot.model, backend.be, plan.set.ctx);
		}
		if (op.kind == Op::STEP) {
			step(c, op);
			note_graphs();
			cpu.unlock();
		} else if (op.kind == Op::SNAPSHOT) {	// the device's CPU and memory: the state read, the bytes written
			std::vector<char> blob;
			slot.runner->outside([&] {
				c.st->save(blob);
				return 2 * (uint64_t)blob.size();
			});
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
				c.st.reset();
				lost(load_epoch_, c.id, op.state_version);
			} else
				slot.runner->outside([&] {
					c.st->load(op.blob.data(), op.blob.size());
					return 2 * (uint64_t)op.blob.size();
				});
			cpu.unlock();
		}
	}
}

// Wait at an all-reduce, the CPU held: the partial sum to the protocol (own: its first bytes that are its own, not
// added; the head's best all of it), the CPU given up, the sum or the partial sums taken (or the step left: false),
// the CPU taken again.
bool RealCompute::wait_sum(RequestThread &c, uint64_t no, uint32_t load_epoch_, const Job &j, uint32_t allreduce, std::vector<char> &&partial_,
			   size_t own, Given &out, uint64_t &cpu_ns)
{
	own = std::min(own, partial_.size());
	out.added = partial_.size() - own;
	{
		std::lock_guard<std::mutex> g(c.mu);
		if (no < c.cut)
			return false;
		c.waiting = true;
		c.has_sum = c.has_partials = false;
		c.w_state_version = j.state_version;
		c.w_step = j.step;
		c.w_allreduce = allreduce;
	}
	later([load_epoch_, req_id = c.id, state_version = j.state_version, step = j.step, allreduce, own, p = std::move(partial_)](NodeProtocol &k) mutable {
		k.partial_out(now_ns(), load_epoch_, req_id, state_version, step, allreduce, std::move(p), own);
	});
	cpu.unlock();
	bool got;
	for (;;) {
		std::vector<std::vector<char>> slices;
		uint32_t slice;
		{
			std::unique_lock<std::mutex> g(c.mu);
			c.cv.wait(g, [&] { return c.has_sum || c.has_partials || c.has_slices || no < c.cut; });
			if (c.has_sum || c.has_partials || no < c.cut) {
				got = c.has_sum || c.has_partials;
				out.partials = c.has_partials;
				out.sum = std::move(c.sum);
				out.parts = std::move(c.partials);
				c.waiting = false;
				c.has_sum = c.has_partials = c.has_slices = false;
				c.slices.clear();
				break;
			}
			slices = std::move(c.slices);
			slice = c.slice;
			c.has_slices = false;
		}
		// a slice of the partial sums: added with the CPU held, as the node's work, and given back; the step waits on
		const uint64_t c0 = now_ns();
		cpu.lock(c.claim);
		cpu_ns += now_ns() - c0;
		std::vector<char> s;
		slot.runner->outside([&] {
			s = slice_sum(c, j, allreduce, slice_of(out.added, (int)slice, plan.lay.P).size, std::move(slices));
			return (uint64_t)(plan.lay.P + 1) * s.size();	// the slices read, the sum written
		});
		cpu.unlock();
		if (!s.empty())
			later([load_epoch_, req_id = c.id, state_version = j.state_version, step = j.step, allreduce, slice, s = std::move(s)](NodeProtocol &k) mutable {
				k.slice_made(now_ns(), load_epoch_, req_id, state_version, step, allreduce, slice, std::move(s));
			});
	}
	const uint64_t c0 = now_ns();
	cpu.lock(c.claim);
	cpu_ns += now_ns() - c0;
	return got;
}

// A slice of the partial sums added as sum_of adds them (break_sum too): that slice of the sum, its own rank's own
// bytes before it (empty: they cannot be added, logged). added: the slice's bytes of what is added
std::vector<char> RealCompute::slice_sum(const RequestThread &c, const Job &j, uint32_t allreduce, size_t added, std::vector<std::vector<char>> &&slices)
{
	if (plan.break_sum == 1)
		std::reverse(slices.begin(), slices.end());
	std::string why;
	std::vector<char> s = reduce_partials(slices, added, false, why);
	if (plan.break_sum == 2 && s.size() >= added) {
		float *v = (float *)(s.data() + s.size() - added);
		for (size_t i = 0; i < added / sizeof(float); i++)
			v[i] = nextafterf(v[i], INFINITY);
	}
	if (s.empty())
		logf("WRONG: request %u step %d all-reduce %u: a slice: %s", c.id, j.step, allreduce, why.c_str());
	return s;
}

// The all-reduce's sum: as given, or the partial sums given added (reduce_partials), and then given back to the
// protocol (empty: they cannot be added, logged). break_sum (plan.h) breaks the sum of a layer's all-reduce on
// purpose: 1 adds the partial sums in the reverse order (the same bits when there are two), 2 puts every word of
// the sum one unit in the last place off.
std::vector<char> RealCompute::sum_of(const RequestThread &c, uint32_t load_epoch_, const Job &j, uint32_t allreduce, bool head, Given &&given)
{
	if (!given.partials)
		return std::move(given.sum);
	const int broken = head ? 0 : plan.break_sum;
	if (broken == 1)
		std::reverse(given.parts.begin(), given.parts.end());
	std::string why;
	std::vector<char> s = reduce_partials(given.parts, given.added, head, why);
	if (broken == 2 && s.size() >= given.added) {
		float *v = (float *)(s.data() + s.size() - given.added);
		for (size_t i = 0; i < given.added / sizeof(float); i++)
			v[i] = nextafterf(v[i], INFINITY);
	}
	if (s.empty()) {
		logf("WRONG: request %u step %d all-reduce %u: %s", c.id, j.step, allreduce, why.c_str());
		return s;
	}
	later([load_epoch_, req_id = c.id, state_version = j.state_version, step = j.step, allreduce, s2 = s](NodeProtocol &k) mutable {
		k.sum_made(now_ns(), load_epoch_, req_id, state_version, step, allreduce, std::move(s2));
	});
	return s;
}

// A step, the CPU held: its input taken, computed, its result handed back to the protocol
void RealCompute::step(RequestThread &c, Op &op)
{
	const Job &j = op.job;
	const uint32_t load_epoch_ = slot.epoch;
	StepIn in;
	if (!take_input(c, j, load_epoch_, in))
		return;
	Done d;
	Spent spent;
	if (!compute_step(c, op.no, j, load_epoch_, in, d, spent))
		return;
	hand_back(c, j, load_epoch_, std::move(d), spent);
}

// The step's input: its tokens, and the hidden state of the stage before unless the shard is of stage 0, at the
// state's position (false: not, logged, and the protocol told the state is gone)
bool RealCompute::take_input(const RequestThread &c, const Job &j, uint32_t load_epoch_, StepIn &in)
{
	const State &st = *c.st;
	const Hparams &hp = slot.model->hp;
	const Slice &slice = slot.slice;
	if (st.n_past != j.pos) {
		logf("WRONG: request %u step %d given at %d, the state is at %d", c.id, j.step, j.pos, st.n_past);
		lost(load_epoch_, c.id, j.state_version);
		return false;
	}
	const size_t hidden_bytes = (size_t)hp.n_embd * hp.hc * j.T * sizeof(float);
	if ((int)j.tokens.size() != j.T || (slice.first > 0 && j.hidden.size() != hidden_bytes)) {
		logf("WRONG: request %u step %d: %zu tokens for %d, %zu bytes of input", c.id, j.step, j.tokens.size(), j.T,
		     j.hidden.size());
		lost(load_epoch_, c.id, j.state_version);
		return false;
	}
	in.tokens = j.tokens.data();
	in.hidden = slice.first > 0 ? (const float *)j.hidden.data() : nullptr;
	in.T = j.T;
	in.again = j.again;
	in.next = j.next.empty() ? nullptr : j.next.data();
	in.next_T = (int)j.next.size();
	return true;
}

// The step computed on the shard, the CPU let go at its all-reduces and mid-graph: what it gives the protocol (the
// hidden state for the next stage, or at the last stage the head's input and the step's token: the best of every
// shard's rows of the head, at one more all-reduce) and where its time went (false: left at an all-reduce, or no token)
bool RealCompute::compute_step(RequestThread &c, uint64_t no, const Job &j, uint32_t load_epoch_, StepIn &in, Done &d, Spent &spent)
{
	const Slice &slice = slot.slice;
	const bool last = slot.model->has_head_mix, final = last && j.final;
	struct Ex : Exchange {
		RealCompute &rc;
		RequestThread &c;
		uint64_t no;
		uint32_t load_epoch;
		const Job &j;
		int first;
		Spent &spent;
		bool bad = false;	// a sum not of this all-reduce: the step is left
		Given given;
		Ex(RealCompute &rc_, RequestThread &c_, uint64_t no_, uint32_t load_epoch_, const Job &j_, int first_, Spent &spent_)
			: rc(rc_), c(c_), no(no_), load_epoch(load_epoch_), j(j_), first(first_), spent(spent_) {}
		size_t own = 0;		// the partial sum's own floats
		bool sum(int il, int k, std::vector<float> &v, size_t own_) override
		{
			own = own_;
			std::vector<char> p((const char *)v.data(), (const char *)(v.data() + v.size()));
			const uint64_t w0 = now_ns();
			const bool ok = rc.wait_sum(c, no, load_epoch, j, allreduce_number(rc.slot.model->hp, rc.plan.lay.P, first, il, k), std::move(p),
						    own * sizeof(float), given, spent.cpu_waited);
			spent.waited += now_ns() - w0;
			return ok;
		}
		bool finish(int il, int k, std::vector<float> &v) override	// the CPU held, padded
		{
			const std::vector<char> s = rc.sum_of(c, load_epoch, j, allreduce_number(rc.slot.model->hp, rc.plan.lay.P, first, il, k), false, std::move(given));
			const size_t want = (v.size() + (size_t)(rc.plan.lay.P - 1) * own) * sizeof(float);	// every node's own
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
	} ex(*this, c, no, load_epoch_, j, slice.first, spent);
	// mid-graph, the CPU to a step to go first (Turns::outranked), on the request's own backend
	struct Mid final : Turn {
		Turns &cpu;
		Spent &spent;
		Mid(Turns &cpu_, Spent &spent_) : cpu(cpu_), spent(spent_) {}
		bool wanted() override { return cpu.outranked(); }
		void give() override
		{
			const uint64_t w0 = now_ns();
			cpu.yield();
			const uint64_t w = now_ns() - w0;
			spent.waited += w;
			spent.cpu_waited += w;
		}
	} mid(cpu, spent);
	mid.be = c.be;
	in.skip_head = !final;
	in.turn = c.be ? &mid : nullptr;
	StepOut out;
	spent.start = now_ns();
	slot.runner->step(*c.st, in, out, plan.lay.P > 1 ? &ex : nullptr);
	if (out.left) {		// left at an all-reduce, or its rows not had: the state is half written
		c.st.reset();
		if (ex.bad)	// not for a forget, restore or load: the protocol has gone on from it
			lost(load_epoch_, c.id, j.state_version);
		if (slot.rows_lost()) {	// none of the nodes that hold the tables gave them (rows.h): the shard
					// cannot be computed here, as one whose load failed (the protocol goes back
					// to its home shard, and the client puts another node on this one)
			logf("request %u step %d: the tables' rows could not be had: the shard cannot be computed here",
			     c.id, j.step);
			lost(load_epoch_, c.id, j.state_version);
			later([load_epoch_](NodeProtocol &k) { k.loaded(now_ns(), load_epoch_, false); });
		}
		return false;
	}
	spent.late = out.times.late;
	spent.gave = out.times.gave;
	spent.storage_ops = out.times.storage_ops;
	spent.ahead_ops = out.times.ahead_ops;
	spent.storage_wait = out.times.storage_wait;
	if (!last)
		d.hidden.assign((const char *)out.hidden.data(), (const char *)(out.hidden.data() + out.hidden.size()));
	else if (final) {
		// the head's input to the protocol at once (every other shard's rows take it), then this shard's rows of it
		later([load_epoch_, req_id = c.id, state_version = j.state_version, step = j.step,
		       e = std::vector<char>((const char *)out.head_input.data(), (const char *)(out.head_input.data() + out.head_input.size()))](
			      NodeProtocol &k) mutable { k.hidden_out(now_ns(), load_epoch_, req_id, state_version, step, std::move(e)); });
		std::vector<char> p = head_best(out.head_input.data(), out.head_input.size(), c.id, j.step);
		if (p.empty()) {
			lost(load_epoch_, c.id, j.state_version);
			return false;
		}
		int32_t token;
		memcpy(&token, p.data(), 4);
		if (plan.lay.S > 1) {	// every shard's best: one more all-reduce, the head's
			const uint64_t w0 = now_ns();
			Given given;
			const bool ok = wait_sum(c, no, load_epoch_, j, HEAD_ALLREDUCE, std::move(p), 8, given, spent.cpu_waited);
			spent.waited += now_ns() - w0;
			if (!ok)
				return false;
			const std::vector<char> s = sum_of(c, load_epoch_, j, HEAD_ALLREDUCE, true, std::move(given));
			if (s.size() != 8) {
				if (!s.empty())
					logf("WRONG: request %u step %d: the head's sum of %zu bytes", c.id, j.step, s.size());
				c.st.reset();
				lost(load_epoch_, c.id, j.state_version);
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
void RealCompute::hand_back(const RequestThread &c, const Job &j, uint32_t load_epoch_, Done &&d, const Spent &spent)
{
	StepTimes &tm = times[j.T > 1];
	tm.steps++;
	tm.tokens += (uint64_t)j.T;
	tm.allreduce_ns += spent.waited - spent.cpu_waited;
	tm.cpu_ns += spent.cpu_waited;
	tm.compute_ns += now_ns() - spent.start - spent.waited;
	tm.late_ns += spent.late;
	tm.gave += (uint64_t)spent.gave;
	tm.storage_ops += spent.storage_ops;
	tm.ahead_ops += spent.ahead_ops;
	tm.storage_wait_ns += spent.storage_wait;
	later([load_epoch_, req_id = c.id, state_version = j.state_version, stp = j.step, d = std::move(d)](NodeProtocol &k) mutable {
		k.done(now_ns(), load_epoch_, req_id, state_version, stp, std::move(d));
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
