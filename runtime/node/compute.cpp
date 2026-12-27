#include "runtime/node/compute.h"

#include <algorithm>
#include <cstdarg>
#include <cstring>

#include "ggml-cpu.h"
#include "protocol/base/reduce.h"
#include "runtime/log.h"

using namespace device;
using namespace model;
using namespace protocol;

namespace runtime {

RealCompute::RealCompute(const RunPlan &p, int id_, EventGate &g, DiskStorage &d, StorageThread &storage_thread,
	MakeComputeDevice make_device)
	: plan(p),
	  id(id_),
	  gate(g),
	  disk(d),
	  backend(p.threads),
	  slot(p, id_, backend.be, cpu, storage_thread, std::move(make_device),
		  { [this](const std::string &s) { logf("{}", s); }, [this](uint32_t epoch, bool ok) {
			   later([epoch, ok](Node &k) { k.input(device_ns(), ComputeAnswer::loaded(epoch, ok)); });
		   } })
{
	head_th = std::thread([this] { heads(); });
}

void RealCompute::start(Node &k) { node = &k; }

// Every request's thread ends: what it was asked is left (a step under way stops at its next
// all-reduce), its KV cache forgotten. Then the shard's thread (slot), then the backend. What they post
// to the loop is not run.
RealCompute::~RealCompute()
{
	slot.stop();  // a load under way lets the CPU go (the requests' threads may wait for it)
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

std::shared_ptr<RealCompute::RequestThread> RealCompute::request_of(const RunId &run)
{
	auto it = requests.find(run.number);
	if (it != requests.end())
		return it->second;
	auto cv = std::make_shared<RequestThread>();
	cv->id = run;
	cv->th = std::thread([this, cv] { this->run(cv); });
	requests[run.number] = cv;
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

void RealCompute::compute_step(StepJob &&job)
{
	reap();
	auto c = request_of(job.run);
	ComputeOp op(ComputeOp::Kind::step);
	op.job = std::move(job);
	push(*c, std::move(op), false);
}

void RealCompute::compute_head(const RunId &run, int32_t step, std::vector<char> &&input)
{
	{
		std::lock_guard<std::mutex> g(head_mu);
		head_jobs.push_back(HeadJob{ run, step, asked_epoch, std::move(input) });
	}
	head_cv.notify_all();
}

// (the head's rows are asked of another thread, which a KV cache let go of does not touch)
void RealCompute::end_run(uint32_t run_number)
{
	{
		std::lock_guard<std::mutex> g(head_mu);
		std::erase_if(head_jobs, [&](const HeadJob &h) { return h.run.number == run_number; });
	}
	drop_kv_cache(run_number);
}

void RealCompute::drop_kv_cache(uint32_t run_number)
{
	reap();
	auto it = requests.find(run_number);
	if (it == requests.end())
		return;
	push(*it->second, ComputeOp(ComputeOp::Kind::forget), true);
	dying.push_back(it->second);
	requests.erase(it);
}

// What the protocol gives the step waiting at an all-reduce: taken if the step waits at it (the run's, of that KV
// cache, step and all-reduce) and has neither its sum nor the partial sums yet, a slice if it has none to add yet; the
// step woken
void RealCompute::give_allreduce_input(
	uint32_t run_number, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, AllreduceInput &&in)
{
	auto it = requests.find(run_number);
	if (it == requests.end())
		return;
	it->second->handoff.give(AllreduceHandoff::For{ kv_cache_version, allreduce, step }, std::move(in));
}

void RealCompute::load_shard(int shard, uint32_t load_epoch_)
{
	reap();
	asked_epoch = load_epoch_;
	for (auto &[k, c] : requests) {
		push(*c, ComputeOp(ComputeOp::Kind::forget), true);
		dying.push_back(c);
	}
	requests.clear();
	slot.load(
		shard, load_epoch_, disk.holds(shard), disk.holds_tables(plan.layout.stage(shard)), [wait_for = dying] {
		for (const auto &c : wait_for)
			if (!c->finished)
				return false;
		return true;
	});
}

// ---------------------------------------------------------------- the head's thread

// The head's rows asked, one at a time: each with the CPU, on the shard of the load epoch it was asked in (none if
// another is loaded or loading now: the protocol has dropped what it asked of the shard before), the best of them to
// the protocol (finish_head)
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
		std::vector<char> best;
		uint32_t epoch = 0;
		slot.with_cpu(cpu_turn_order(1), [&](ShardSlot::Held &held) {
			epoch = held.epoch();
			if (held.runner() && epoch == h.load_epoch && held.model()->shard.has_head) {
				const AtCore at(*this, h.step);
				best = head_best(held, (const float *)h.input.data(), h.input.size() / sizeof(float),
					h.run.request, h.step);
			}
		});
		if (!best.empty())
			later([epoch, h = std::move(h), best = std::move(best)](Node &k) mutable {
				k.input(device_ns(),
					ComputeAnswer::head_partial_sum(
						{ epoch, h.run.number, 0, h.step }, std::move(best)));
			});
	}
}

std::vector<char> RealCompute::head_best(
	const ShardSlot::Held &h, const float *input, size_t floats, const RequestId &request, int32_t step)
{
	const Hparams &hp = h.model()->hp;
	if (floats != (size_t)hp.n_embd) {
		wrong("request {} step {}: the head's input of {} floats, not {}", request.str(), step, floats,
			hp.n_embd);
		return {};
	}
	std::vector<float> logits;
	h.runner()->head(input, 1, logits);
	const int rows = (int)(h.model()->shard.head_hi - h.model()->shard.head_lo);
	if ((int)logits.size() != rows) {
		wrong("request {} step {}: {} logits for {} rows", request.str(), step, logits.size(), rows);
		return {};
	}
	int i = 0;
	h.runner()->outside([&] {  // the best of them: work of the head's, after its graph
		i = greedy(logits.data(), rows);
		return (uint64_t)rows * sizeof(float);
	});
	const int32_t token = (int32_t)(h.model()->shard.head_lo + i);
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
	if (plan.threads == 1)  // its steps let the CPU go mid-graph (CpuTurn)
		c.be = std::make_unique<CpuBackend>(1);
	for (;;) {
		ComputeOp op;
		{
			std::unique_lock<std::mutex> g(c.mu);
			c.cv.wait(g, [&] { return !c.ops.empty(); });
			op = std::move(c.ops.front());
			c.ops.pop_front();
			if (op.no < c.cut)  // asked before a forget or load
				continue;
		}
		c.claim = cpu_turn_order(op.kind == ComputeOp::Kind::step ? op.job.token_count : 1);
		const bool forgot = slot.with_cpu(c.claim, [&](ShardSlot::Held &h) {
			{
				std::lock_guard<std::mutex> g(c.mu);
				if (op.no < c.cut)  // or while it waited for the CPU
					return false;
			}
			if (op.kind == ComputeOp::Kind::forget) {
				c.kv_cache.reset();  // its graphs go with it (KvCacheWatch)
				note_graphs(h);
				return true;
			}
			if (!h.runner())  // no shard: nothing to compute on
				return false;
			if (!c.kv_cache) {
				c.kv_cache = std::make_unique<model::KvCache>();
				c.kv_cache->init(*h.model(), backend.be, plan.set.n_ctx);
			}
			step(c, op, h);
			note_graphs(h);
			return false;
		});
		if (forgot) {
			c.finished = true;
			return;
		}
	}
}

// Waits at an all-reduce, with the CPU held. The partial sum goes to the protocol, the CPU is given up, and once the
// input is here the CPU is taken again. `sum` is the sum received, or the partial sums added (empty: they cannot be).
// added: how many bytes of each partial sum are added. False: the step was left.
bool RealCompute::wait_sum(RequestThread &c, uint64_t number, ShardSlot::Held &h, uint32_t load_epoch_,
	const StepJob &job, uint32_t allreduce, std::vector<char> &&partial_, size_t added, std::vector<char> &sum,
	uint64_t &cpu_ns)
{
	if (!c.handoff.begin(number, AllreduceHandoff::For{ job.kv_cache_version, allreduce, job.step }))
		return false;
	later([load_epoch_, run_no = c.id.number, kv_cache_version = job.kv_cache_version, step = job.step, allreduce,
		      p = std::move(partial_)](Node &k) mutable {
		k.input(device_ns(),
			ComputeAnswer::partial_sum(
				{ load_epoch_, run_no, kv_cache_version, step }, allreduce, std::move(p)));
	});
	AllreduceInput in;
	bool got = false;
	say_core(-1);
	h.without([&](auto back) {
		for (;;) {
			const AllreduceHandoff::Got g = c.handoff.wait(in);
			if (g != AllreduceHandoff::Got::slice) {
				got = g == AllreduceHandoff::Got::input;
				return;
			}
			// a slice of the partial sums, added; the step waits on
			back([&] {
				add(c, h, load_epoch_, job, allreduce,
					slice_range(added, (int)in.slice, plan.layout.P).size, in.partial_sums);
			});
		}
	}, cpu_ns);
	say_core(job.step);
	if (got)
		sum = in.kind == AllreduceInput::Kind::sum
			? std::move(in.sum)
			: add(c, h, load_epoch_, job, allreduce, added, in.partial_sums);
	return got;
}

// Partial sums of an all-reduce, or a slice of each, added with the CPU (sum_partial_sums, added the bytes of each that
// are added; the head's best_argmax), as work of the node's outside its step's graphs: the sum, given back to the
// protocol once the device has it (empty: they cannot be added, logged)
std::vector<char> RealCompute::add(const RequestThread &c, const ShardSlot::Held &h, uint32_t load_epoch_,
	const StepJob &job, uint32_t allreduce, size_t added, const std::vector<std::vector<char>> &partial_sums)
{
	std::string why;
	std::vector<char> s;
	h.runner()->outside([&] {
		s = allreduce == head_allreduce ? best_argmax(partial_sums, why)
						: sum_partial_sums(partial_sums, added, why);
		return (uint64_t)(partial_sums.size() + 1) * s.size();  // the partial sums read, the sum written
	});
	if (s.empty()) {
		wrong("request {} step {} all-reduce {}: {}", c.id.request.str(), job.step, allreduce, why);
		return s;
	}
	later([load_epoch_, run_no = c.id.number, kv_cache_version = job.kv_cache_version, step = job.step, allreduce,
		      s2 = s](Node &k) mutable {
		k.input(device_ns(),
			ComputeAnswer::sum({ load_epoch_, run_no, kv_cache_version, step }, allreduce, std::move(s2)));
	});
	return s;
}

// the model's handoff, as the protocol numbers it
static_assert(model::handoff_number == protocol::handoff_allreduce);

// A step, the CPU held: its input taken, computed, its result handed back to the protocol
void RealCompute::step(RequestThread &c, ComputeOp &op, ShardSlot::Held &h)
{
	const StepJob &job = op.job;
	const uint32_t load_epoch_ = h.epoch();
	StepInput in;
	if (!take_input(c, job, h, load_epoch_, in))
		return;
	const AtCore at(*this, job.step);
	StepResult d;
	StepTimeBreakdown spent;
	if (!compute_step(c, op.no, job, h, load_epoch_, in, d, spent))
		return;
	hand_back(c, job, load_epoch_, std::move(d), spent);
}

// The step's input: its tokens, and the hidden state of the stage before unless the shard is of stage 0, at the
// state's position (false: not, logged, and the protocol told the KV cache is gone)
bool RealCompute::take_input(
	const RequestThread &c, const StepJob &job, const ShardSlot::Held &h, uint32_t load_epoch_, StepInput &in)
{
	const model::KvCache &kv = *c.kv_cache;
	const Hparams &hp = h.model()->hp;
	const ShardSpec &spec = h.spec();
	if (kv.n_past != job.first_position) {
		wrong("request {} step {} given at {}, the KV cache is at {}", c.id.request.str(), job.step,
			job.first_position, kv.n_past);
		kv_cache_lost(load_epoch_, c.id.number, job.kv_cache_version);
		return false;
	}
	const size_t hidden_bytes = (size_t)handed_floats(hp, plan.layout.P) * job.token_count * sizeof(float);
	// the step's rows of the tables, on a node that does not hold them (RowReader::given), as many as they are
	const size_t rows_bytes = h.runner()->rows.given ? step_rows_bytes(hp, h.model()->tables, job.token_count) : 0;
	if ((int)job.tokens.size() != job.token_count || (spec.first > 0 && job.hidden_state.size() != hidden_bytes) ||
		job.table_rows.size() != rows_bytes) {
		wrong("request {} step {}: {} tokens for {}, {} bytes of input, {} bytes of rows for {}",
			c.id.request.str(), job.step, job.tokens.size(), job.token_count, job.hidden_state.size(),
			job.table_rows.size(), rows_bytes);
		kv_cache_lost(load_epoch_, c.id.number, job.kv_cache_version);
		return false;
	}
	in.tokens = job.tokens.data();
	in.hidden = spec.first > 0 ? (const float *)job.hidden_state.data() : nullptr;
	in.T = job.token_count;
	in.again = job.next_has_same_size;
	in.next = job.next_tokens.empty() ? nullptr : job.next_tokens.data();
	in.next_T = (int)job.next_tokens.size();
	in.rows = rows_bytes ? &job.table_rows : nullptr;
	return true;
}

// The step computed on the shard, the CPU let go at its all-reduces and mid-graph: what it gives the protocol (the
// hidden state for the next stage, or at the last stage the head's input and the step's token: the best of every
// shard's rows of the head, at one more all-reduce) and where its time went (false: left at an all-reduce, or no token)
bool RealCompute::compute_step(RequestThread &c, uint64_t number, const StepJob &job, ShardSlot::Held &h,
	uint32_t load_epoch_, StepInput &in, StepResult &d, StepTimeBreakdown &spent)
{
	const bool last = h.model()->shard.has_head_mix, final = last && job.yields_token;
	struct Ex : Communicator {
		RealCompute &rc;
		RequestThread &c;
		ShardSlot::Held &h;
		uint64_t no;
		uint32_t load_epoch;
		const StepJob &j;
		StepTimeBreakdown &spent;
		bool bad = false;         // a sum not of this all-reduce: the step is left
		std::vector<char> given;  // the all-reduce's sum, as waited for
		Ex(RealCompute &rc_, RequestThread &c_, ShardSlot::Held &h_, uint64_t no_, uint32_t load_epoch_,
			const StepJob &j_, StepTimeBreakdown &spent_)
			: rc(rc_),
			  c(c_),
			  h(h_),
			  no(no_),
			  load_epoch(load_epoch_),
			  j(j_),
			  spent(spent_)
		{
		}
		size_t own = 0;       // the partial sum's own floats
		bool handed = false;  // what the stage hands on is given
		bool sum(uint32_t number, std::vector<float> &v, size_t own_) override
		{
			own = own_;
			std::vector<char> p((const char *)v.data(), (const char *)(v.data() + v.size()));
			const size_t added = (v.size() - own) * sizeof(float);
			const uint64_t w0 = device_ns();
			const bool ok = rc.wait_sum(
				c, no, h, load_epoch, j, number, std::move(p), added, given, spent.cpu_waited);
			spent.waited += device_ns() - w0;
			return ok;
		}
		// the stage before's handoff: nothing of its own, its partial sums of the value's size
		bool handed_sum(std::vector<float> &v) override
		{
			own = 0;
			const uint64_t w0 = device_ns();
			const bool ok = rc.wait_sum(c, no, h, load_epoch, j, handoff_allreduce, {},
				v.size() * sizeof(float), given, spent.cpu_waited);
			spent.waited += device_ns() - w0;
			return ok;
		}
		void hand_on(const std::vector<float> &h) override
		{
			handed = true;
			rc.later([load_epoch = load_epoch, run_no = c.id.number, kv_cache_version = j.kv_cache_version,
					 step = j.step,
					 b = std::vector<char>((const char *)h.data(),
						 (const char *)(h.data() + h.size()))](Node &k) mutable {
				k.input(device_ns(),
					ComputeAnswer::stage_output(
						{ load_epoch, run_no, kv_cache_version, step }, std::move(b)));
			});
		}
		void give(std::vector<float> &&p) override
		{
			rc.later([load_epoch = load_epoch, run_no = c.id.number, kv_cache_version = j.kv_cache_version,
					 step = j.step,
					 b = std::vector<char>((const char *)p.data(),
						 (const char *)(p.data() + p.size()))](Node &k) mutable {
				k.input(device_ns(),
					ComputeAnswer::partial_sum({ load_epoch, run_no, kv_cache_version, step },
						handoff_allreduce, std::move(b)));
			});
		}
		bool finish(uint32_t, std::vector<float> &v) override  // the CPU held
		{
			const std::vector<char> s = std::move(given);
			const size_t want =
				(v.size() + (size_t)(rc.plan.layout.P - 1) * own) * sizeof(float);  // every node's own
			if (s.size() != want) {
				if (!s.empty())
					rc.wrong("request {} step {}: a sum of {} bytes for {}", c.id.request.str(),
						j.step, s.size(), want);
				bad = true;
				return false;
			}
			v.resize(want / sizeof(float));
			memcpy(v.data(), s.data(), s.size());
			return true;
		}
	} ex(*this, c, h, number, load_epoch_, job, spent);
	// mid-graph, the CPU to a step to go first (CpuTurns::outranked), on the request's own backend
	struct Mid final : CpuTurn {
		RealCompute &rc;
		ShardSlot::Held &h;
		const int32_t step;
		StepTimeBreakdown &spent;
		Mid(RealCompute &rc_, ShardSlot::Held &h_, int32_t step_, StepTimeBreakdown &spent_)
			: rc(rc_),
			  h(h_),
			  step(step_),
			  spent(spent_)
		{
		}
		bool wanted() override { return h.outranked(); }
		void give() override
		{
			const uint64_t w0 = device_ns();
			rc.say_core(-1);
			h.yield();
			rc.say_core(step);
			const uint64_t w = device_ns() - w0;
			spent.waited += w;
			spent.cpu_waited += w;
		}
	} mid(*this, h, job.step, spent);
	mid.be = c.be ? c.be->be : nullptr;
	in.skip_head = !final;
	in.turn = c.be ? &mid : nullptr;
	StepOutput out;
	spent.start = device_ns();
	h.runner()->step(*c.kv_cache, in, out, plan.layout.P > 1 ? &ex : nullptr);
	if (out.left) {  // left at an all-reduce: the KV cache is half written
		c.kv_cache.reset();
		if (ex.bad)  // not for a forget or load: the protocol has gone on from it
			kv_cache_lost(load_epoch_, c.id.number, job.kv_cache_version);
		return false;
	}
	spent.step = out.times;
	if (!last && !ex.handed)  // what it hands on, made at the step's end (with a handoff, given as it was made)
		ex.hand_on(out.hidden);
	else if (final) {
		// the head's input to the protocol at once (every other shard's rows take it), then this shard's rows
		// of it
		later([load_epoch_, run_no = c.id.number, kv_cache_version = job.kv_cache_version, step = job.step,
			      e = std::vector<char>((const char *)out.head_input.data(),
				      (const char *)(out.head_input.data() + out.head_input.size()))](Node &k) mutable {
			k.input(device_ns(),
				ComputeAnswer::stage_output(
					{ load_epoch_, run_no, kv_cache_version, step }, std::move(e)));
		});
		std::vector<char> p =
			head_best(h, out.head_input.data(), out.head_input.size(), c.id.request, job.step);
		if (p.empty()) {
			kv_cache_lost(load_epoch_, c.id.number, job.kv_cache_version);
			return false;
		}
		int32_t token;
		memcpy(&token, p.data(), 4);
		if (plan.layout.S > 1) {  // every shard's best: one more all-reduce, the head's
			const uint64_t w0 = device_ns();
			std::vector<char> s;
			const bool ok = wait_sum(
				c, number, h, load_epoch_, job, head_allreduce, std::move(p), 0, s, spent.cpu_waited);
			spent.waited += device_ns() - w0;
			if (!ok)
				return false;
			if (s.size() != 8) {
				if (!s.empty())
					wrong("request {} step {}: the head's sum of {} bytes", c.id.request.str(),
						job.step, s.size());
				c.kv_cache.reset();
				kv_cache_lost(load_epoch_, c.id.number, job.kv_cache_version);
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
void RealCompute::hand_back(const RequestThread &c, const StepJob &job, uint32_t load_epoch_, StepResult &&d,
	const StepTimeBreakdown &spent)
{
	StepCounts &tm = times[job.token_count > 1];
	tm.steps++;
	tm.tokens += (uint64_t)job.token_count;
	tm.allreduce_ns += spent.waited - spent.cpu_waited;
	tm.cpu_ns += spent.cpu_waited;
	tm.compute_ns += device_ns() - spent.start - spent.waited;
#define X(n) tm.n += spent.step.n;
	STEP_TIMES_COUNTED(X)
#undef X
	later([load_epoch_, run_no = c.id.number, kv_cache_version = job.kv_cache_version, stp = job.step,
		      d = std::move(d)](Node &k) mutable {
		k.input(device_ns(), ComputeAnswer::done({ load_epoch_, run_no, kv_cache_version, stp }, std::move(d)));
	});
}

void RealCompute::note_graphs(const ShardSlot::Held &h)
{
	if (!h.runner())
		return;
	const GraphStats g = h.runner()->graph_stats();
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
	return device::Line("counts steps").add(times[0], "decode_").add(times[1], "prompt_").add(g, "graphs_").str();
}

}  // namespace runtime
