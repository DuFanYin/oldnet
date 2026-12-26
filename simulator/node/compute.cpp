// The simulation's compute side (compute.h, model/fake_model.h). A node has one CPU; each request's run has at most one step
// being computed, all-reduces + 1 stretches of compute, waiting at each all-reduce for the stage's partial sums
// (allreduce_in) while the CPU goes to another run's step in the runtime's order (step_claim). With a handoff
// (ModelOnLayout::hands_off) a step waits for the stage before's sum before it computes, and a stage that hands
// one off gives what it hands on as that is made (ModelOnLayout::tail_ns), and its partial sum of it at its end. It holds the
// protocol to the contract of ComputeSide and writes WRONG where the protocol breaks it. Its answers reach the
// protocol a little later, as the runtime's do (FakeModel::cb_ms).
#include "simulator/node/compute.h"
#include "simulator/model/fake_model.h"
#include "device/memory.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>
#include <string>

using namespace protocol;

namespace simulator {

// A KV cache's bytes, as a snapshot or a checkpoint carries them: its hash, its shard and position, then its
// real size (ModelOnLayout::kv_cache_bytes); 16 bytes with tiny
std::vector<char> FakeCompute::kv_cache_blob(int q, const FakeKvCache &kv) const
{
	std::vector<char> blob(env.model.kv_cache_bytes(env.layout.stage(q), kv.n_past), 0);
	const int32_t s = q, n = kv.n_past;
	memcpy(blob.data(), &kv.hash, 8);
	memcpy(blob.data() + 8, &s, 4);
	memcpy(blob.data() + 12, &n, 4);
	return blob;
}

void FakeCompute::compute(StepJob &&j)
{
	WorkMeter::Outside o(m.meter);
	const uint32_t run_no = j.run.no, request = env.request_no(j.run.request);
	const char *bad = nullptr;
	auto ref = env.refs.find(request);
	if (loading || !ok)
		bad = "without its shard loaded";
	else if (steps.count(run_no))
		bad = "while a step of it is being computed";
	else if (ref != env.refs.end() && j.step > ref->second.last())
		bad = "beyond its last step";
	if (bad) {
		env.record.log(std::format("node {}: WRONG: request {} step {} asked of the compute side {}", m.id, request, j.step, bad));
	}
	FakeStep r;
	r.job = std::move(j);
	r.no = ++serial;
	r.ready = true;
	r.asked = r.wait_from = env.queue.now;
	// a node of a stage that reads tables (the simulation's: stage 0) reads the step's rows of its storage first, its CPU
	// free meanwhile, if it holds them; else they came with the step, of a node that does (R(g, i), protocol/base/names.h)
	std::optional<uint64_t> rows;
	const int g = env.layout.stage(shard);
	const bool given = env.layout.reads_tables(g) && !tables_loaded;
	if (!bad && r.job.rows.size() != (given ? env.config.model.rows_bytes(r.job.T) : 0))
		env.record.log(std::format("node {}: WRONG: request {} step {}: {} bytes of rows given, for {}", m.id, request, r.job.step,
				  r.job.rows.size(), given ? env.config.model.rows_bytes(r.job.T) : 0));
	if (!bad && env.layout.reads_tables(g) && !given) {
		if (const uint64_t ns = rows_read_ns(r.job.T)) {
			rows = ns;
			r.ready = false;
		}
	} else if (!bad && given && !store.tables.count(g))	// (given, with the tables in its own storage: read of that)
		counts.rows_remote++;
	if (!bad && env.model.hands_in(g)) {	// the stage before's handoff first: its sum waited for, nothing of its own given
		begin(r);
		r.ready = false;
		r.waiting = true;
		r.allreduce = handoff_round;
		r.own = 0;
		m.answer([this, epoch = load_epoch, run_no, kv_cache_version = r.job.kv_cache_version, step = r.job.step](Node &k) {
			k.input(m.clock(), Computed::partial({ epoch, run_no, kv_cache_version, step }, handoff_round, {}));
		});
	}
	const uint64_t no = r.no;
	steps[run_no] = std::move(r);
	if (rows)	// a step's read in the storage's queue
		m.storage_ask(device::StorageTier::step, [ns = *rows] { return ns; }, [this, run_no, no] {
			auto it = steps.find(run_no);
			if (it != steps.end() && it->second.no == no) {
				it->second.ready = true;
				schedule();
			}
		});
	schedule();
}

// The head's rows of this shard on the last stage's input, a stretch of their own: one at a time a request
void FakeCompute::head(const RunId &run, int32_t step, std::vector<char> &&input)
{
	const uint32_t run_no = run.no;
	WorkMeter::Outside o(m.meter);
	const char *bad = loading || !ok		? "without its shard loaded"
			  : heads.count(run_no)		? "while the head of it is being computed"
			  : env.layout.last_stage(shard)	? "on the last stage"
							: nullptr;
	if (bad) {
		env.record.log(std::format("node {}: WRONG: request {} step {}: the head's rows asked of the compute side {}", m.id, env.request_no(run.request), step, bad));
		return;
	}
	FakeStep r;
	r.job.run = run;
	r.job.step = step;
	r.job.T = 1;
	r.job.hidden = std::move(input);
	r.head = true;
	r.no = ++serial;
	r.ready = true;
	heads[run_no] = std::move(r);
	schedule();
}

uint64_t FakeCompute::rows_read_ns(int T) const
{
	return env.config.device.storage.ns(env.config.model.rows_of(T), env.config.model.rows_bytes(T));
}

// the CPU to the step to go first of those that want it, taken from the step computing if that one goes after it. The
// head's rows of a request go as a step of one token, before a step of as many (another stage waits for them)
void FakeCompute::schedule()
{
	if (!busy)	// no low work on the core until a stretch begins
		m.core.low_none();
	if (loading || hung || (steps.empty() && heads.empty() && copies.empty()))
		return;
	auto before = [](const FakeStep &a, const FakeStep &b) {
		return step_claim(a.job.T, a.job.run) < step_claim(b.job.T, b.job.run);
	};
	FakeStep *pick = nullptr;
	for (auto *mp : { &copies, &heads, &steps })
		for (auto &[k, r] : *mp)
			if (r.ready && (!pick || before(r, *pick)))
				pick = &r;
	if (!pick)
		return;
	if (busy) {		// a step forgotten meanwhile ends its stretch
		FakeStep *cur = nullptr;
		for (auto *mp : { &copies, &heads, &steps })
			if (auto it = mp->find(running); it != mp->end() && it->second.no == running_no)
				cur = &it->second;
		if (!cur || cur->copy || !before(*pick, *cur))	// a copy is not cut: the runtime's holds the CPU
			return;
		cur->left = piece_dt - std::min(piece_dt, m.core.idle(piece_start, env.queue.now));	// what the core had for it so far
		cur->cut = true;
		cur->ready = true;
		busy = false;
		stretch = ++serial;	// its stretch's end does nothing
	}
	FakeStep &r = *pick;
	const uint32_t run_no = r.job.run.no;
	if (!r.begun && !r.head && !r.copy)
		begin(r);
	r.ready = false;
	busy = true;
	running = run_no;
	running_no = r.no;
	const uint64_t stretch_no = stretch = ++serial, step_no = r.no;
	r.begun = true;
	const int g = env.layout.stage(shard);
	// the last two, about the handoff: up to what the stage hands on, then the rest of them (stretch_done)
	const bool last_two = !r.head && env.model.hands_off(g) && r.allreduces_done == env.model.own_allreduces(g);
	const double tail = last_two ? env.model.tail_ns(g, r.job.T) : 0;
	const double compute_ns = r.handed ? tail : (last_two ? 2 : 1) * env.model.stretch_ns(g, r.job.T) - tail;
	// a copy: its bytes read and written at the device's memory bandwidth, as the runtime charges it (device/memory.h)
	const uint64_t dt = r.cut ? r.left
			    : r.copy ? device::roofline(0, 0, device::copied(r.copy_bytes), env.config.device.gbs)
				     : (uint64_t)((r.head || r.head_rows ? env.config.model.head_ms * 1e6 : compute_ns) * (env.slow.empty() ? 1.0 : env.slow[m.id]));
	r.cut = false;
	m.core.low_from(env.queue.now);
	piece_start = env.queue.now;
	piece_dt = dt;
	piece_end = m.core.low_end(env.queue.now, dt);
	m.later_for(piece_end - env.queue.now, [this, run_no, step_no, stretch_no] { stretch_done(run_no, step_no, stretch_no); });
}

void FakeCompute::begin(FakeStep &r)
{
	const uint32_t request = env.request_no(r.job.run.request);
	FakeKvCache &kv = kv_caches.try_emplace(r.job.run.no, FakeKvCache{ 0, simulator::kv_cache0(shard, request), r.job.run.request }).first->second;
	if (kv.n_past != r.job.pos) {
		env.record.log(std::format("node {}: WRONG: request {} step {} given at {}, the KV cache is at {}", m.id, request,
			 r.job.step, r.job.pos, kv.n_past));
	}
	r.acc = simulator::input(r.job.pos, r.job.tokens, r.job.hidden.empty() ? 0 : simulator::digest(r.job.hidden));
	if (env.layout.P < 2)
		r.acc = mix64(r.acc, kv.hash);
	r.begun = true;
}

// a stretch of a step computed (unless high work charged meanwhile put its end later): the next all-reduce, or the
// step's end
void FakeCompute::stretch_done(uint32_t run_no, uint64_t step_no, uint64_t stretch_no)
{
	if (!busy || stretch != stretch_no)
		return;
	if (const uint64_t e = m.core.low_end(piece_start, piece_dt); e > env.queue.now) {
		piece_end = e;
		m.later_for(e - env.queue.now, [this, run_no, step_no, stretch_no] { stretch_done(run_no, step_no, stretch_no); });
		return;
	}
	busy = false;
	if (auto c = copies.find(run_no); c != copies.end() && c->second.no == step_no) {
		copy_done(run_no);
		schedule();
		return;
	}
	if (auto h = heads.find(run_no); h != heads.end() && h->second.no == step_no) {
		head_done(run_no);
		schedule();
		return;
	}
	auto it = steps.find(run_no);
	if (it == steps.end() || it->second.no != step_no) {	// forgotten meanwhile
		schedule();
		return;
	}
	FakeStep &r = it->second;
	const uint32_t kv_cache_version = r.job.kv_cache_version, epoch = load_epoch;
	const int32_t step = r.job.step;
	const bool own_done = r.allreduces_done >= env.model.own_allreduces(env.layout.stage(shard));
	if (own_done && env.layout.last_stage(shard) && r.job.final && !r.head_rows) {
		// the last stage's layers done: the head's input to the protocol at once (every other shard's rows take it), then
		// this shard's rows of it, as the runtime's compute goes on
		r.head_rows = r.ready = true;
		if (env.layout.S > 1)
			m.answer([this, epoch, run_no, kv_cache_version, step,
				  input = simulator::bytes(simulator::head_input(r.acc), env.config.model.head_in_bytes)](Node &k) mutable {
				k.input(m.clock(), Computed::hidden({ epoch, run_no, kv_cache_version, step }, std::move(input)));
			});
		schedule();
		return;
	}
	if (own_done && !r.handed && env.model.tail_ns(env.layout.stage(shard), r.job.T) > 0) {
		// what the stage hands on is made, and given at once; its partial sum of the handoff is computed yet
		r.handed = r.ready = true;
		m.answer([this, epoch, run_no, kv_cache_version, step, handed = simulator::bytes(simulator::hidden(r.acc), env.model.handed_bytes() * r.job.T)](Node &k) mutable {
			k.input(m.clock(), Computed::hidden({ epoch, run_no, kv_cache_version, step }, std::move(handed)));
		});
		schedule();
		return;
	}
	if (r.allreduces_done >= env.model.n_allreduces(shard, r.job.final)) {
		finish(run_no);
		schedule();
		return;
	}
	std::vector<char> partial;
	if (!own_done) {	// this shard's partial sum: what any node of the shard would give
		const AllreduceBytes &b = env.model.shape.stages[(size_t)env.layout.stage(shard)].allreduces[(size_t)r.allreduces_done];
		r.own = b.own * r.job.T;
		partial = simulator::partial_value(simulator::partial(kv_caches[run_no].hash, r.acc, r.allreduces_done), (b.own + b.added) * r.job.T,
					       r.own, env.layout.P);
		r.allreduce = (uint32_t)r.allreduces_done;
	} else {		// the head: the best token of this shard's rows of it, all its own
		r.own = 8;
		partial = argmax_bytes(simulator::head(simulator::digest_of_bytes(simulator::head_input(r.acc), env.config.model.head_in_bytes), shard,
						       env.layout.S, env.config.model.vocab));
		r.allreduce = head_round;
	}
	r.allreduces_done++;
	const uint32_t allreduce = r.allreduce;
	r.waiting = true;
	r.wait_from = env.queue.now;
	m.answer([this, epoch, run_no, kv_cache_version, step, allreduce, own = r.own, partial = std::move(partial)](Node &k) mutable {
		k.input(m.clock(), Computed::partial({ epoch, run_no, kv_cache_version, step }, allreduce, std::move(partial), own));
	});
	schedule();
}

// What the protocol gives a step waiting at an all-reduce: the partial sums, a slice of them, or the sum
void FakeCompute::allreduce_in(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, AllreduceInput &&in)
{
	WorkMeter::Outside o(m.meter);
	switch (in.what) {
	case AllreduceInput::Kind::partials:
		add(run_no, kv_cache_version, step, allreduce, std::move(in.parts));
		return;
	case AllreduceInput::Kind::slice:
		add_slice(run_no, kv_cache_version, step, allreduce, in.slice, std::move(in.parts));
		return;
	case AllreduceInput::Kind::sum:
		sum_in(run_no, kv_cache_version, step, allreduce, std::move(in.sum));
		return;
	}
}

// An all-reduce's sum, as protocol/base/reduce.h makes it: of partial sums of one size, their own bytes in rank order (as many as
// the step waiting gave its own), then a value of the rest's size whose every slice says the hash of that slice of the
// partial sums in rank order (model/fake_model.h's add_sliced), at least 8 bytes; of the head's partial sums, the best of
// them all (argmax_of). A function of the partial sums alone. The step goes on with it, and it is given back to the
// protocol at once (as the runtime's comes before the step's next partial sum).
void FakeCompute::add(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials)
{
	const FakeStep *r = waiting_at(run_no, kv_cache_version, step, allreduce);
	std::vector<char> out;
	std::string why;
	if (allreduce == head_round)
		out = argmax_of(partials, why);
	else if (!partials.empty() && std::all_of(partials.begin(), partials.end(), [&](const auto &p) { return p.size() == partials[0].size(); })) {
		const size_t n = partials[0].size(), own = std::min(r ? r->own : 0, n);
		out = reduce_with(partials, n - own, [this](char *o, const std::vector<const char *> &in, size_t added) {
			simulator::add_sliced(o, in, added, env.layout.P);
		}, why);
		out.resize(std::max<size_t>(out.size(), 8), 0);
	}
	if (out.size() < 8) {
		env.record.log(std::format("node {}: WRONG: request {} step {} all-reduce {}: partial sums given that do not add up", m.id,
			 r ? env.request_no(r->job.run.request) : 0, step, allreduce));
		return;
	}
	if (!r)
		return;
	const uint32_t epoch = load_epoch;
	m.later_for(0, [this, epoch, run_no, kv_cache_version, step, allreduce, s = out]() mutable {
		m.protocol_call([this, epoch, run_no, kv_cache_version, step, allreduce, s = std::move(s)]() mutable {
			m.node->input(m.clock(), Computed::sum({ epoch, run_no, kv_cache_version, step }, allreduce, std::move(s)));
		});
	});
	sum_in(run_no, kv_cache_version, step, allreduce, std::move(out));
}

// A slice of an all-reduce's partial sums: that slice of the sum (as add makes it: model/fake_model.h's add_range), its own
// rank's own bytes before it, given back to the protocol at once; the step waits on for the sum
void FakeCompute::add_slice(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, uint32_t slice,
			    std::vector<std::vector<char>> &&slices)
{
	const FakeStep *r = waiting_at(run_no, kv_cache_version, step, allreduce);
	if (!r)		// nothing to add for (its own bytes are the step's)
		return;
	const size_t own = r->own;
	bool fits = slices.size() > slice && allreduce != head_round;
	const size_t n = fits ? slices[slice].size() - std::min(own, slices[slice].size()) : 0;	// a slice's, to add
	for (size_t k = 0; fits && k < slices.size(); k++)
		fits = slices[k].size() == n + (k == slice ? own : 0);
	if (!fits) {
		env.record.log(std::format("node {}: WRONG: request {} step {} all-reduce {}: slices given that do not add up", m.id,
			 env.request_no(r->job.run.request), step, allreduce));
		return;
	}
	std::string why;
	std::vector<char> out = reduce_with(slices, n, [](char *o, const std::vector<const char *> &in, size_t added) {
		simulator::add_range(o, in, 0, added);
	}, why);
	const uint32_t epoch = load_epoch;
	when_free([this, epoch, run_no, kv_cache_version, step, allreduce, s = std::move(out)] {
		m.protocol_call([this, epoch, run_no, kv_cache_version, step, allreduce, s]() mutable {
			m.node->input(m.clock(), Computed::sum({ epoch, run_no, kv_cache_version, step }, allreduce, std::move(s)));
		});
	});
}

void FakeCompute::when_free(std::function<void()> &&f)
{
	if (m.core_free()) {
		m.later_for(0, std::move(f));
		return;
	}
	const uint64_t now = env.queue.now, at = m.core.free_at();
	m.later_for(at > now ? at - now : 1000, [this, f = std::move(f)]() mutable { when_free(std::move(f)); });
}

FakeCompute::FakeStep *FakeCompute::waiting_at(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce)
{
	auto it = steps.find(run_no);
	if (it == steps.end())
		return nullptr;
	FakeStep &r = it->second;
	if (!r.waiting || r.job.kv_cache_version != kv_cache_version || r.job.step != step || allreduce != r.allreduce)
		return nullptr;
	return &r;
}

void FakeCompute::sum_in(uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum)
{
	FakeStep *rp = waiting_at(run_no, kv_cache_version, step, allreduce);
	if (!rp || sum.size() < 8)
		return;
	FakeStep &r = *rp;
	r.waiting = false;
	(allreduce == handoff_round ? r.waited_in : r.waited) += env.queue.now - r.wait_from;
	r.waits += allreduce != handoff_round;
	if (allreduce != head_round) {	// (the handoff's too: before the step's first stretch)
		r.acc = mix64(r.acc, simulator::sum_said(sum, r.own, env.layout.P));
		r.ready = true;
		schedule();
		return;
	}
	memcpy(&r.token, sum.data(), 4);
	const uint64_t step_no = r.no;
	m.later_for(0, [this, run_no, step_no] {
		auto i2 = steps.find(run_no);
		if (i2 == steps.end() || i2->second.no != step_no)
			return;
		finish(run_no);
		schedule();
	});
}

// the step's end: the KV cache takes it in; what the stage hands on, unless it was given already (and its partial sum of
// the handoff, if it hands one off, after it), or the step's token
void FakeCompute::finish(uint32_t run_no)
{
	FakeStep r = std::move(steps[run_no]);
	steps.erase(run_no);
	FakeKvCache &kv = kv_caches[run_no];
	std::vector<char> handed, handoff;	// of the KV cache the step began with, as its other partial sums
	if (!env.layout.last_stage(shard)) {
		if (!r.handed)
			handed = simulator::bytes(simulator::hidden(r.acc), env.model.handed_bytes() * r.job.T);
		if (env.model.hands_off(env.layout.stage(shard)))
			handoff = simulator::partial_value(simulator::partial(kv.hash, r.acc, handoff_round),
							   env.model.shape.stages[(size_t)env.layout.stage(shard)].handoff.added * r.job.T, 0, env.layout.P);
	}
	kv.hash = simulator::next_kv_cache(kv.hash, r.acc);
	kv.n_past = r.job.pos + r.job.T;
	const uint32_t request = env.request_no(r.job.run.request);
	if (env.step_account && m.id < env.layout.S) {	// (with several nodes a shard: those of the first node of each, which ask one another)
		std::vector<StepAccount::StepTimes> &by_stage = env.step_account->steps[{ request, r.job.step }];
		by_stage.resize((size_t)env.layout.G);
		by_stage[(size_t)env.layout.stage(shard)] = StepAccount::StepTimes{ r.asked, env.queue.now, r.waited_in, r.waited, r.waits, m.id };
	}
	auto ref = env.refs.find(request);	// bit for bit the KV cache of the request computed in one place
	if (ref != env.refs.end() && r.job.step < (int32_t)ref->second.kv_cache_hash.size() && ref->second.kv_cache_hash[r.job.step][shard] != kv.hash) {
		env.record.log(std::format("node {}: WRONG: request {} step {} on shard {}: the KV cache is not the reference's", m.id,
			 request, r.job.step, shard));
	}
	StepResult d;
	if (env.layout.last_stage(shard) && r.job.final) {	// one shard: no all-reduce of the head
		d.has_token = true;
		d.token = env.layout.S < 2 ? simulator::head(simulator::digest_of_bytes(simulator::head_input(r.acc), env.config.model.head_in_bytes), 0, 1, env.config.model.vocab).token
				      : r.token;
	}
	const uint32_t epoch = load_epoch, kv_cache_version = r.job.kv_cache_version;
	const int32_t step = r.job.step;
	m.answer([this, epoch, run_no, kv_cache_version, step, d = std::move(d), handed = std::move(handed), handoff = std::move(handoff)](Node &k) mutable {
		if (!handed.empty())
			k.input(m.clock(), Computed::hidden({ epoch, run_no, kv_cache_version, step }, std::move(handed)));
		if (!handoff.empty())
			k.input(m.clock(), Computed::partial({ epoch, run_no, kv_cache_version, step }, handoff_round, std::move(handoff)));
		k.input(m.clock(), Computed::done({ epoch, run_no, kv_cache_version, step }, std::move(d)));
	});
}

// the head's rows of a request computed: the best token of them, to the protocol (head_made)
void FakeCompute::head_done(uint32_t run_no)
{
	const FakeStep r = std::move(heads[run_no]);
	heads.erase(run_no);
	std::vector<char> best = argmax_bytes(simulator::head(simulator::digest(r.job.hidden), shard, env.layout.S, env.config.model.vocab));
	const uint32_t epoch = load_epoch;
	const int32_t step = r.job.step;
	m.answer([this, epoch, run_no, step, best = std::move(best)](Node &k) mutable {
		k.input(m.clock(), Computed::head({ epoch, run_no, 0, step }, std::move(best)));
	});
}

// A step the protocol no longer wants still calls back now and then (a real compute side finishes
// what it began): with the KV cache version it was given, and data that is not what it should be
void FakeCompute::late_callback(const FakeStep &r)
{
	if (env.config.bugs.forgotten_answer <= 0 || !r.begun || m.cb.uniform() >= env.config.bugs.forgotten_answer)
		return;
	counts.forgotten_answers++;
	const StepJob job = r.job;
	const uint32_t epoch = load_epoch;
	const int allreduce = r.allreduces_done;
	const uint64_t acc = r.acc ^ 0x5a5a5a5a5a5a5a5aULL;
	m.later_for((uint64_t)(env.config.model.step_ms * 1e6 * m.cb.uniform()), [this, job, epoch, allreduce, acc] {
		m.protocol_call([this, job, epoch, allreduce, acc] {
			Node &k = *m.node;
			const int g = env.layout.stage(shard);
			if (allreduce < env.model.own_allreduces(g)) {
				const AllreduceBytes &b = env.model.shape.stages[(size_t)g].allreduces[(size_t)allreduce];
				k.input(m.clock(), Computed::partial({ epoch, job.run.no, job.kv_cache_version, job.step }, (uint32_t)allreduce, simulator::bytes(acc, (b.own + b.added) * job.T), b.own * job.T));
			}
			StepResult d;
			if (!env.layout.last_stage(shard))
				k.input(m.clock(), Computed::hidden({ epoch, job.run.no, job.kv_cache_version, job.step }, simulator::bytes(simulator::hidden(acc), env.model.handed_bytes() * job.T)));
			else if (job.final) {
				d.has_token = true;
				d.token = (int32_t)(acc % (uint64_t)env.config.model.vocab);
			}
			k.input(m.clock(), Computed::done({ epoch, job.run.no, job.kv_cache_version, job.step }, std::move(d)));
		});
	});
}

// the run's KV cache goes, with its step and its copy under way; the head's rows asked of the run are of no KV cache
void FakeCompute::drop_kv_cache(uint32_t run_no)
{
	WorkMeter::Outside o(m.meter);
	auto r = steps.find(run_no);
	if (r != steps.end())
		late_callback(r->second);
	kv_caches.erase(run_no);
	steps.erase(run_no);
	copies.erase(run_no);
}

void FakeCompute::run_over(uint32_t run_no)
{
	drop_kv_cache(run_no);
	WorkMeter::Outside o(m.meter);
	heads.erase(run_no);
}

// asked between two steps: the KV cache's bytes, once copied (the CPU taken, as by the runtime's)
void FakeCompute::snapshot(const RunId &run, uint32_t kv_cache_version)
{
	const uint32_t run_no = run.no;
	WorkMeter::Outside o(m.meter);
	if (loading || !ok || steps.count(run_no)) {
		env.record.log(std::format("node {}: WRONG: request {}'s state asked for {}", m.id, env.request_no(run.request),
			 steps.count(run_no) ? "while a step of it is being computed" : "without its shard loaded"));
	}
	auto at = kv_caches.find(run_no);
	copy(run, kv_cache_version, 1, env.model.kv_cache_bytes(env.layout.stage(shard), at == kv_caches.end() ? 0 : at->second.n_past));
}

// a KV cache put in place, the CPU taken to copy it in before the request's next step: bytes that are not a KV cache of
// this shard at that position are the protocol's error
void FakeCompute::restore(const RunId &run, uint32_t kv_cache_version, int32_t n_past, std::vector<char> &&blob)
{
	const uint32_t run_no = run.no;
	WorkMeter::Outside o(m.meter);
	auto r = steps.find(run_no);
	if (r != steps.end())
		late_callback(r->second);
	steps.erase(run_no);
	FakeKvCache &kv = kv_caches[run_no];
	kv.n_past = n_past;
	kv.request = run.request;
	int32_t q = -1, n = -1;
	if (blob.size() >= 16) {
		memcpy(&kv.hash, blob.data(), 8);
		memcpy(&q, blob.data() + 8, 4);
		memcpy(&n, blob.data() + 12, 4);
	}
	const bool size_ok = blob.size() == kv_cache_blob(shard, FakeKvCache{ n_past, 0, {} }).size();
	if (loading || !ok || q != shard || n != n_past || !size_ok) {
		env.record.log(std::format("node {}: WRONG: request {} restored on shard {} at {} from {} bytes of shard {} at {}{}", m.id,
			 env.request_no(run.request), shard, n_past, blob.size(), q, n, loading || !ok ? ", its shard not read" : ""));
	}
	copy(run, kv_cache_version, 2, blob.size());
}

// A KV cache's copy of `bytes` (kind: FakeStep::copy), on the CPU as a step of one token of its request: before the
// request's steps, as the runtime does it in the request's turn
void FakeCompute::copy(const RunId &run, uint32_t kv_cache_version, uint8_t kind, size_t bytes)
{
	FakeStep c;
	c.job.run = run;
	c.job.kv_cache_version = kv_cache_version;
	c.job.T = 1;
	c.copy = kind;
	c.copy_bytes = bytes;
	c.no = ++serial;
	c.ready = true;
	copies[run.no] = std::move(c);
	schedule();
}

void FakeCompute::copy_done(uint32_t run_no)
{
	const FakeStep c = std::move(copies[run_no]);
	copies.erase(run_no);
	if (c.copy != 1 || mute)
		return;
	auto it = kv_caches.find(run_no);
	const FakeKvCache kv = it == kv_caches.end() ? FakeKvCache{ 0, simulator::kv_cache0(shard, env.request_no(c.job.run.request)), c.job.run.request } : it->second;
	const uint32_t epoch = load_epoch;
	snapshots_coming[c.no] = run_no;
	m.answer([this, no = c.no, epoch, run_no, kv_cache_version = c.job.kv_cache_version, n_past = kv.n_past, blob = kv_cache_blob(shard, kv)](Node &k) mutable {
		snapshots_coming.erase(no);
		k.input(m.clock(), Computed::snapshot({ epoch, run_no, kv_cache_version }, n_past, std::move(blob)));
	});
}

// A shard load: every KV cache goes. Read from storage, at its rate: a shard the storage does not hold (the protocol pulls
// one into it first) is no read, and fails. A read that a later one replaced still ends, and says so with its load
// epoch. The shard goes, every KV cache and step with it; a load being read comes to nothing (load_no moves on)
void FakeCompute::load(int q, uint32_t epoch)
{
	WorkMeter::Outside o(m.meter);
	for (const auto &[k, r] : steps)
		late_callback(r);
	kv_caches.clear();
	steps.clear();
	heads.clear();
	copies.clear();
	loading = true;
	ok = false;
	shard = q;
	tables_loaded = store.tables.count(env.layout.stage(q)) > 0;
	load_epoch = epoch;
	const uint64_t no = load_no = ++serial;
	const bool warm = env.config.model.warm && m.incarnation == 1 && env.queue.now < 1000000000ULL;
	const bool stored = store.shards.count(q) > 0;
	const uint64_t bytes = env.model.shape.stages[(size_t)env.layout.stage(q)].shard_bytes;
	const uint64_t read_ns = stored && !warm ? env.config.device.storage.ns(1, bytes) : 0;
	auto loaded = [this, no, q, epoch] {
		const bool read_ok = store.shards.count(q) > 0;	// as the storage holds it now
		if (load_no == no) {
			loading = false;
			ok = read_ok;
			schedule();
		}
		m.answer([this, epoch, read_ok](Node &k) { k.input(m.clock(), Computed::loaded(epoch, read_ok)); });
	};
	if (read_ns)	// a load's read in the storage's queue
		m.storage_ask(device::StorageTier::others, [read_ns] { return read_ns; }, std::move(loaded));
	else
		m.later_for(0, std::move(loaded));
}

void FakeCompute::corrupt()
{
	for (auto &[k, kv] : kv_caches)
		kv.hash ^= 1;
}

}	// namespace simulator
