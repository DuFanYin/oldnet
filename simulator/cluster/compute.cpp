// The simulation's compute side (compute.h, fake_model.h). A node has one CPU; each request has at most one step
// being computed, all-reduces + 1 stretches of compute, waiting at each all-reduce for the stage's partial sums
// (allreduce_in) while the CPU goes to another request's step in the runtime's order (step_claim). With a handoff
// (World::hands_off) a step waits for the stage before's sum before it computes, and a stage that hands
// one off gives what it hands on and its partial sum of it at its end. It holds the
// protocol to the contract of ComputeSide and writes WRONG where the protocol breaks it. Its answers reach the
// protocol a little later, as the runtime's do (FakeModel::cb_ms).
#include "simulator/cluster/compute.h"
#include "simulator/cluster/fake_model.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>
#include <string>

using namespace protocol;

namespace simulator {

// A KV cache's bytes, as a snapshot or a checkpoint carries them: its hash, its shard and position, then its
// real size (FakeModel::kv_cache_mb); 16 bytes with tiny
std::vector<char> FakeCompute::kv_cache_blob(int q, const FakeKvCache &kv) const
{
	std::vector<char> blob(w.kv_cache_bytes(kv.n_past), 0);
	const int32_t s = q, n = kv.n_past;
	memcpy(blob.data(), &kv.hash, 8);
	memcpy(blob.data() + 8, &s, 4);
	memcpy(blob.data() + 12, &n, 4);
	return blob;
}

void FakeCompute::compute(StepJob &&j)
{
	Machine::Outside o(m);
	const uint32_t request_id = j.request_id;
	const char *bad = nullptr;
	auto ref = w.refs.find(request_id);
	if (loading || !ok)
		bad = "without its shard loaded";
	else if (steps.count(request_id))
		bad = "while a step of it is being computed";
	else if (ref != w.refs.end() && j.step > ref->second.last())
		bad = "beyond its last step";
	if (bad) {
		w.log(std::format("node {}: WRONG: request {} step {} asked of the compute side {}", m.id, request_id, j.step, bad));
	}
	FakeStep r;
	r.job = std::move(j);
	r.no = ++w.serial;
	r.ready = true;
	// a node of a stage that reads tables (the simulation's: stage 0) has the step's rows first, its CPU free meanwhile:
	// from its storage if it holds them, else from one that does; from none: the shard cannot be computed here, as one
	// whose load failed (the runtime's: the KV cache lost, the load failed)
	std::optional<uint64_t> rows;
	const int g = w.layout.stage(shard);
	if (!bad && w.layout.reads_tables(g) && w.layout.holds_tables(m.id, g)) {
		if (const uint64_t ns = rows_read_ns(r.job.T)) {
			rows = m.storage_reserve(w.now, ns) - w.now;
			r.ready = false;
		}
	} else if (!bad && w.layout.reads_tables(g)) {
		if (!(rows = rows_ns(g, r.job.T))) {
			w.rows_none++;
			m.answer([this, e = load_epoch, request_id, v = r.job.kv_cache_version](Node &k) {
				k.kv_cache_lost(w.now, e, request_id, v);
				k.loaded(w.now, e, false);
			});
			return;
		}
		r.ready = false;
		w.rows_remote++;
	}
	if (!bad && w.hands_in(g)) {	// the stage before's handoff first: its sum waited for, nothing of its own given
		begin(r);
		r.ready = false;
		r.waiting = true;
		r.allreduce = handoff_allreduce;
		r.own = 0;
		m.answer([this, epoch = load_epoch, request_id, kv_cache_version = r.job.kv_cache_version, step = r.job.step](Node &k) {
			k.partial_out(w.now, epoch, request_id, kv_cache_version, step, handoff_allreduce, {}, 0);
		});
	}
	const uint64_t no = r.no;
	steps[request_id] = std::move(r);
	if (rows)
		m.later_for(*rows, [this, request_id, no] {
			auto it = steps.find(request_id);
			if (it != steps.end() && it->second.no == no) {
				it->second.ready = true;
				schedule();
			}
		});
	schedule();
}

// The head's rows of this shard on the last stage's input, a stretch of their own: one at a time a request
void FakeCompute::head(uint32_t request_id, int32_t step, std::vector<char> &&input)
{
	Machine::Outside o(m);
	const char *bad = loading || !ok		? "without its shard loaded"
			  : heads.count(request_id)		? "while the head of it is being computed"
			  : w.layout.last_stage(shard)	? "on the last stage"
							: nullptr;
	if (bad) {
		w.log(std::format("node {}: WRONG: request {} step {}: the head's rows asked of the compute side {}", m.id, request_id, step, bad));
		return;
	}
	FakeStep r;
	r.job.request_id = request_id;
	r.job.step = step;
	r.job.T = 1;
	r.job.hidden = std::move(input);
	r.head = true;
	r.no = ++w.serial;
	r.ready = true;
	heads[request_id] = std::move(r);
	schedule();
}

std::optional<uint64_t> FakeCompute::rows_ns(int g, int T)
{
	const FakeModel &md = w.host.model;
	const device::StorageSpec &s = w.host.device.storage;
	for (const int h : rows_order(w.layout, m.id, g))
		if (hosts.running(h) && net.conn(m.id, h)) {
			Machine &there = peer(h).m;
			// a table's rows asked at t: the question there, read in its storage's turn, the answer back
			auto table = [&](uint64_t t, int rows, double row_bytes) {
				const double n = (double)T * rows;
				t += net.latency(m.id, h, 12 + (size_t)n * 4);
				t = there.storage_reserve(t, s.ns((uint64_t)n, (uint64_t)(n * row_bytes)));
				return t + net.latency(h, m.id, 8 + (size_t)(n * row_bytes));
			};
			return table(table(w.now, md.rows_embd, md.row_embd_bytes), md.rows_ple, md.row_ple_bytes) - w.now;
		}
	return std::nullopt;
}

uint64_t FakeCompute::rows_read_ns(int T) const
{
	const device::StorageSpec &s = w.host.device.storage;
	const FakeModel &md = w.host.model;
	return s.ns((uint64_t)T * md.rows_embd, (uint64_t)((double)T * md.rows_embd * md.row_embd_bytes)) +
	       s.ns((uint64_t)T * md.rows_ple, (uint64_t)((double)T * md.rows_ple * md.row_ple_bytes));
}

// the CPU to the step to go first of those that want it, taken from the step computing if that one goes after it. The
// head's rows of a request go as a step of one token, before a step of as many (another stage waits for them)
void FakeCompute::schedule()
{
	if (!busy)	// no low work on the core until a stretch begins
		m.core.low_none();
	if (loading || (steps.empty() && heads.empty()))
		return;
	bool held = false;		// the broken compute side: a step begun keeps the others out
	if (w.host.bugs.hold)
		for (const auto *mp : { &heads, &steps })
			for (const auto &[k, r] : *mp)
				held = held || r.begun;
	auto before = [](const FakeStep &a, const FakeStep &b) {
		return step_claim(a.job.T, a.job.request_id) < step_claim(b.job.T, b.job.request_id);
	};
	FakeStep *pick = nullptr;
	for (auto *mp : { &heads, &steps })
		for (auto &[k, r] : *mp)
			if (r.ready && (!held || r.begun) && (!pick || before(r, *pick)))
				pick = &r;
	if (!pick)
		return;
	if (busy) {		// a step forgotten meanwhile ends its stretch
		FakeStep *cur = nullptr;
		for (auto *mp : { &heads, &steps })
			if (auto it = mp->find(running); it != mp->end() && it->second.no == running_no)
				cur = &it->second;
		if (w.host.bugs.hold || !cur || !before(*pick, *cur))
			return;
		cur->left = piece_dt - std::min(piece_dt, m.core.idle(piece_start, w.now));	// what the core had for it so far
		cur->cut = true;
		cur->ready = true;
		busy = false;
		stretch = ++w.serial;	// its stretch's end does nothing
	}
	FakeStep &r = *pick;
	const uint32_t request_id = r.job.request_id;
	if (!r.begun && !r.head)
		begin(r);
	r.ready = false;
	busy = true;
	running = request_id;
	running_no = r.no;
	const uint64_t stretch_no = stretch = ++w.serial, step_no = r.no;
	r.begun = true;
	const int g = w.layout.stage(shard);
	const double stretches = !r.head && w.hands_off(g) && r.allreduces_done == w.own_allreduces(g) ? 2 : 1;	// the last, about the handoff
	const uint64_t dt = r.cut ? r.left
				  : (uint64_t)((r.head ? w.host.model.head_ms * 1e6 : stretches * w.stretch_ns(g, r.job.T)) * (w.slow.empty() ? 1.0 : w.slow[m.id]));
	r.cut = false;
	m.core.low_from(w.now);
	piece_start = w.now;
	piece_dt = dt;
	piece_end = m.core.low_end(w.now, dt);
	m.later_for(piece_end - w.now, [this, request_id, step_no, stretch_no] { stretch_done(request_id, step_no, stretch_no); });
}

void FakeCompute::begin(FakeStep &r)
{
	const uint32_t request_id = r.job.request_id;
	FakeKvCache &kv = kv_caches.try_emplace(request_id, FakeKvCache{ 0, simulator::kv_cache0(shard, request_id) }).first->second;
	if (kv.n_past != r.job.pos) {
		w.log(std::format("node {}: WRONG: request {} step {} given at {}, the KV cache is at {}", m.id, request_id,
			 r.job.step, r.job.pos, kv.n_past));
	}
	r.acc = simulator::input(r.job.pos, r.job.tokens, r.job.hidden.empty() ? 0 : simulator::digest(r.job.hidden));
	if (w.layout.P < 2)
		r.acc = mix64(r.acc, kv.hash);
	r.begun = true;
}

// a stretch of a step computed (unless high work charged meanwhile put its end later): the next all-reduce, or the
// step's end
void FakeCompute::stretch_done(uint32_t request_id, uint64_t step_no, uint64_t stretch_no)
{
	if (!busy || stretch != stretch_no)
		return;
	if (const uint64_t e = m.core.low_end(piece_start, piece_dt); e > w.now) {
		piece_end = e;
		m.later_for(e - w.now, [this, request_id, step_no, stretch_no] { stretch_done(request_id, step_no, stretch_no); });
		return;
	}
	busy = false;
	if (auto h = heads.find(request_id); h != heads.end() && h->second.no == step_no) {
		head_done(request_id);
		schedule();
		return;
	}
	auto it = steps.find(request_id);
	if (it == steps.end() || it->second.no != step_no) {	// forgotten meanwhile
		schedule();
		return;
	}
	FakeStep &r = it->second;
	if (r.allreduces_done >= w.n_allreduces(shard, r.job.final)) {
		finish(request_id);
		schedule();
		return;
	}
	std::vector<char> partial, input;
	if (r.allreduces_done < w.own_allreduces(w.layout.stage(shard))) {	// this shard's partial sum: what any node of the shard would give
		const AllreduceBytes &b = w.allreduce_bytes[(size_t)w.layout.stage(shard)][(size_t)r.allreduces_done];
		r.own = b.own * r.job.T;
		partial = simulator::partial_value(simulator::partial(kv_caches[request_id].hash, r.acc, r.allreduces_done), (b.own + b.added) * r.job.T,
					       r.own, w.layout.P);
		r.allreduce = (uint32_t)r.allreduces_done;
	} else {		// the head: its input, then the best token of this shard's rows of it, all its own
		r.own = 8;
		input = simulator::bytes(simulator::head_input(r.acc), w.host.model.head_in_bytes);
		partial = argmax_bytes(simulator::head(simulator::digest(input), shard, w.layout.S, w.host.model.vocab));
		r.allreduce = head_allreduce;
	}
	r.allreduces_done++;
	const uint32_t allreduce = r.allreduce, kv_cache_version = r.job.kv_cache_version, epoch = load_epoch;
	const int32_t step = r.job.step;
	r.waiting = true;
	m.answer([this, epoch, request_id, kv_cache_version, step, allreduce, own = r.own, partial = std::move(partial),
		  input = std::move(input)](Node &k) mutable {
		if (allreduce == head_allreduce)
			k.hidden_out(w.now, epoch, request_id, kv_cache_version, step, std::move(input));
		k.partial_out(w.now, epoch, request_id, kv_cache_version, step, allreduce, std::move(partial), own);
	});
	schedule();
}

// What the protocol gives a step waiting at an all-reduce: the partial sums, a slice of them, or the sum
void FakeCompute::allreduce_in(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, AllreduceInput &&in)
{
	Machine::Outside o(m);
	switch (in.what) {
	case AllreduceInput::Kind::partials:
		add(request_id, kv_cache_version, step, allreduce, std::move(in.parts));
		return;
	case AllreduceInput::Kind::slice:
		add_slice(request_id, kv_cache_version, step, allreduce, in.slice, std::move(in.parts));
		return;
	case AllreduceInput::Kind::sum:
		sum_in(request_id, kv_cache_version, step, allreduce, std::move(in.sum));
		return;
	}
}

// An all-reduce's sum, as protocol/reduce.h makes it: of partial sums of one size, their own bytes in rank order (as many as
// the step waiting gave its own), then a value of the rest's size whose every slice says the hash of that slice of the
// partial sums in rank order (fake_model.h's add_sliced), at least 8 bytes; of the head's partial sums, the best of
// them all (argmax_of). A function of the partial sums alone. The step goes on with it, and it is given back to the
// protocol at once (as the runtime's comes before the step's next partial sum).
void FakeCompute::add(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials)
{
	const FakeStep *r = waiting_at(request_id, kv_cache_version, step, allreduce);
	std::vector<char> out;
	std::string why;
	if (allreduce == head_allreduce)
		out = argmax_of(partials, why);
	else if (!partials.empty() && std::all_of(partials.begin(), partials.end(), [&](const auto &p) { return p.size() == partials[0].size(); })) {
		const size_t n = partials[0].size(), own = std::min(r ? r->own : 0, n);
		out = reduce_with(partials, n - own, [this](char *o, const std::vector<const char *> &in, size_t added) {
			simulator::add_sliced(o, in, added, w.layout.P);
		}, why);
		out.resize(std::max<size_t>(out.size(), 8), 0);
	}
	if (out.size() < 8) {
		w.log(std::format("node {}: WRONG: request {} step {} all-reduce {}: partial sums given that do not add up", m.id,
			 request_id, step, allreduce));
		return;
	}
	if (!r)
		return;
	const uint32_t epoch = load_epoch;
	m.later_for(0, [this, epoch, request_id, kv_cache_version, step, allreduce, s = out]() mutable {
		m.protocol_call([this, epoch, request_id, kv_cache_version, step, allreduce, s = std::move(s)]() mutable {
			m.protocol->sum_out(w.now, epoch, request_id, kv_cache_version, step, allreduce, std::move(s));
		});
	});
	sum_in(request_id, kv_cache_version, step, allreduce, std::move(out));
}

// A slice of an all-reduce's partial sums: that slice of the sum (as add makes it: fake_model.h's add_range), its own
// rank's own bytes before it, given back to the protocol at once; the step waits on for the sum
void FakeCompute::add_slice(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, uint32_t slice,
			    std::vector<std::vector<char>> &&slices)
{
	const FakeStep *r = waiting_at(request_id, kv_cache_version, step, allreduce);
	if (!r)		// nothing to add for (its own bytes are the step's)
		return;
	const size_t own = r->own;
	bool fits = slices.size() > slice && allreduce != head_allreduce;
	const size_t n = fits ? slices[slice].size() - std::min(own, slices[slice].size()) : 0;	// a slice's, to add
	for (size_t k = 0; fits && k < slices.size(); k++)
		fits = slices[k].size() == n + (k == slice ? own : 0);
	if (!fits) {
		w.log(std::format("node {}: WRONG: request {} step {} all-reduce {}: slices given that do not add up", m.id,
			 request_id, step, allreduce));
		return;
	}
	std::string why;
	std::vector<char> out = reduce_with(slices, n, [](char *o, const std::vector<const char *> &in, size_t added) {
		simulator::add_range(o, in, 0, added);
	}, why);
	const uint32_t epoch = load_epoch;
	m.later_for(0, [this, epoch, request_id, kv_cache_version, step, allreduce, s = std::move(out)]() mutable {
		m.protocol_call([this, epoch, request_id, kv_cache_version, step, allreduce, s = std::move(s)]() mutable {
			m.protocol->sum_out(w.now, epoch, request_id, kv_cache_version, step, allreduce, std::move(s));
		});
	});
}

FakeCompute::FakeStep *FakeCompute::waiting_at(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce)
{
	auto it = steps.find(request_id);
	if (it == steps.end())
		return nullptr;
	FakeStep &r = it->second;
	if (!r.waiting || r.job.kv_cache_version != kv_cache_version || r.job.step != step || allreduce != r.allreduce)
		return nullptr;
	return &r;
}

void FakeCompute::sum_in(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum)
{
	FakeStep *rp = waiting_at(request_id, kv_cache_version, step, allreduce);
	if (!rp || sum.size() < 8)
		return;
	FakeStep &r = *rp;
	r.waiting = false;
	if (allreduce != head_allreduce) {	// (the handoff's too: before the step's first stretch)
		r.acc = mix64(r.acc, simulator::sum_said(sum, r.own, w.layout.P));
		r.ready = true;
		schedule();
		return;
	}
	memcpy(&r.token, sum.data(), 4);
	const uint64_t step_no = r.no;
	m.later_for(0, [this, request_id, step_no] {
		auto i2 = steps.find(request_id);
		if (i2 == steps.end() || i2->second.no != step_no)
			return;
		finish(request_id);
		schedule();
	});
}

// the step's end: the KV cache takes it in; what the stage hands on (and its partial sum of the handoff, if it hands one
// off, after it), or the step's token
void FakeCompute::finish(uint32_t request_id)
{
	FakeStep r = std::move(steps[request_id]);
	steps.erase(request_id);
	FakeKvCache &kv = kv_caches[request_id];
	std::vector<char> handed, handoff;	// of the KV cache the step began with, as its other partial sums
	if (!w.layout.last_stage(shard)) {
		handed = simulator::bytes(simulator::hidden(r.acc), w.handed_bytes() * r.job.T);
		if (w.hands_off(w.layout.stage(shard)))
			handoff = simulator::partial_value(simulator::partial(kv.hash, r.acc, handoff_allreduce),
							   w.handoff_bytes(w.layout.stage(shard)).added * r.job.T, 0, w.layout.P);
	}
	kv.hash = simulator::next_kv_cache(kv.hash, r.acc);
	kv.n_past = r.job.pos + r.job.T;
	auto ref = w.refs.find(request_id);	// bit for bit the KV cache of the request computed in one place
	if (ref != w.refs.end() && r.job.step < (int32_t)ref->second.kv_cache_hash.size() && ref->second.kv_cache_hash[r.job.step][shard] != kv.hash) {
		w.log(std::format("node {}: WRONG: request {} step {} on shard {}: the KV cache is not the reference's", m.id,
			 request_id, r.job.step, shard));
	}
	StepResult d;
	if (w.layout.last_stage(shard) && r.job.final) {	// one shard: no all-reduce of the head
		d.has_token = true;
		d.token = w.layout.S < 2 ? simulator::head(simulator::digest_of_bytes(simulator::head_input(r.acc), w.host.model.head_in_bytes), 0, 1, w.host.model.vocab).token
				      : r.token;
	}
	w.last_work = w.now;
	const uint32_t epoch = load_epoch, kv_cache_version = r.job.kv_cache_version;
	const int32_t step = r.job.step;
	m.answer([this, epoch, request_id, kv_cache_version, step, d = std::move(d), handed = std::move(handed), handoff = std::move(handoff)](Node &k) mutable {
		if (!handed.empty())
			k.hidden_out(w.now, epoch, request_id, kv_cache_version, step, std::move(handed));
		if (!handoff.empty())
			k.partial_out(w.now, epoch, request_id, kv_cache_version, step, handoff_allreduce, std::move(handoff), 0);
		k.done(w.now, epoch, request_id, kv_cache_version, step, std::move(d));
	});
}

// the head's rows of a request computed: the best token of them, to the protocol (head_made)
void FakeCompute::head_done(uint32_t request_id)
{
	const FakeStep r = std::move(heads[request_id]);
	heads.erase(request_id);
	std::vector<char> best = argmax_bytes(simulator::head(simulator::digest(r.job.hidden), shard, w.layout.S, w.host.model.vocab));
	w.last_work = w.now;
	const uint32_t epoch = load_epoch;
	const int32_t step = r.job.step;
	m.answer([this, epoch, request_id, step, best = std::move(best)](Node &k) mutable {
		k.head_made(w.now, epoch, request_id, step, std::move(best));
	});
}

// A step the protocol no longer wants still calls back now and then (a real compute side finishes
// what it began): with the KV cache version it was given, and data that is not what it should be
void FakeCompute::late_callback(const FakeStep &r)
{
	if (w.host.bugs.forgotten_answer <= 0 || !r.begun || m.cb.uniform() >= w.host.bugs.forgotten_answer)
		return;
	w.forgotten_answers++;
	const StepJob job = r.job;
	const uint32_t epoch = load_epoch;
	const int allreduce = r.allreduces_done;
	const uint64_t acc = r.acc ^ 0x5a5a5a5a5a5a5a5aULL;
	m.later_for((uint64_t)(w.host.model.step_ms * 1e6 * m.cb.uniform()), [this, job, epoch, allreduce, acc] {
		m.protocol_call([this, job, epoch, allreduce, acc] {
			Node &k = *m.protocol;
			const int g = w.layout.stage(shard);
			if (allreduce < w.own_allreduces(g)) {
				const AllreduceBytes &b = w.allreduce_bytes[(size_t)g][(size_t)allreduce];
				k.partial_out(w.now, epoch, job.request_id, job.kv_cache_version, job.step, (uint32_t)allreduce,
					      simulator::bytes(acc, (b.own + b.added) * job.T), b.own * job.T);
			}
			StepResult d;
			if (!w.layout.last_stage(shard))
				k.hidden_out(w.now, epoch, job.request_id, job.kv_cache_version, job.step,
					     simulator::bytes(simulator::hidden(acc), w.handed_bytes() * job.T));
			else if (job.final) {
				d.has_token = true;
				d.token = (int32_t)(acc % (uint64_t)w.host.model.vocab);
			}
			k.done(w.now, epoch, job.request_id, job.kv_cache_version, job.step, std::move(d));
		});
	});
}

void FakeCompute::forget(uint32_t request_id)
{
	Machine::Outside o(m);
	auto r = steps.find(request_id);
	if (r != steps.end())
		late_callback(r->second);
	kv_caches.erase(request_id);
	steps.erase(request_id);
	heads.erase(request_id);
}

// asked between two steps: the KV cache's bytes, a little later
void FakeCompute::snapshot(uint32_t request_id, uint32_t kv_cache_version)
{
	Machine::Outside o(m);
	if (loading || !ok || steps.count(request_id)) {
		w.log(std::format("node {}: WRONG: request {}'s state asked for {}", m.id, request_id,
			 steps.count(request_id) ? "while a step of it is being computed" : "without its shard loaded"));
	}
	const uint32_t epoch = load_epoch;
	// twice the KV cache's bytes at the device's memory bandwidth: read, and written into the snapshot
	auto at = kv_caches.find(request_id);
	const uint64_t ns = (uint64_t)(2.0 * (double)w.kv_cache_bytes(at == kv_caches.end() ? 0 : at->second.n_past) / w.host.device.gbs);
	m.later_for(ns, [this, request_id, kv_cache_version, epoch] {
		auto it = kv_caches.find(request_id);
		if (load_epoch != epoch)
			return;
		const FakeKvCache kv = it == kv_caches.end() ? FakeKvCache{ 0, simulator::kv_cache0(shard, request_id) } : it->second;
		m.answer([this, epoch, request_id, kv_cache_version, n_past = kv.n_past, blob = kv_cache_blob(shard, kv)](Node &k) mutable {
			k.snapshot_ready(w.now, epoch, request_id, kv_cache_version, n_past, std::move(blob));
		});
	});
}

// a KV cache put in place: bytes that are not a KV cache of this shard at that position are the protocol's error
void FakeCompute::restore(uint32_t request_id, uint32_t, int32_t n_past, std::vector<char> &&blob)
{
	Machine::Outside o(m);
	auto r = steps.find(request_id);
	if (r != steps.end())
		late_callback(r->second);
	steps.erase(request_id);
	FakeKvCache &kv = kv_caches[request_id];
	kv.n_past = n_past;
	int32_t q = -1, n = -1;
	if (blob.size() >= 16) {
		memcpy(&kv.hash, blob.data(), 8);
		memcpy(&q, blob.data() + 8, 4);
		memcpy(&n, blob.data() + 12, 4);
	}
	const bool size_ok = blob.size() == kv_cache_blob(shard, FakeKvCache{ n_past, 0 }).size();
	if (loading || !ok || q != shard || n != n_past || !size_ok) {
		w.log(std::format("node {}: WRONG: request {} restored on shard {} at {} from {} bytes of shard {} at {}{}", m.id,
			 request_id, shard, n_past, blob.size(), q, n, loading || !ok ? ", its shard not read" : ""));
	}
}

// A shard load: every KV cache goes. Read from storage (load_ms), or fetched when another node's storage has it
// and this one's has not (over the network, sharing the links: Network::bulk) and read as it comes, so that it is
// read when the fetch ends (the runtime's, runtime/node/shard.h); the fetch fails if its path stays broken for the
// connection timeout from when it broke, or its source no longer stores the shard when it ends.
// A read from storage that a later one replaced still ends, and says so with its load epoch; a fetch
// that ends is in the storage. A fetch stops, failed, as the runtime's (runtime/node/shard.cpp), when a later load
// replaces it, when the node has failed, or when its source is up again after a restart (the new process does not serve
// it). In a counterfactual (World::frozen) none ends: the oracle's run is frozen with the nodes on the shards they
// are on, and one whose load ended would be one it does not have.
// the shard goes, every KV cache and step with it; a load being read or fetched comes to nothing (load_no moves on)
void FakeCompute::load(int q, int from, uint32_t epoch)
{
	Machine::Outside o(m);
	for (const auto &[k, r] : steps)
		late_callback(r);
	kv_caches.clear();
	steps.clear();
	heads.clear();
	loading = true;
	ok = false;
	shard = q;
	load_epoch = epoch;
	const uint64_t no = load_no = ++w.serial, life = m.life;
	net.wanted_changed();	// a fetch for a load this one replaces: stopped now
	const bool warm = w.host.model.warm && m.incarnation == 1 && from < 0 && w.now < 1000000000ULL;
	// read (read_ok: the shard is in the storage) after ns
	auto read = [this, no, q, epoch](bool in_storage, uint64_t ns) {
		m.storage_use(ns, [this, no, q, epoch, in_storage] {
			if (w.frozen)
				return;
			const bool read_ok = in_storage && store.shards.count(q);
			w.last_work = w.now;
			if (load_no == no) {
				loading = false;
				ok = read_ok;
				if (read_ok)
					m.t_ready = w.now;
				schedule();
			}
			m.answer([this, epoch, read_ok](Node &k) { k.loaded(w.now, epoch, read_ok); });
		});
	};
	if (from < 0 || store.shards.count(q)) {
		read(true, warm ? 0 : (uint64_t)(w.host.model.load_ms * 1e6));
		return;
	}
	const double size = w.host.model.fetch_ms / 1000 * std::min(net.cfg.up_mbit, net.cfg.down_mbit) * 1e6 / 8;	// fetch_ms on idle links
	const FakeCompute *src = &peer(from);
	const uint64_t from_life = src->m.life;
	auto f = std::make_shared<FetchPieces>();
	f->src = &src->m;
	f->wanted = [this, no, life, src, from_life] {
		return m.life == life && load_no == no && (src->m.life == from_life || src->m.power == Power::off);
	};
	f->left = w.host.device.storage.on() ? (uint64_t)size : 0;
	f->over = f->left == 0;
	net.bulk(
		from, m.id, size,
		[this, src, q, life, read, f](bool fetched) {
			if (m.life != life)
				return;
			fetched = fetched && src->store.shards.count(q);
			if (!fetched) {
				f->wanted = [] { return false; };	// its pieces stop
				read(false, 0);
				return;
			}
			f->net = true;
			f->done = [this, q, read] {
				store.shards.insert(q);
				m.answer([this, q](Node &k) { k.stored(w.now, q); });
				read(true, 0);	// read as it came
			};
			if (f->over && f->written <= w.now)
				f->done();
			else if (f->over)
				m.later_for(f->written - w.now, f->done);
		},
		f->wanted);
	if (!f->over)
		fetch_piece(f);
}

void FakeCompute::fetch_piece(const std::shared_ptr<FetchPieces> &f)
{
	if (!f->wanted())
		return;
	const device::StorageSpec &s = w.host.device.storage;
	const uint64_t p = std::min<uint64_t>(f->left, device::storage_request), ns = s.ns(f->written ? 0 : 1, p);
	const uint64_t read = f->src->power == Power::off ? w.now : f->src->storage_reserve(w.now, ns);
	f->written = m.storage_reserve(std::max(read, f->written), ns);
	f->left -= p;
	if (f->left == 0) {
		f->over = true;
		if (f->net)
			m.later_for(f->written - w.now, f->done);
		return;
	}
	const uint64_t across = (uint64_t)((double)p * 8 / (std::min(net.cfg.up_mbit, net.cfg.down_mbit) * 1e6) * 1e9);
	m.later_for(std::max(read, w.now + across) - w.now, [this, f] { fetch_piece(f); });
}

void FakeCompute::corrupt()
{
	for (auto &[k, kv] : kv_caches)
		kv.hash ^= 1;
}

}	// namespace simulator
