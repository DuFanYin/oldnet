// The simulation's compute side (fake_compute.h, fake_model.h). A node has one CPU. Each request has at most one
// step being computed; a step is all-reduces + 1 stretches of compute, and at each all-reduce the node's partial sum goes
// to its protocol (partial_out) and the step waits for the stage's partial sums or their sum (allreduce_in). At the
// last stage the head's all-reduce, of a step whose head runs, follows the head's input (hidden_out); on a node of
// another stage, the head's rows of a request on that input are a stretch of their own (WorldConfig::head_ms, head_made),
// which takes the CPU as a step does.
// While a step waits, the CPU goes to another request's step, in the runtime's order (step_claim, protocol/io.h):
// the steps of fewer tokens first, then the lower request number; one that becomes ready before the step
// computing takes the CPU from it at once (the runtime's does at the next op), and the rest of that stretch is
// computed when it has the CPU again.
//
// It holds the protocol to the contract of io.h (ComputeSide) and writes WRONG where the protocol breaks it:
// a step asked while the shard is not read, a second step of a request while one is computed, a
// step beyond the request's last, a step given at another position than its state's, a state
// restored from bytes that are not a state of its shard at that position, partial sums given that
// cannot be added. Its answers reach the protocol
// a little later, as the runtime's do (WorldConfig::cb_ms); answers to work since replaced come too:
// a shard load that another load replaced still says it is done, with its load epoch.
#include "simulator/fake_compute.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

using namespace base;
using namespace protocol;

namespace simulator {

// A state's bytes, as a snapshot or a checkpoint carries them: its hash, its shard and position, then its
// real size (WorldConfig::state_mb); 16 bytes with tiny
std::vector<char> FakeCompute::state_blob(int q, const FakeState &st) const
{
	std::vector<char> blob(w.state_bytes(st.n_past), 0);
	const int32_t s = q, n = st.n_past;
	memcpy(blob.data(), &st.hash, 8);
	memcpy(blob.data() + 8, &s, 4);
	memcpy(blob.data() + 12, &n, 4);
	return blob;
}

void FakeCompute::compute(StepJob &&j)
{
	const uint32_t req_id = j.req_id;
	char buf[240];
	const char *bad = nullptr;
	auto ref = w.refs.find(req_id);
	if (loading || !ok)
		bad = "without its shard loaded";
	else if (steps.count(req_id))
		bad = "while a step of it is being computed";
	else if (ref != w.refs.end() && j.step > ref->second.last())
		bad = "beyond its last step";
	if (bad) {
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d asked of the compute side %s", m.id, req_id, j.step, bad);
		w.log(buf);
	}
	FakeStep r;
	r.job = std::move(j);
	r.no = ++w.serial;
	r.ready = true;
	// a node of a stage that reads tables (the simulation's: stage 0) that does not hold them has the step's rows
	// from one that does first, its CPU free meanwhile; from none: the shard cannot be computed here, as one whose load
	// failed (the runtime's: the state lost, the load failed)
	std::optional<uint64_t> rows;
	const int g = w.lay.stage(shard);
	if (!bad && w.lay.reads_tables(g) && !w.lay.holds_tables(m.id, g)) {
		if (!(rows = rows_ns(g, r.job.T))) {
			w.rows_none++;
			m.answer([this, e = load_epoch, req_id, v = r.job.state_version](Node &k) {
				k.lost(w.now, e, req_id, v);
				k.loaded(w.now, e, false);
			});
			return;
		}
		r.ready = false;
		w.rows_remote++;
	}
	const uint64_t no = r.no;
	steps[req_id] = std::move(r);
	if (rows)
		m.later_for(*rows, [this, req_id, no] {
			auto it = steps.find(req_id);
			if (it != steps.end() && it->second.no == no) {
				it->second.ready = true;
				schedule();
			}
		});
	schedule();
}

// The head's rows of this shard on the last stage's input, a stretch of their own: one at a time a request
void FakeCompute::head(uint32_t req_id, int32_t step, std::vector<char> &&input)
{
	const char *bad = loading || !ok		? "without its shard loaded"
			  : heads.count(req_id)		? "while the head of it is being computed"
			  : w.lay.last_stage(shard)	? "on the last stage"
							: nullptr;
	if (bad) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d: the head's rows asked of the compute side %s", m.id, req_id, step, bad);
		w.log(buf);
		return;
	}
	FakeStep r;
	r.job.req_id = req_id;
	r.job.step = step;
	r.job.T = 1;
	r.job.hidden = std::move(input);
	r.head = true;
	r.no = ++w.serial;
	r.ready = true;
	heads[req_id] = std::move(r);
	schedule();
}

std::optional<uint64_t> FakeCompute::rows_ns(int g, int T) const
{
	for (const int h : rows_order(w.lay, m.id, g))
		if (hosts.running(h) && net.conn(m.id, h))
			return net.latency(m.id, h, 12 + (size_t)T * w.host.rows_embd * 4) +
			       net.latency(h, m.id, 8 + (size_t)((double)T * w.host.rows_embd * w.host.row_embd_bytes)) +
			       net.latency(m.id, h, 12 + (size_t)T * w.host.rows_ple * 4) +
			       net.latency(h, m.id, 8 + (size_t)((double)T * w.host.rows_ple * w.host.row_ple_bytes));
	return std::nullopt;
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
	if (w.host.hold)
		for (const auto *mp : { &heads, &steps })
			for (const auto &[k, r] : *mp)
				held = held || r.begun;
	auto before = [](const FakeStep &a, const FakeStep &b) {
		return step_claim(a.job.T, a.job.req_id) < step_claim(b.job.T, b.job.req_id);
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
		if (w.host.hold || !cur || !before(*pick, *cur))
			return;
		cur->left = piece_dt - std::min(piece_dt, m.core.idle(piece_start, w.now));	// what the core had for it so far
		cur->cut = true;
		cur->ready = true;
		busy = false;
		stretch = ++w.serial;	// its stretch's end does nothing
	}
	FakeStep &r = *pick;
	const uint32_t req_id = r.job.req_id;
	if (!r.begun && !r.head) {
		FakeState &st = states.try_emplace(req_id, FakeState{ 0, fake_model::state0(shard, req_id) }).first->second;
		if (st.n_past != r.job.pos) {
			char buf[200];
			snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d given at %d, the state is at %d", m.id, req_id,
				 r.job.step, r.job.pos, st.n_past);
			w.log(buf);
		}
		r.acc = fake_model::input(r.job.pos, r.job.tokens, r.job.hidden.empty() ? 0 : fake_model::digest(r.job.hidden));
		if (w.lay.P < 2)
			r.acc = mix64(r.acc, st.hash);
	}
	r.ready = false;
	busy = true;
	running = req_id;
	running_no = r.no;
	const uint64_t stretch_no = stretch = ++w.serial, step_no = r.no;
	r.begun = true;
	const uint64_t dt = r.cut ? r.left
				  : (uint64_t)((r.head ? w.host.head_ms * 1e6 : w.stretch_ns(r.job.T)) * (w.slow.empty() ? 1.0 : w.slow[m.id]));
	r.cut = false;
	m.core.low_from(w.now);
	piece_start = w.now;
	piece_dt = dt;
	piece_end = m.core.low_end(w.now, dt);
	m.later_for(piece_end - w.now, [this, req_id, step_no, stretch_no] { stretch_done(req_id, step_no, stretch_no); });
}

// a stretch of a step computed (unless high work charged meanwhile put its end later): the next all-reduce, or the
// step's end
void FakeCompute::stretch_done(uint32_t req_id, uint64_t step_no, uint64_t stretch_no)
{
	if (!busy || stretch != stretch_no)
		return;
	if (const uint64_t e = m.core.low_end(piece_start, piece_dt); e > w.now) {
		piece_end = e;
		m.later_for(e - w.now, [this, req_id, step_no, stretch_no] { stretch_done(req_id, step_no, stretch_no); });
		return;
	}
	busy = false;
	if (auto h = heads.find(req_id); h != heads.end() && h->second.no == step_no) {
		head_done(req_id);
		schedule();
		return;
	}
	auto it = steps.find(req_id);
	if (it == steps.end() || it->second.no != step_no) {	// forgotten meanwhile
		schedule();
		return;
	}
	FakeStep &r = it->second;
	if (r.allreduces_done >= w.n_allreduces(shard, r.job.final)) {
		finish(req_id);
		schedule();
		return;
	}
	std::vector<char> partial, input;
	if (r.allreduces_done < w.regular()) {	// this shard's partial sum: what any node of the shard would give
		r.own = std::min(w.host.own_bytes, w.host.partial_bytes) * r.job.T;
		partial = fake_model::partial_value(fake_model::partial(states[req_id].hash, r.acc, r.allreduces_done), w.host.partial_bytes * r.job.T,
					       r.own, w.lay.P);
		r.allreduce = (uint32_t)r.allreduces_done;
	} else {		// the head: its input, then the best token of this shard's rows of it, all its own
		r.own = 8;
		input = fake_model::bytes(fake_model::head_input(r.acc), w.host.head_in_bytes);
		partial = best_bytes(fake_model::head(fake_model::digest(input), shard, w.lay.S, w.host.vocab));
		r.allreduce = HEAD_ALLREDUCE;
	}
	r.allreduces_done++;
	const uint32_t allreduce = r.allreduce, state_version = r.job.state_version, epoch = load_epoch;
	const int32_t step = r.job.step;
	r.waiting = true;
	m.answer([this, epoch, req_id, state_version, step, allreduce, own = r.own, partial = std::move(partial),
		  input = std::move(input)](Node &k) mutable {
		if (allreduce == HEAD_ALLREDUCE)
			k.hidden_out(w.now, epoch, req_id, state_version, step, std::move(input));
		k.partial_out(w.now, epoch, req_id, state_version, step, allreduce, std::move(partial), own);
	});
	schedule();
}

// What the protocol gives a step waiting at an all-reduce: the partial sums, a slice of them, or the sum
void FakeCompute::allreduce_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, AllreduceInput &&in)
{
	switch (in.what) {
	case AllreduceInput::PARTIALS:
		add(req_id, state_version, step, allreduce, std::move(in.parts));
		return;
	case AllreduceInput::SLICE:
		add_slice(req_id, state_version, step, allreduce, in.slice, std::move(in.parts));
		return;
	case AllreduceInput::SUM:
		sum_in(req_id, state_version, step, allreduce, std::move(in.sum));
		return;
	}
}

// An all-reduce's sum, as base/reduce.h makes it: of partial sums of one size, their own bytes in rank order (as many as
// the step waiting gave its own), then a value of the rest's size whose every slice says the hash of that slice of the
// partial sums in rank order (fake_model.h's add_sliced), at least 8 bytes; of the head's partial sums, the best of
// them all (best_of). A function of the partial sums alone. The step goes on with it, and it is given back to the
// protocol at once (as the runtime's comes before the step's next partial sum).
void FakeCompute::add(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials)
{
	const FakeStep *r = waiting_at(req_id, state_version, step, allreduce);
	std::vector<char> out;
	std::string why;
	if (allreduce == HEAD_ALLREDUCE)
		out = best_of(partials, why);
	else if (!partials.empty() && std::all_of(partials.begin(), partials.end(), [&](const auto &p) { return p.size() == partials[0].size(); })) {
		const size_t n = partials[0].size(), own = std::min(r ? r->own : 0, n);
		out = reduce_with(partials, n - own, [this](char *o, const std::vector<const char *> &in, size_t added) {
			fake_model::add_sliced(o, in, added, w.lay.P);
		}, why);
		out.resize(std::max<size_t>(out.size(), 8), 0);
	}
	if (out.size() < 8) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d all-reduce %u: partial sums given that do not add up", m.id,
			 req_id, step, allreduce);
		w.log(buf);
		return;
	}
	if (!r)
		return;
	const uint32_t epoch = load_epoch;
	m.later_for(0, [this, epoch, req_id, state_version, step, allreduce, s = out]() mutable {
		m.to_protocol([this, epoch, req_id, state_version, step, allreduce, s = std::move(s)]() mutable {
			m.protocol->sum_out(w.now, epoch, req_id, state_version, step, allreduce, std::move(s));
		});
	});
	sum_in(req_id, state_version, step, allreduce, std::move(out));
}

// A slice of an all-reduce's partial sums: that slice of the sum (as add makes it: fake_model.h's add_range), its own
// rank's own bytes before it, given back to the protocol at once; the step waits on for the sum
void FakeCompute::add_slice(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, uint32_t slice,
			    std::vector<std::vector<char>> &&slices)
{
	const FakeStep *r = waiting_at(req_id, state_version, step, allreduce);
	if (!r)		// nothing to add for (its own bytes are the step's)
		return;
	const size_t own = r->own;
	bool fits = slices.size() > slice && allreduce != HEAD_ALLREDUCE;
	const size_t n = fits ? slices[slice].size() - std::min(own, slices[slice].size()) : 0;	// a slice's, to add
	for (size_t k = 0; fits && k < slices.size(); k++)
		fits = slices[k].size() == n + (k == slice ? own : 0);
	if (!fits) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d all-reduce %u: slices given that do not add up", m.id,
			 req_id, step, allreduce);
		w.log(buf);
		return;
	}
	std::string why;
	std::vector<char> out = reduce_with(slices, n, [](char *o, const std::vector<const char *> &in, size_t added) {
		fake_model::add_range(o, in, 0, added);
	}, why);
	const uint32_t epoch = load_epoch;
	m.later_for(0, [this, epoch, req_id, state_version, step, allreduce, s = std::move(out)]() mutable {
		m.to_protocol([this, epoch, req_id, state_version, step, allreduce, s = std::move(s)]() mutable {
			m.protocol->sum_out(w.now, epoch, req_id, state_version, step, allreduce, std::move(s));
		});
	});
}

FakeCompute::FakeStep *FakeCompute::waiting_at(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce)
{
	auto it = steps.find(req_id);
	if (it == steps.end())
		return nullptr;
	FakeStep &r = it->second;
	if (!r.waiting || r.job.state_version != state_version || r.job.step != step || allreduce != r.allreduce)
		return nullptr;
	return &r;
}

void FakeCompute::sum_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum)
{
	FakeStep *rp = waiting_at(req_id, state_version, step, allreduce);
	if (!rp || sum.size() < 8)
		return;
	FakeStep &r = *rp;
	r.waiting = false;
	if (allreduce != HEAD_ALLREDUCE) {
		r.acc = mix64(r.acc, fake_model::sum_said(sum, r.own, w.lay.P));
		r.ready = true;
		schedule();
		return;
	}
	memcpy(&r.token, sum.data(), 4);
	const uint64_t step_no = r.no;
	m.later_for(0, [this, req_id, step_no] {
		auto i2 = steps.find(req_id);
		if (i2 == steps.end() || i2->second.no != step_no)
			return;
		finish(req_id);
		schedule();
	});
}

// the step's end: the state takes it in; what the stage hands on, or the step's token
void FakeCompute::finish(uint32_t req_id)
{
	FakeStep r = std::move(steps[req_id]);
	steps.erase(req_id);
	FakeState &st = states[req_id];
	st.hash = fake_model::next_state(st.hash, r.acc);
	st.n_past = r.job.pos + r.job.T;
	auto ref = w.refs.find(req_id);	// bit for bit the state of the request computed in one place
	if (ref != w.refs.end() && r.job.step < (int32_t)ref->second.state.size() && ref->second.state[r.job.step][shard] != st.hash) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d on shard %d: the state is not the reference's", m.id,
			 req_id, r.job.step, shard);
		w.log(buf);
	}
	if (w.watcher)
		w.watcher->made(m.id, shard, req_id, r.job.step);
	StepResult d;
	if (!w.lay.last_stage(shard))
		d.hidden = fake_model::bytes(fake_model::hidden(r.acc), w.host.hidden_bytes * r.job.T);
	else if (r.job.final) {	// one shard: no all-reduce of the head
		d.has_token = true;
		d.token = w.lay.S < 2 ? fake_model::head(fake_model::digest_of_bytes(fake_model::head_input(r.acc), w.host.head_in_bytes), 0, 1, w.host.vocab).token
				      : r.token;
	}
	w.last_work = w.now;
	const uint32_t epoch = load_epoch, state_version = r.job.state_version;
	const int32_t step = r.job.step;
	m.answer([this, epoch, req_id, state_version, step, d = std::move(d)](Node &k) mutable {
		k.done(w.now, epoch, req_id, state_version, step, std::move(d));
	});
}

// the head's rows of a request computed: the best token of them, to the protocol (head_made)
void FakeCompute::head_done(uint32_t req_id)
{
	const FakeStep r = std::move(heads[req_id]);
	heads.erase(req_id);
	std::vector<char> best = best_bytes(fake_model::head(fake_model::digest(r.job.hidden), shard, w.lay.S, w.host.vocab));
	w.last_work = w.now;
	const uint32_t epoch = load_epoch;
	const int32_t step = r.job.step;
	m.answer([this, epoch, req_id, step, best = std::move(best)](Node &k) mutable {
		k.head_made(w.now, epoch, req_id, step, std::move(best));
	});
}

// A step the protocol no longer wants still calls back now and then (a real compute side finishes
// what it began): with the state version it was given, and data that is not what it should be
void FakeCompute::late_callback(const FakeStep &r)
{
	if (w.host.forgotten_answer <= 0 || !r.begun || m.cb.uniform() >= w.host.forgotten_answer)
		return;
	w.forgotten_answers++;
	const StepJob job = r.job;
	const uint32_t epoch = load_epoch;
	const int allreduce = r.allreduces_done;
	const uint64_t acc = r.acc ^ 0x5a5a5a5a5a5a5a5aULL;
	m.later_for((uint64_t)(w.host.step_ms * 1e6 * m.cb.uniform()), [this, job, epoch, allreduce, acc] {
		m.to_protocol([this, job, epoch, allreduce, acc] {
			Node &k = *m.protocol;
			if (allreduce < w.regular())
				k.partial_out(w.now, epoch, job.req_id, job.state_version, job.step, (uint32_t)allreduce,
					      fake_model::bytes(acc, w.host.partial_bytes * job.T), std::min(w.host.own_bytes, w.host.partial_bytes) * job.T);
			StepResult d;
			if (!w.lay.last_stage(shard))
				d.hidden = fake_model::bytes(fake_model::hidden(acc), w.host.hidden_bytes * job.T);
			else if (job.final) {
				d.has_token = true;
				d.token = (int32_t)(acc % (uint64_t)w.host.vocab);
			}
			k.done(w.now, epoch, job.req_id, job.state_version, job.step, std::move(d));
		});
	});
}

void FakeCompute::forget(uint32_t req_id)
{
	auto r = steps.find(req_id);
	if (r != steps.end())
		late_callback(r->second);
	states.erase(req_id);
	steps.erase(req_id);
	heads.erase(req_id);
}

// asked between two steps: the state's bytes, a little later
void FakeCompute::snapshot(uint32_t req_id, uint32_t state_version)
{
	if (loading || !ok || steps.count(req_id)) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u's state asked for %s", m.id, req_id,
			 steps.count(req_id) ? "while a step of it is being computed" : "without its shard loaded");
		w.log(buf);
	}
	const uint32_t epoch = load_epoch;
	// twice the state's bytes at the device's memory bandwidth: read, and written into the snapshot
	auto at = states.find(req_id);
	const uint64_t ns = (uint64_t)(2.0 * (double)w.state_bytes(at == states.end() ? 0 : at->second.n_past) / w.host.mem_gbs);
	m.later_for(ns, [this, req_id, state_version, epoch] {
		auto it = states.find(req_id);
		if (load_epoch != epoch)
			return;
		const FakeState st = it == states.end() ? FakeState{ 0, fake_model::state0(shard, req_id) } : it->second;
		m.answer([this, epoch, req_id, state_version, n_past = st.n_past, blob = state_blob(shard, st)](Node &k) mutable {
			k.snapshot_ready(w.now, epoch, req_id, state_version, n_past, std::move(blob));
		});
	});
}

// a state put in place: bytes that are not a state of this shard at that position are the protocol's error
void FakeCompute::restore(uint32_t req_id, uint32_t, int32_t n_past, std::vector<char> &&blob)
{
	auto r = steps.find(req_id);
	if (r != steps.end())
		late_callback(r->second);
	steps.erase(req_id);
	FakeState &st = states[req_id];
	st.n_past = n_past;
	int32_t q = -1, n = -1;
	if (blob.size() >= 16) {
		memcpy(&st.hash, blob.data(), 8);
		memcpy(&q, blob.data() + 8, 4);
		memcpy(&n, blob.data() + 12, 4);
	}
	const bool size_ok = blob.size() == state_blob(shard, FakeState{ n_past, 0 }).size();
	if (loading || !ok || q != shard || n != n_past || !size_ok) {
		char buf[260];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u restored on shard %d at %d from %zu bytes of shard %d at %d%s", m.id,
			 req_id, shard, n_past, blob.size(), q, n, loading || !ok ? ", its shard not read" : "");
		w.log(buf);
	}
}

// A shard load: every state goes. Read from storage (load_ms), or fetched when another node's storage has it
// and this one's has not (over the network, sharing the links: FakeNetwork::bulk) and read as it comes, so that it is
// read when the fetch ends (the runtime's, runtime/node/shard.h); the fetch fails if its path stays broken for the
// connection timeout from when it broke, or its source no longer stores the shard when it ends.
// A read from storage that a later one replaced still ends, and says so with its load epoch; a fetch
// that ends is in the storage. A fetch stops, failed, as the runtime's (runtime/node/shard.cpp), when a later load
// replaces it, when the node is gone, or when its source is up again after a restart (the new process does not serve
// it). In a counterfactual (WorldEnvironment::frozen) none ends: the judge's run is frozen with the nodes on the shards they
// are on, and one whose load ended would be one it does not have.
// the shard goes, every state and step with it; a load being read or fetched comes to nothing (load_no moves on)
void FakeCompute::load(int q, int from, uint32_t epoch, const Machine *src, const FakeStorage *src_store)
{
	for (const auto &[k, r] : steps)
		late_callback(r);
	states.clear();
	steps.clear();
	heads.clear();
	loading = true;
	ok = false;
	shard = q;
	load_epoch = epoch;
	const uint64_t no = load_no = ++w.serial, life = m.life;
	net.wanted_changed();	// a fetch for a load this one replaces: stopped now
	const bool warm = w.host.warm && m.incarnation == 1 && from < 0 && w.now < 1000000000ULL;
	// read (read_ok: the shard is in the storage) after ns
	auto read = [this, no, q, epoch](bool in_storage, uint64_t ns) {
		m.later_for(ns, [this, no, q, epoch, in_storage] {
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
		read(true, warm ? 0 : (uint64_t)(w.host.load_ms * 1e6));
		return;
	}
	const double size = w.host.fetch_ms / 1000 * net.cfg.rate_mbit * 1e6 / 8;
	const uint64_t from_life = src->life;
	net.bulk(
		from, m.id, size,
		[this, src_store, q, life, read](bool fetched) {
			if (m.life != life)
				return;
			fetched = fetched && src_store->shards.count(q);
			if (fetched) {
				store.shards.insert(q);
				m.answer([this, q](Node &k) { k.stored(w.now, q); });
			}
			read(fetched, 0);	// read as it came
		},
		[this, no, life, src, from_life] {
			return m.life == life && load_no == no && (src->life == from_life || src->power == Power::off);
		});
}

void FakeCompute::corrupt()
{
	for (auto &[k, st] : states)
		st.hash ^= 1;
}

}	// namespace simulator
