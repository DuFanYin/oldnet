// The simulation's compute side and storage (simulation.h, fake_model.h). A node has one CPU. Each request has at most one
// step being computed; a step is all-reduces + 1 pieces of compute, and at each all-reduce the node's partial sum goes
// to its protocol (partial_out) and the step waits for the stage's partial sums (add) or their sum (sum_in). At the
// last stage the head's all-reduce, of a step whose head runs, follows the head's input (hidden_out); on a node of
// another stage, the head's rows of a request on that input are a piece of their own (HostConfig::head_ms, head_made),
// which takes the CPU as a step does.
// While a step waits, the CPU goes to another request's step, in the runtime's order (step_claim, protocol/io.h):
// the steps of fewer tokens first, then the lower request number; one that becomes ready before the step
// computing takes the CPU from it at once (the runtime's does at the next op), and the rest of that piece is
// computed when it has the CPU again.
//
// It holds the protocol to the contract of io.h (Compute) and writes WRONG where the protocol breaks it:
// a step asked while the shard is not read, a second step of a request while one is computed, a
// step beyond the request's last, a step given at another position than its state's, a state
// restored from bytes that are not a state of its shard at that position, partial sums given that
// cannot be added. Its answers reach the protocol
// a little later, as the runtime's do (HostConfig::cb_ms); answers to work since replaced come too:
// a shard load that another load replaced still says it is done, with its load epoch.
#include <cstdio>

#include "simulator/simulation.h"

void Simulation::later_for(int n, uint64_t dt, std::function<void()> fn)
{
	const uint64_t life = nodes[n].life;
	at(now + dt, [this, n, life, fn = std::move(fn)]() mutable {
		Node &nd = nodes[n];
		if (nd.life != life || nd.power == Power::off)
			return;
		if (nd.power == Power::stopped)
			nd.on_resume.push_back(std::move(fn));
		else
			fn();
	});
}

void Simulation::answer(int n, std::function<void(NodeProtocol &)> fn)
{
	const uint64_t dt = host.cb_ms > 0 ? (uint64_t)(host.cb_ms * 1e6 * rng_cb[n].uniform()) : 0;
	later_for(n, dt, [this, n, fn = std::move(fn)] { fn(*nodes[n].protocol); });
}

// A node's checkpoints, as the runtime's storage keeps them (runtime/store.h): put, one is read from
// memory until the storage has written it; refused while others wait and it would take them past
// checkpoints_unwritten_max (of the layout's store and the largest state: checkpoint_most);
// what is not written is lost with the process; dropped, it goes at once. The storage does one thing at a
// time, each HostConfig::storage's latency and its bytes at its rate (Storage::ns): a read (those asked go first),
// or else the next write; the protocol is told of a read when it is done, off its loop (checkpoint_read_done),
// one from memory at once after. No storage (neither): written and read at once, none lost.

bool FakeStore::put(const CheckpointKey &k, std::vector<char> &&d, uint64_t t, size_t most)
{
	auto it = unwritten.find(k);
	const size_t others = unwritten_bytes - (it != unwritten.end() ? it->second.data.size() : 0);
	if (others > 0 && others + d.size() > most)
		return false;
	const uint64_t id = ++puts;
	unwritten_bytes = others + d.size();
	unwritten[k] = Put{ std::move(d), t, id };
	writes.push_back({ k, id });
	return true;
}

void FakeStore::drop(const CheckpointKey &k)
{
	auto u = unwritten.find(k);
	if (u != unwritten.end()) {
		unwritten_bytes -= u->second.data.size();
		unwritten.erase(u);
	}
	flash.erase(k);
}

bool FakeStore::written(const CheckpointKey &k, uint64_t id)
{
	auto v = unwritten.find(k);
	if (v == unwritten.end() || v->second.id != id)
		return false;
	unwritten_bytes -= v->second.data.size();
	flash[k] = { std::move(v->second.data), v->second.t };
	unwritten.erase(v);
	return true;
}

size_t FakeStore::lose_unwritten()
{
	const size_t n = unwritten.size();
	unwritten.clear();
	unwritten_bytes = 0;
	writes.clear();
	reads.clear();
	busy = false;
	return n;
}

bool Simulation::NodeIo::checkpoint_put(uint32_t req_id, int shard, int32_t step, std::vector<char> &&d)
{
	const CheckpointKey k{ req_id, shard, step };
	FakeStore &store = sim.nodes[id].store;
	if (!sim.host.storage.on()) {
		store.flash[k] = { std::move(d), sim.now };
		sim.later_for(id, 0, [this, k] { sim.nodes[id].protocol->checkpoint_written(sim.now, std::get<0>(k), std::get<1>(k), std::get<2>(k)); });
		return true;
	}
	if (!store.put(k, std::move(d), sim.now, checkpoints_unwritten_max(sim.lay.store, sim.checkpoint_most()))) {
		sim.checkpoints_refused++;
		return false;
	}
	sim.storage_next(id);
	return true;
}

void Simulation::NodeIo::checkpoint_read(uint32_t req_id, int shard, int32_t step)
{
	const CheckpointKey k{ req_id, shard, step };
	FakeStore &store = sim.nodes[id].store;
	auto u = store.unwritten.find(k);
	if (u == store.unwritten.end() && sim.host.storage.on()) {
		store.reads.push_back(k);
		sim.storage_next(id);
		return;
	}
	auto f = store.flash.find(k);
	const bool ok = u != store.unwritten.end() || f != store.flash.end();
	auto data = std::make_shared<std::vector<char>>(u != store.unwritten.end() ? u->second.data : ok ? f->second.first : std::vector<char>());
	sim.later_for(id, 0, [this, k, ok, data] {
		sim.nodes[id].protocol->checkpoint_read_done(sim.now, std::get<0>(k), std::get<1>(k), std::get<2>(k), ok, std::move(*data));
	});
}

void Simulation::NodeIo::checkpoint_drop(uint32_t req_id, int shard, int32_t step)
{
	sim.nodes[id].store.drop(CheckpointKey{ req_id, shard, step });
}

void Simulation::storage_next(int n)
{
	FakeStore &store = nodes[n].store;
	if (store.busy)
		return;
	if (!store.reads.empty()) {
		const CheckpointKey k = store.reads.front();
		store.reads.pop_front();
		auto f = store.flash.find(k);
		const uint64_t dt = host.storage.ns(1, f != store.flash.end() ? f->second.first.size() : 0);
		store.busy = true;
		read_back_ns += dt;
		later_for(n, dt, [this, n, k] {
			FakeStore &st = nodes[n].store;
			st.busy = false;
			auto f = st.flash.find(k);	// as the storage has it now
			const bool ok = f != st.flash.end();
			nodes[n].protocol->checkpoint_read_done(now, std::get<0>(k), std::get<1>(k), std::get<2>(k), ok,
								ok ? std::vector<char>(f->second.first) : std::vector<char>());
			storage_next(n);
		});
		return;
	}
	while (!store.writes.empty()) {
		const auto [k, no] = store.writes.front();
		store.writes.pop_front();
		auto u = store.unwritten.find(k);
		if (u == store.unwritten.end() || u->second.id != no)	// dropped, or put again
			continue;
		store.busy = true;
		later_for(n, host.storage.ns(1, u->second.data.size()), [this, n, k = k, no = no] {
			Node &d = nodes[n];
			d.store.busy = false;
			if (d.store.written(k, no))
				d.protocol->checkpoint_written(now, std::get<0>(k), std::get<1>(k), std::get<2>(k));
			storage_next(n);
		});
		return;
	}
}

int Simulation::n_allreduces(int shard, bool final) const
{
	return regular() + (lay.last_stage(shard) && final && lay.S > 1 ? 1 : 0);
}

// A state's bytes, as a snapshot or a checkpoint carries them: its hash, its shard and position, then its
// real size (HostConfig::state_mb); 16 bytes with tiny
std::vector<char> Simulation::state_blob(int shard, const FakeCompute::State &st) const
{
	std::vector<char> blob(state_bytes(st.n_past), 0);
	const int32_t q = shard, n = st.n_past;
	memcpy(blob.data(), &st.hash, 8);
	memcpy(blob.data() + 8, &q, 4);
	memcpy(blob.data() + 12, &n, 4);
	return blob;
}

// a step is its all-reduces and one more pieces, step_ms in all for a token, longer by 5% a token for more
double Simulation::piece_ns(int T) const
{
	return host.step_ms * 1e6 / (host.allreduces + 1) * (T == 1 ? 1 : 1 + 0.05 * T);
}

size_t Simulation::state_bytes(int32_t n_past) const
{
	return 16 + (host.tiny ? 0 : (size_t)((host.state_mb + host.state_attn_mb * std::min(1.0, n_past / host.state_pos)) * 1e6));
}

size_t Simulation::checkpoint_most() const
{
	return state_bytes((int32_t)host.state_pos);
}

void Simulation::NodeIo::compute(Job &&j)
{
	FakeCompute &f = sim.nodes[id].compute;
	const uint32_t req_id = j.req_id;
	char buf[240];
	const char *bad = nullptr;
	auto ref = sim.refs.find(req_id);
	if (f.loading || !f.ok)
		bad = "without its shard loaded";
	else if (f.steps.count(req_id))
		bad = "while a step of it is being computed";
	else if (ref != sim.refs.end() && j.step > ref->second.last())
		bad = "beyond its last step";
	if (bad) {
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d asked of the compute side %s", id, req_id, j.step, bad);
		sim.log(buf);
	}
	FakeCompute::Step r;
	r.job = std::move(j);
	r.no = ++sim.serial;
	r.ready = true;
	// a node of a stage that reads tables (the simulation's: stage 0) that does not hold them has the step's rows
	// from one that does first, its CPU free meanwhile; from none: the shard cannot be computed here, as one whose load
	// failed (the runtime's: the state lost, the load failed)
	std::optional<uint64_t> rows;
	const int g = sim.lay.stage(f.shard);
	if (!bad && sim.lay.reads_tables(g) && !sim.lay.holds_tables(id, g)) {
		if (!(rows = sim.rows_ns(id, g, r.job.T))) {
			sim.rows_none++;
			sim.answer(id, [&sim = sim, e = f.load_epoch, req_id, v = r.job.state_version](NodeProtocol &k) {
				k.lost(sim.now, e, req_id, v);
				k.loaded(sim.now, e, false);
			});
			return;
		}
		r.ready = false;
		sim.rows_remote++;
	}
	const uint64_t no = r.no;
	f.steps[req_id] = std::move(r);
	if (rows)
		sim.later_for(id, *rows, [&sim = sim, n = id, req_id, no] {
			FakeCompute &g = sim.nodes[n].compute;
			auto it = g.steps.find(req_id);
			if (it != g.steps.end() && it->second.no == no) {
				it->second.ready = true;
				sim.schedule(n);
			}
		});
	sim.schedule(id);
}

// The head's rows of this shard on the last stage's input, a piece of their own: one at a time a request
void Simulation::NodeIo::head(uint32_t req_id, int32_t step, std::vector<char> &&input)
{
	FakeCompute &f = sim.nodes[id].compute;
	const char *bad = f.loading || !f.ok			 ? "without its shard loaded"
			  : f.heads.count(req_id)		 ? "while the head of it is being computed"
			  : sim.lay.last_stage(f.shard)		 ? "on the last stage"
								 : nullptr;
	if (bad) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d: the head's rows asked of the compute side %s", id, req_id, step, bad);
		sim.log(buf);
		return;
	}
	FakeCompute::Step r;
	r.job.req_id = req_id;
	r.job.step = step;
	r.job.T = 1;
	r.job.hidden = std::move(input);
	r.head = true;
	r.no = ++sim.serial;
	r.ready = true;
	f.heads[req_id] = std::move(r);
	sim.schedule(id);
}

std::optional<uint64_t> Simulation::rows_ns(int n, int g, int T) const
{
	for (const int h : rows_order(lay, n, g))
		if (running(h) && net.conn(n, h))
			return net.latency(n, h, 12 + (size_t)T * host.rows_embd * 4) +
			       net.latency(h, n, 8 + (size_t)((double)T * host.rows_embd * host.row_embd_bytes)) +
			       net.latency(n, h, 12 + (size_t)T * host.rows_ple * 4) +
			       net.latency(h, n, 8 + (size_t)((double)T * host.rows_ple * host.row_ple_bytes));
	return std::nullopt;
}

// the CPU to the step to go first of those that want it, taken from the step computing if that one goes after it. The
// head's rows of a request go as a step of one token, before a step of as many (another stage waits for them)
void Simulation::schedule(int n)
{
	Node &nd = nodes[n];
	FakeCompute &f = nd.compute;
	if (f.loading || (f.steps.empty() && f.heads.empty()))
		return;
	bool held = false;		// the broken compute side: a step begun keeps the others out
	if (host.hold)
		for (const auto *m : { &f.heads, &f.steps })
			for (const auto &[k, r] : *m)
				held = held || r.begun;
	auto before = [](const FakeCompute::Step &a, const FakeCompute::Step &b) {
		return step_claim(a.job.T, a.job.req_id) < step_claim(b.job.T, b.job.req_id);
	};
	FakeCompute::Step *pick = nullptr;
	for (auto *m : { &f.heads, &f.steps })
		for (auto &[k, r] : *m)
			if (r.ready && (!held || r.begun) && (!pick || before(r, *pick)))
				pick = &r;
	if (!pick)
		return;
	if (f.busy) {		// a step forgotten meanwhile ends its piece
		FakeCompute::Step *cur = nullptr;
		for (auto *m : { &f.heads, &f.steps })
			if (auto it = m->find(f.running); it != m->end() && it->second.no == f.running_no)
				cur = &it->second;
		if (host.hold || !cur || !before(*pick, *cur))
			return;
		cur->left = f.piece_end - now;
		cur->cut = true;
		cur->ready = true;
		f.busy = false;
		f.piece = ++serial;	// its piece's end does nothing
	}
	FakeCompute::Step &r = *pick;
	const uint32_t req_id = r.job.req_id;
	if (!r.begun && !r.head) {
		FakeCompute::State &st = f.states.try_emplace(req_id, FakeCompute::State{ 0, model::state0(f.shard, req_id) }).first->second;
		if (st.n_past != r.job.pos) {
			char buf[200];
			snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d given at %d, the state is at %d", n, req_id,
				 r.job.step, r.job.pos, st.n_past);
			log(buf);
		}
		r.acc = model::input(r.job.pos, r.job.tokens, r.job.hidden.empty() ? 0 : model::digest(r.job.hidden));
		if (lay.P < 2)
			r.acc = mix64(r.acc, st.hash);
	}
	r.ready = false;
	f.busy = true;
	f.running = req_id;
	f.running_no = r.no;
	const uint64_t piece_no = f.piece = ++serial, step_no = r.no;
	r.begun = true;
	const uint64_t dt = r.cut ? r.left
				  : (uint64_t)((r.head ? host.head_ms * 1e6 : piece_ns(r.job.T)) * (slow.empty() ? 1.0 : slow[n]));
	r.cut = false;
	f.piece_end = now + dt;
	later_for(n, dt, [this, n, req_id, step_no, piece_no] { piece(n, req_id, step_no, piece_no); });
}

// a piece of a step computed: the next all-reduce, or the step's end
void Simulation::piece(int n, uint32_t req_id, uint64_t step_no, uint64_t piece_no)
{
	Node &nd = nodes[n];
	FakeCompute &f = nd.compute;
	if (!f.busy || f.piece != piece_no)
		return;
	f.busy = false;
	if (auto h = f.heads.find(req_id); h != f.heads.end() && h->second.no == step_no) {
		head_done(n, req_id);
		schedule(n);
		return;
	}
	auto it = f.steps.find(req_id);
	if (it == f.steps.end() || it->second.no != step_no) {	// forgotten meanwhile
		schedule(n);
		return;
	}
	FakeCompute::Step &r = it->second;
	if (r.allreduces_done >= n_allreduces(f.shard, r.job.final)) {
		finish(n, req_id);
		schedule(n);
		return;
	}
	std::vector<char> partial, input;
	if (r.allreduces_done < regular()) {	// this shard's partial sum: what any node of the shard would give
		r.own = std::min(host.own_bytes, host.partial_bytes) * r.job.T;
		partial = model::partial_value(model::partial(f.states[req_id].hash, r.acc, r.allreduces_done), host.partial_bytes * r.job.T,
					       r.own, lay.P);
		r.allreduce = (uint32_t)r.allreduces_done;
	} else {		// the head: its input, then the best token of this shard's rows of it, all its own
		r.own = 8;
		input = model::bytes(model::head_input(r.acc), host.head_in_bytes);
		partial = model::best_bytes(model::head(model::digest(input), f.shard, lay.S, host.vocab));
		r.allreduce = HEAD_ALLREDUCE;
	}
	r.allreduces_done++;
	const uint32_t allreduce = r.allreduce, state_version = r.job.state_version, load_epoch = f.load_epoch;
	const int32_t step = r.job.step;
	r.waiting = true;
	answer(n, [this, load_epoch, req_id, state_version, step, allreduce, own = r.own, partial = std::move(partial),
		   input = std::move(input)](NodeProtocol &k) mutable {
		if (allreduce == HEAD_ALLREDUCE)
			k.hidden_out(now, load_epoch, req_id, state_version, step, std::move(input));
		k.partial_out(now, load_epoch, req_id, state_version, step, allreduce, std::move(partial), own);
	});
	schedule(n);
}

// An all-reduce's sum: of partial sums, their own bytes in rank order (as many as the step waiting gave its own), then
// a value of the rest's size whose every slice says the hash of that slice of the partial sums in rank order
// (fake_model.h); of the head's partial sums (each one or more bests of 8 bytes), the best of them all, as
// model::reduce_partials takes it. A function of the partial sums alone. The step goes on with it, and it is given
// back to the protocol at once (as the runtime's comes before the step's next partial sum).
void Simulation::NodeIo::add(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials)
{
	const FakeCompute::Step *r = waiting_at(req_id, state_version, step, allreduce);
	std::vector<char> out;
	bool ok = !partials.empty();
	for (const auto &p : partials)
		ok = ok && (allreduce == HEAD_ALLREDUCE ? !p.empty() && p.size() % 8 == 0 : p.size() == partials[0].size());
	if (ok && allreduce != HEAD_ALLREDUCE) {
		const size_t n = partials[0].size(), own = std::min(r ? r->own : 0, n), added = n - own;
		for (const auto &p : partials)
			out.insert(out.end(), p.begin(), p.begin() + (long)own);
		out.resize(std::max<size_t>(out.size() + added, 8), 0);
		for (int s = 0; s < sim.lay.P; s++) {
			const ByteRange sl = slice_of(added, s, sim.lay.P);
			std::vector<const char *> ps;
			for (const auto &p : partials)
				ps.push_back(p.data() + own + sl.at);
			model::put(out, partials.size() * own + sl.at, sl.size, model::slice_sum(ps, sl.size));
		}
	} else if (ok) {
		model::Best best{ 0, -1 };	// the head: the highest logit, the lowest token of equals
		for (const auto &p : partials)
			for (size_t o = 0; o < p.size(); o += 8) {
				model::Best b;
				memcpy(&b.token, p.data() + o, 4);
				memcpy(&b.logit, p.data() + o + 4, 4);
				if (b.logit > best.logit || (b.logit == best.logit && b.token < best.token))
					best = b;
			}
		out = model::best_bytes(best);
	}
	if (out.size() < 8) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d all-reduce %u: partial sums given that do not add up", id,
			 req_id, step, allreduce);
		sim.log(buf);
		return;
	}
	if (!r)
		return;
	const uint32_t load_epoch = sim.nodes[id].compute.load_epoch;
	sim.later_for(id, 0, [this, load_epoch, req_id, state_version, step, allreduce, s = out]() mutable {
		sim.nodes[id].protocol->sum_made(sim.now, load_epoch, req_id, state_version, step, allreduce, std::move(s));
	});
	sum_in(req_id, state_version, step, allreduce, std::move(out));
}

// A slice of an all-reduce's partial sums: that slice of the sum (as add makes it), its own rank's own bytes before
// it, given back to the protocol at once; the step waits on for the sum
void Simulation::NodeIo::add_slice(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, uint32_t slice,
			      std::vector<std::vector<char>> &&slices)
{
	const FakeCompute::Step *r = waiting_at(req_id, state_version, step, allreduce);
	if (!r)		// nothing to add for (its own bytes are the step's)
		return;
	const size_t own = r->own;
	bool ok = slices.size() > slice && allreduce != HEAD_ALLREDUCE;
	const size_t n = ok ? slices[slice].size() - std::min(own, slices[slice].size()) : 0;	// a slice's, to add
	for (size_t k = 0; ok && k < slices.size(); k++)
		ok = slices[k].size() == n + (k == slice ? own : 0);
	if (!ok) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d all-reduce %u: slices given that do not add up", id,
			 req_id, step, allreduce);
		sim.log(buf);
		return;
	}
	std::vector<const char *> ps;
	for (size_t k = 0; k < slices.size(); k++)
		ps.push_back(slices[k].data() + (k == slice ? own : 0));
	std::vector<char> out(slices[slice].begin(), slices[slice].begin() + (long)own);
	out.resize(own + n, 0);
	model::put(out, own, n, model::slice_sum(ps, n));
	const uint32_t load_epoch = sim.nodes[id].compute.load_epoch;
	sim.later_for(id, 0, [this, load_epoch, req_id, state_version, step, allreduce, slice, s = std::move(out)]() mutable {
		sim.nodes[id].protocol->slice_made(sim.now, load_epoch, req_id, state_version, step, allreduce, slice, std::move(s));
	});
}

FakeCompute::Step *Simulation::NodeIo::waiting_at(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce)
{
	FakeCompute &f = sim.nodes[id].compute;
	auto it = f.steps.find(req_id);
	if (it == f.steps.end())
		return nullptr;
	FakeCompute::Step &r = it->second;
	if (!r.waiting || r.job.state_version != state_version || r.job.step != step || allreduce != r.allreduce)
		return nullptr;
	return &r;
}

void Simulation::NodeIo::sum_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum)
{
	FakeCompute::Step *rp = waiting_at(req_id, state_version, step, allreduce);
	if (!rp || sum.size() < 8)
		return;
	FakeCompute::Step &r = *rp;
	r.waiting = false;
	if (allreduce != HEAD_ALLREDUCE) {
		r.acc = mix64(r.acc, model::sum_said(sum, r.own, sim.lay.P));
		r.ready = true;
		sim.schedule(id);
		return;
	}
	memcpy(&r.token, sum.data(), 4);
	const uint64_t step_no = r.no;
	sim.later_for(id, 0, [this, req_id, step_no] {
		FakeCompute &ff = sim.nodes[id].compute;
		auto i2 = ff.steps.find(req_id);
		if (i2 == ff.steps.end() || i2->second.no != step_no)
			return;
		sim.finish(id, req_id);
		sim.schedule(id);
	});
}

// the step's end: the state takes it in; what the stage hands on, or the step's token
void Simulation::finish(int n, uint32_t req_id)
{
	Node &nd = nodes[n];
	FakeCompute &f = nd.compute;
	FakeCompute::Step r = std::move(f.steps[req_id]);
	f.steps.erase(req_id);
	FakeCompute::State &st = f.states[req_id];
	st.hash = model::next_state(st.hash, r.acc);
	st.n_past = r.job.pos + r.job.T;
	auto ref = refs.find(req_id);	// bit for bit the state of the request computed in one place
	if (ref != refs.end() && r.job.step < (int32_t)ref->second.state.size() && ref->second.state[r.job.step][f.shard] != st.hash) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d on shard %d: the state is not the reference's", n,
			 req_id, r.job.step, f.shard);
		log(buf);
	}
	Done d;
	if (!lay.last_stage(f.shard))
		d.hidden = model::bytes(model::hidden(r.acc), host.hidden_bytes * r.job.T);
	else if (r.job.final) {	// one shard: no all-reduce of the head
		d.has_token = true;
		d.token = lay.S < 2 ? model::head(model::digest_of_bytes(model::head_input(r.acc), host.head_in_bytes), 0, 1, host.vocab).token
				    : r.token;
	}
	last_work = now;
	const uint32_t load_epoch = f.load_epoch, state_version = r.job.state_version;
	const int32_t step = r.job.step;
	answer(n, [this, load_epoch, req_id, state_version, step, d = std::move(d)](NodeProtocol &k) mutable { k.done(now, load_epoch, req_id, state_version, step, std::move(d)); });
}

// the head's rows of a request computed: the best token of them, to the protocol (head_made)
void Simulation::head_done(int n, uint32_t req_id)
{
	FakeCompute &f = nodes[n].compute;
	const FakeCompute::Step r = std::move(f.heads[req_id]);
	f.heads.erase(req_id);
	std::vector<char> best = model::best_bytes(model::head(model::digest(r.job.hidden), f.shard, lay.S, host.vocab));
	last_work = now;
	const uint32_t load_epoch = f.load_epoch;
	const int32_t step = r.job.step;
	answer(n, [this, load_epoch, req_id, step, best = std::move(best)](NodeProtocol &k) mutable {
		k.head_made(now, load_epoch, req_id, step, std::move(best));
	});
}

// A step the protocol no longer wants still calls back now and then (a real compute side finishes
// what it began): with the state version it was given, and data that is not what it should be
void Simulation::late_callback(int n, const FakeCompute::Step &r)
{
	if (host.late_cb <= 0 || !r.begun || rng_cb[n].uniform() >= host.late_cb)
		return;
	late_cbs++;
	const Job job = r.job;
	const uint32_t load_epoch = nodes[n].compute.load_epoch;
	const int allreduce = r.allreduces_done;
	const uint64_t acc = r.acc ^ 0x5a5a5a5a5a5a5a5aULL;
	later_for(n, (uint64_t)(host.step_ms * 1e6 * rng_cb[n].uniform()), [this, n, job, load_epoch, allreduce, acc] {
		NodeProtocol &k = *nodes[n].protocol;
		if (allreduce < regular())
			k.partial_out(now, load_epoch, job.req_id, job.state_version, job.step, (uint32_t)allreduce, model::bytes(acc, host.partial_bytes * job.T),
				      std::min(host.own_bytes, host.partial_bytes) * job.T);
		Done d;
		if (!lay.last_stage(nodes[n].compute.shard))
			d.hidden = model::bytes(model::hidden(acc), host.hidden_bytes * job.T);
		else if (job.final) {
			d.has_token = true;
			d.token = (int32_t)(acc % (uint64_t)host.vocab);
		}
		k.done(now, load_epoch, job.req_id, job.state_version, job.step, std::move(d));
	});
}

// Every 100 ms, each node's memory as HostConfig counts it (mem_mb); a node over goes off
void Simulation::mem_tick()
{
	at(now + 100000000ULL, [this] { mem_tick(); });
	for (int n = 0; n < lay.N; n++) {
		Node &nd = nodes[n];
		if (!alive(n))
			continue;
		int T = 1;
		for (const auto &[k, r] : nd.compute.steps)
			if (r.begun)
				T = std::max(T, r.job.T);
		double mb = host.mem_base + host.mem_tok_kb * T / 1024 + nd.protocol->counts.held_now / 1048576.0;
		for (const auto &[k, st] : nd.compute.states)
			mb += host.graph_mb + host.state_kb * st.n_past / 1024;
		mem_most = std::max(mem_most, mb);
		if (host.mem_mb > 0 && mb > host.mem_mb) {
			char buf[160];
			snprintf(buf, sizeof(buf), "at %.3f node %d: out of memory (%.1f MiB, %zu requests, a step of %d tokens)",
				 now / 1e9, n, mb, nd.compute.states.size(), T);
			mem_over.push_back(buf);
			log(std::string("simulation: ") + buf);
			power_off(n);
		}
	}
}

void Simulation::NodeIo::forget(uint32_t req_id)
{
	FakeCompute &f = sim.nodes[id].compute;
	auto r = f.steps.find(req_id);
	if (r != f.steps.end())
		sim.late_callback(id, r->second);
	f.states.erase(req_id);
	f.steps.erase(req_id);
	f.heads.erase(req_id);
}

// asked between two steps: the state's bytes, a little later
void Simulation::NodeIo::snapshot(uint32_t req_id, uint32_t state_version)
{
	FakeCompute &f0 = sim.nodes[id].compute;
	if (f0.loading || !f0.ok || f0.steps.count(req_id)) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u's state asked for %s", id, req_id,
			 f0.steps.count(req_id) ? "while a step of it is being computed" : "without its shard loaded");
		sim.log(buf);
	}
	const uint32_t load_epoch = f0.load_epoch;
	// twice the state's bytes at the device's memory bandwidth: read, and written into the snapshot
	auto at = f0.states.find(req_id);
	const uint64_t ns = (uint64_t)(2.0 * (double)sim.state_bytes(at == f0.states.end() ? 0 : at->second.n_past) / sim.host.mem_gbs);
	sim.later_for(id, ns, [this, req_id, state_version, load_epoch] {
		FakeCompute &f = sim.nodes[id].compute;
		auto it = f.states.find(req_id);
		if (f.load_epoch != load_epoch)
			return;
		const FakeCompute::State st = it == f.states.end() ? FakeCompute::State{ 0, model::state0(f.shard, req_id) } : it->second;
		sim.answer(id, [this, load_epoch, req_id, state_version, n_past = st.n_past, blob = sim.state_blob(f.shard, st)](NodeProtocol &k) mutable {
			k.snapshot_ready(sim.now, load_epoch, req_id, state_version, n_past, std::move(blob));
		});
	});
}

// a state put in place: bytes that are not a state of this shard at that position are the protocol's error
void Simulation::NodeIo::restore(uint32_t req_id, uint32_t, int32_t n_past, std::vector<char> &&blob)
{
	FakeCompute &f = sim.nodes[id].compute;
	auto r = f.steps.find(req_id);
	if (r != f.steps.end())
		sim.late_callback(id, r->second);
	f.steps.erase(req_id);
	FakeCompute::State &st = f.states[req_id];
	st.n_past = n_past;
	int32_t q = -1, n = -1;
	if (blob.size() >= 16) {
		memcpy(&st.hash, blob.data(), 8);
		memcpy(&q, blob.data() + 8, 4);
		memcpy(&n, blob.data() + 12, 4);
	}
	const bool size_ok = blob.size() == sim.state_blob(f.shard, FakeCompute::State{ n_past, 0 }).size();
	if (f.loading || !f.ok || q != f.shard || n != n_past || !size_ok) {
		char buf[260];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u restored on shard %d at %d from %zu bytes of shard %d at %d%s", id,
			 req_id, f.shard, n_past, blob.size(), q, n, f.loading || !f.ok ? ", its shard not read" : "");
		sim.log(buf);
	}
}

// A shard load: every state goes. Read from storage (load_ms), or fetched when another node's storage has it
// and this one's has not (over the network, sharing the links: FakeNet::bulk) and read as it comes, so that it is
// read when the fetch ends (the runtime's, runtime/shard.h); the fetch fails if its path stays broken for the
// connection timeout from when it broke, or its source no longer stores the shard when it ends.
// A read from storage that a later one replaced still ends, and says so with its load epoch; a fetch
// that ends is in the storage. A fetch stops, failed, as the runtime's (runtime/shard.cpp), when a
// later load replaces it, when the node is gone, or when its source is up again after a restart (the new
// process does not serve it). In a counterfactual (Simulation::frozen) none ends: the judge's run is frozen with
// the nodes on the shards they are on, and one whose load ended would be one it does not have.
void Simulation::NodeIo::load(int shard, int from, uint32_t load_epoch)
{
	const int n = id;
	FakeCompute &f = sim.nodes[n].compute;
	for (const auto &[k, r] : f.steps)
		sim.late_callback(n, r);
	f.states.clear();
	f.steps.clear();
	f.heads.clear();
	f.loading = true;
	f.ok = false;
	f.shard = shard;
	f.load_epoch = load_epoch;
	const uint64_t no = f.load_no = ++sim.serial, life = sim.nodes[n].life;
	sim.net.wanted_changed();	// a fetch for a load this one replaces: stopped now
	const bool warm = sim.host.warm && sim.nodes[n].incarnation == 1 && from < 0 && sim.now < 1000000000ULL;
	// read (ok: the shard is in the storage) after ns
	auto read = [&sim = sim, n, no, shard, load_epoch](bool in_storage, uint64_t ns) {
		sim.later_for(n, ns, [&sim = sim, n, no, shard, load_epoch, in_storage] {
			if (sim.frozen)
				return;
			Node &nd = sim.nodes[n];
			const bool ok = in_storage && sim.nodes[n].store.shards.count(shard);
			sim.last_work = sim.now;
			if (nd.compute.load_no == no) {
				nd.compute.loading = false;
				nd.compute.ok = ok;
				if (ok)
					nd.t_ready = sim.now;
				sim.schedule(n);
			}
			sim.answer(n, [&sim = sim, load_epoch, ok](NodeProtocol &k) { k.loaded(sim.now, load_epoch, ok); });
		});
	};
	if (from < 0 || sim.nodes[n].store.shards.count(shard)) {
		read(true, warm ? 0 : (uint64_t)(sim.host.load_ms * 1e6));
		return;
	}
	const double size = sim.host.fetch_ms / 1000 * sim.net.cfg.rate_mbit * 1e6 / 8;
	const uint64_t from_life = sim.nodes[from].life;
	sim.net.bulk(
		from, n, size,
		[&sim = sim, n, from, shard, life, read](bool ok) {
			Node &nd = sim.nodes[n];
			if (nd.life != life)
				return;
			ok = ok && sim.nodes[from].store.shards.count(shard);
			if (ok) {
				sim.nodes[n].store.shards.insert(shard);
				sim.answer(n, [&sim = sim, shard](NodeProtocol &k) { k.stored(sim.now, shard); });
			}
			read(ok, 0);	// read as it came
		},
		[&sim = sim, n, no, life, from, from_life] {
			const Node &s = sim.nodes[from];
			return sim.nodes[n].life == life && sim.nodes[n].compute.load_no == no && (s.life == from_life || s.power == Power::off);
		});
}
