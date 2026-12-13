// The simulation's compute side (world.h, model.h). A node has one CPU. Each request has at most one
// step being computed; a step is all-reduces + 1 pieces of compute, and at each all-reduce the node's partial sum goes
// to its protocol (partial_out) and the step waits for the stage's partial sums (add) or their sum (sum_in).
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
// a little later, as the runtime's do (FakeConfig::cb_ms); answers to work since replaced come too:
// a shard load that another load replaced still says it is done, with its load epoch.
#include <cstdio>

#include "simulator/world.h"

void World::later_for(int n, uint64_t dt, std::function<void()> fn)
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

void World::answer(int n, std::function<void(NodeProtocol &)> fn)
{
	const uint64_t dt = fc.cb_ms > 0 ? (uint64_t)(fc.cb_ms * 1e6 * rng_cb[n].uniform()) : 0;
	later_for(n, dt, [this, n, fn = std::move(fn)] { fn(*nodes[n].protocol); });
}

// A node's checkpoints, as the runtime's storage keeps them (runtime/store.h): put, one is read from
// memory until the storage has written it; refused while others wait and it would take them past
// checkpoints_unwritten_max (of the layout's store and the largest state: checkpoint_most);
// what is not written is lost with the process; dropped, it goes at once. The storage does one thing at a
// time, each FakeConfig::storage's latency and its bytes at its rate (Storage::ns): a read (those asked go first),
// or else the next write; the protocol is told of a read when it is done, off its loop (checkpoint_read_done),
// one from memory at once after. No storage (neither): written and read at once, none lost.

bool World::NodeIo::checkpoint_put(uint32_t req_id, int shard, int32_t step, std::vector<char> &&d)
{
	const CheckpointKey k{ req_id, shard, step };
	if (!w.fc.storage.on()) {
		w.flash[id][k] = { std::move(d), w.now };
		w.later_for(id, 0, [this, k] { w.nodes[id].protocol->checkpoint_written(w.now, std::get<0>(k), std::get<1>(k), std::get<2>(k)); });
		return true;
	}
	Node &nd = w.nodes[id];
	auto it = nd.unwritten.find(k);
	const size_t others = nd.unwritten_bytes - (it != nd.unwritten.end() ? it->second.data.size() : 0);
	if (others > 0 && others + d.size() > checkpoints_unwritten_max(w.lay.store, w.checkpoint_most())) {
		w.checkpoints_refused++;
		return false;
	}
	const uint64_t no = ++w.serial;
	nd.unwritten_bytes = others + d.size();
	nd.unwritten[k] = Node::Put{ std::move(d), w.now, no };
	nd.writes.push_back({ k, no });
	w.storage_next(id);
	return true;
}

void World::NodeIo::checkpoint_read(uint32_t req_id, int shard, int32_t step)
{
	const CheckpointKey k{ req_id, shard, step };
	Node &nd = w.nodes[id];
	auto u = nd.unwritten.find(k);
	if (u == nd.unwritten.end() && w.fc.storage.on()) {
		nd.reads.push_back(k);
		w.storage_next(id);
		return;
	}
	auto f = w.flash[id].find(k);
	const bool ok = u != nd.unwritten.end() || f != w.flash[id].end();
	auto data = std::make_shared<std::vector<char>>(u != nd.unwritten.end() ? u->second.data : ok ? f->second.first : std::vector<char>());
	w.later_for(id, 0, [this, k, ok, data] {
		w.nodes[id].protocol->checkpoint_read_done(w.now, std::get<0>(k), std::get<1>(k), std::get<2>(k), ok, std::move(*data));
	});
}

void World::NodeIo::checkpoint_drop(uint32_t req_id, int shard, int32_t step)
{
	const CheckpointKey k{ req_id, shard, step };
	Node &nd = w.nodes[id];
	auto u = nd.unwritten.find(k);
	if (u != nd.unwritten.end()) {
		nd.unwritten_bytes -= u->second.data.size();
		nd.unwritten.erase(u);
	}
	w.flash[id].erase(k);
}

void World::storage_next(int n)
{
	Node &nd = nodes[n];
	if (nd.busy)
		return;
	if (!nd.reads.empty()) {
		const CheckpointKey k = nd.reads.front();
		nd.reads.pop_front();
		auto f = flash[n].find(k);
		const uint64_t dt = fc.storage.ns(1, f != flash[n].end() ? f->second.first.size() : 0);
		nd.busy = true;
		read_back_ns += dt;
		later_for(n, dt, [this, n, k] {
			nodes[n].busy = false;
			auto f = flash[n].find(k);	// as the storage has it now
			const bool ok = f != flash[n].end();
			nodes[n].protocol->checkpoint_read_done(now, std::get<0>(k), std::get<1>(k), std::get<2>(k), ok,
								ok ? std::vector<char>(f->second.first) : std::vector<char>());
			storage_next(n);
		});
		return;
	}
	while (!nd.writes.empty()) {
		const auto [k, no] = nd.writes.front();
		nd.writes.pop_front();
		auto u = nd.unwritten.find(k);
		if (u == nd.unwritten.end() || u->second.id != no)	// dropped, or put again
			continue;
		nd.busy = true;
		later_for(n, fc.storage.ns(1, u->second.data.size()), [this, n, k = k, no = no] {
			Node &d = nodes[n];
			d.busy = false;
			auto v = d.unwritten.find(k);
			if (v != d.unwritten.end() && v->second.id == no) {
				d.unwritten_bytes -= v->second.data.size();
				flash[n][k] = { std::move(v->second.data), v->second.t };
				d.unwritten.erase(v);
				d.protocol->checkpoint_written(now, std::get<0>(k), std::get<1>(k), std::get<2>(k));
			}
			storage_next(n);
		});
		return;
	}
}

int World::n_allreduces(int shard, bool final) const
{
	return lay.P < 2 ? 0 : regular() + (lay.last_stage(shard) && final ? 1 : 0);
}

// A state's bytes, as a snapshot or a checkpoint carries them: its hash, its shard and position, then its
// real size (FakeConfig::state_mb); 16 bytes with tiny
std::vector<char> World::state_blob(int shard, const Fake::St &st) const
{
	std::vector<char> blob(state_bytes(st.n_past), 0);
	const int32_t q = shard, n = st.n_past;
	memcpy(blob.data(), &st.hash, 8);
	memcpy(blob.data() + 8, &q, 4);
	memcpy(blob.data() + 12, &n, 4);
	return blob;
}

// a step is its all-reduces and one more pieces, step_ms in all for a token, longer by 5% a token for more
double World::piece_ns(int T) const
{
	return fc.step_ms * 1e6 / (fc.allreduces + 1) * (T == 1 ? 1 : 1 + 0.05 * T);
}

size_t World::state_bytes(int32_t n_past) const
{
	return 16 + (fc.tiny ? 0 : (size_t)((fc.state_mb + fc.state_attn_mb * std::min(1.0, n_past / fc.state_pos)) * 1e6));
}

size_t World::checkpoint_most() const
{
	return state_bytes((int32_t)fc.state_pos);
}

void World::NodeIo::compute(Job &&j)
{
	Fake &f = w.nodes[id].fake;
	const uint32_t req_id = j.req_id;
	char buf[240];
	const char *bad = nullptr;
	auto ref = w.refs.find(req_id);
	if (f.loading || !f.ok)
		bad = "without its shard loaded";
	else if (f.runs.count(req_id))
		bad = "while a step of it is being computed";
	else if (ref != w.refs.end() && j.step > ref->second.last())
		bad = "beyond its last step";
	if (bad) {
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d asked of the compute side %s", id, req_id, j.step, bad);
		w.log(buf);
	}
	Fake::Run r;
	r.job = std::move(j);
	r.no = ++w.serial;
	r.ready = true;
	// a node of stage 0 that does not hold the tables has the step's rows from one that does first, its CPU free
	// meanwhile; from none: the shard cannot be computed here, as one whose load failed (the runtime's: the state
	// lost, the load failed)
	std::optional<uint64_t> rows;
	if (!bad && w.lay.first_stage(f.shard) && !w.lay.holds_tables(id)) {
		if (!(rows = w.rows_ns(id, r.job.T))) {
			w.rows_none++;
			w.answer(id, [&W = w, e = f.load_epoch, req_id, v = r.job.state_version](NodeProtocol &k) {
				k.lost(W.now, e, req_id, v);
				k.loaded(W.now, e, false);
			});
			return;
		}
		r.ready = false;
		w.rows_remote++;
	}
	const uint64_t no = r.no;
	f.runs[req_id] = std::move(r);
	if (rows)
		w.later_for(id, *rows, [&W = w, n = id, req_id, no] {
			Fake &g = W.nodes[n].fake;
			auto it = g.runs.find(req_id);
			if (it != g.runs.end() && it->second.no == no) {
				it->second.ready = true;
				W.schedule(n);
			}
		});
	w.schedule(id);
}

std::optional<uint64_t> World::rows_ns(int n, int T) const
{
	for (const int h : rows_order(lay, n))
		if (running(h) && conn(n, h))
			return latency(n, h, 12 + (size_t)T * fc.rows_embd * 4) +
			       latency(h, n, 8 + (size_t)((double)T * fc.rows_embd * fc.row_embd_bytes)) +
			       latency(n, h, 12 + (size_t)T * fc.rows_ple * 4) +
			       latency(h, n, 8 + (size_t)((double)T * fc.rows_ple * fc.row_ple_bytes));
	return std::nullopt;
}

// the CPU to the step to go first of those that want it, taken from the step computing if that one goes after it
void World::schedule(int n)
{
	Node &nd = nodes[n];
	Fake &f = nd.fake;
	if (f.loading || f.runs.empty())
		return;
	bool held = false;		// the broken compute side: a step begun keeps the others out
	if (fc.hold)
		for (const auto &[k, r] : f.runs)
			held = held || r.begun;
	auto before = [](const Fake::Run &a, const Fake::Run &b) {
		return step_claim(a.job.T, a.job.req_id) < step_claim(b.job.T, b.job.req_id);
	};
	Fake::Run *pick = nullptr;
	for (auto &[k, r] : f.runs)
		if (r.ready && (!held || r.begun) && (!pick || before(r, *pick)))
			pick = &r;
	if (!pick)
		return;
	if (f.busy) {		// a step forgotten meanwhile ends its piece
		auto cur = f.runs.find(f.running);
		if (fc.hold || cur == f.runs.end() || cur->second.no != f.running_no || !before(*pick, cur->second))
			return;
		cur->second.left = f.piece_end - now;
		cur->second.cut = true;
		cur->second.ready = true;
		f.busy = false;
		f.piece = ++serial;	// its piece's end does nothing
	}
	Fake::Run &r = *pick;
	const uint32_t req_id = r.job.req_id;
	if (!r.begun) {
		Fake::St &st = f.states.try_emplace(req_id, Fake::St{ 0, model::state0(f.shard, req_id) }).first->second;
		if (st.n_past != r.job.pos) {
			char buf[200];
			snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d given at %d, the state is at %d", n, req_id,
				 r.job.step, r.job.pos, st.n_past);
			log(buf);
		}
		r.acc = model::input(r.job.pos, r.job.tokens, r.job.hidden.empty() ? 0 : model::digest(r.job.hidden));
		if (lay.P < 2)
			r.acc = mix64(r.acc, st.hash);
		r.begun = true;
	}
	r.ready = false;
	f.busy = true;
	f.running = req_id;
	f.running_no = r.no;
	const uint64_t piece_no = f.piece = ++serial, run_no = r.no;
	const uint64_t dt = r.cut ? r.left
				  : (uint64_t)(piece_ns(r.job.T) * (slow.empty() ? 1.0 : slow[n]));
	r.cut = false;
	f.piece_end = now + dt;
	later_for(n, dt, [this, n, req_id, run_no, piece_no] { piece(n, req_id, run_no, piece_no); });
}

// a piece of a step computed: the next all-reduce, or the step's end
void World::piece(int n, uint32_t req_id, uint64_t run_no, uint64_t piece_no)
{
	Node &nd = nodes[n];
	Fake &f = nd.fake;
	if (!f.busy || f.piece != piece_no)
		return;
	f.busy = false;
	auto it = f.runs.find(req_id);
	if (it == f.runs.end() || it->second.no != run_no) {	// forgotten meanwhile
		schedule(n);
		return;
	}
	Fake::Run &r = it->second;
	if (r.allreduces_done >= n_allreduces(f.shard, r.job.final)) {
		finish(n, req_id);
		schedule(n);
		return;
	}
	std::vector<char> partial;
	if (r.allreduces_done < regular())	// this shard's partial sum: what any node of the shard would give
		partial = model::partial_value(model::partial(f.states[req_id].hash, r.acc, r.allreduces_done), fc.partial_bytes * r.job.T, lay.P);
	else {			// the head: the best token of this shard's rows
		const model::Best b = model::head(r.acc, lay.rank(f.shard), lay.P, fc.vocab);
		partial.resize(8);
		memcpy(partial.data(), &b.token, 4);
		memcpy(partial.data() + 4, &b.logit, 4);
	}
	const uint32_t allreduce = (uint32_t)r.allreduces_done++, state_version = r.job.state_version, load_epoch = f.load_epoch;
	const int32_t step = r.job.step;
	r.waiting = true;
	const bool sum = (int)allreduce < regular();	// not the head's: its best is taken
	answer(n, [this, load_epoch, req_id, state_version, step, allreduce, sum, partial = std::move(partial)](NodeProtocol &k) mutable {
		k.partial_out(now, load_epoch, req_id, state_version, step, allreduce, std::move(partial), sum);
	});
	schedule(n);
}

// An all-reduce's sum: of partial sums, a value of a partial sum's size whose every slice says the hash of that slice
// of the partial sums in rank order (fake_model.h); of the head's partial sums, the best of them. A function of the
// partial sums alone. The step goes on with it, and it is given back to the protocol at once (as the runtime's comes
// before the step's next partial sum).
void World::NodeIo::add(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials)
{
	std::vector<char> out;
	bool ok = !partials.empty();
	for (const auto &p : partials)
		ok = ok && p.size() == partials[0].size();
	if (ok && (int)allreduce < w.regular()) {
		const size_t n = partials[0].size();
		out.assign(n < 8 ? 8 : n, 0);
		for (int s = 0; s < w.lay.P; s++) {
			const ByteRange sl = slice_of(n, s, w.lay.P);
			std::vector<const char *> ps;
			for (const auto &p : partials)
				ps.push_back(p.data() + sl.at);
			model::put(out, sl.at, sl.size, model::slice_sum(ps, sl.size));
		}
	} else if (ok) {
		out.assign(8, 0);
		float best = -1;		// the head: the highest logit, the lower rank of equals
		for (const auto &p : partials) {
			float l = -1;
			if (p.size() >= 8)
				memcpy(&l, p.data() + 4, 4);
			if (l > best) {
				best = l;
				out = p;
			}
		}
	}
	if (out.size() < 8) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d all-reduce %u: partial sums given that do not add up", id,
			 req_id, step, allreduce);
		w.log(buf);
		return;
	}
	Fake &f = w.nodes[id].fake;
	auto it = f.runs.find(req_id);
	if (it == f.runs.end() || !it->second.waiting || it->second.job.state_version != state_version || it->second.job.step != step ||
	    (int)allreduce != it->second.allreduces_done - 1)
		return;
	const uint32_t load_epoch = f.load_epoch;
	w.later_for(id, 0, [this, load_epoch, req_id, state_version, step, allreduce, s = out]() mutable {
		w.nodes[id].protocol->sum_made(w.now, load_epoch, req_id, state_version, step, allreduce, std::move(s));
	});
	sum_in(req_id, state_version, step, allreduce, std::move(out));
}

// A slice of an all-reduce's partial sums: that slice of the sum (as add makes it), given back to the protocol at once;
// the step waits on for the sum
void World::NodeIo::add_slice(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, uint32_t slice,
			      std::vector<std::vector<char>> &&slices)
{
	bool ok = !slices.empty() && (int)allreduce < w.regular();
	for (const auto &p : slices)
		ok = ok && p.size() == slices[0].size();
	if (!ok) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u step %d all-reduce %u: slices given that do not add up", id,
			 req_id, step, allreduce);
		w.log(buf);
		return;
	}
	Fake &f = w.nodes[id].fake;
	auto it = f.runs.find(req_id);
	if (it == f.runs.end() || !it->second.waiting || it->second.job.state_version != state_version || it->second.job.step != step ||
	    (int)allreduce != it->second.allreduces_done - 1)
		return;
	const size_t n = slices[0].size();
	std::vector<const char *> ps;
	for (const auto &p : slices)
		ps.push_back(p.data());
	std::vector<char> out(n, 0);
	model::put(out, 0, n, model::slice_sum(ps, n));
	const uint32_t load_epoch = f.load_epoch;
	w.later_for(id, 0, [this, load_epoch, req_id, state_version, step, allreduce, slice, s = std::move(out)]() mutable {
		w.nodes[id].protocol->slice_made(w.now, load_epoch, req_id, state_version, step, allreduce, slice, std::move(s));
	});
}

void World::NodeIo::sum_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum)
{
	Fake &f = w.nodes[id].fake;
	auto it = f.runs.find(req_id);
	if (it == f.runs.end())
		return;
	Fake::Run &r = it->second;
	if (!r.waiting || r.job.state_version != state_version || r.job.step != step || (int)allreduce != r.allreduces_done - 1 || sum.size() < 8)
		return;
	r.waiting = false;
	if ((int)allreduce < w.regular()) {
		r.acc = mix64(r.acc, model::sum_said(sum, w.lay.P));
		r.ready = true;
		w.schedule(id);
		return;
	}
	memcpy(&r.token, sum.data(), 4);
	const uint64_t run_no = r.no;
	w.later_for(id, 0, [this, req_id, run_no] {
		Fake &ff = w.nodes[id].fake;
		auto i2 = ff.runs.find(req_id);
		if (i2 == ff.runs.end() || i2->second.no != run_no)
			return;
		w.finish(id, req_id);
		w.schedule(id);
	});
}

// the step's end: the state takes it in; what the stage hands on, or the step's token
void World::finish(int n, uint32_t req_id)
{
	Node &nd = nodes[n];
	Fake &f = nd.fake;
	Fake::Run r = std::move(f.runs[req_id]);
	f.runs.erase(req_id);
	Fake::St &st = f.states[req_id];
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
		d.hidden = model::bytes(model::hidden(r.acc), fc.hidden_bytes * r.job.T);
	else if (r.job.final) {
		d.has_token = true;
		d.token = lay.P < 2 ? model::head(r.acc, 0, 1, fc.vocab).token : r.token;
	}
	last_work = now;
	const uint32_t load_epoch = f.load_epoch, state_version = r.job.state_version;
	const int32_t step = r.job.step;
	answer(n, [this, load_epoch, req_id, state_version, step, d = std::move(d)](NodeProtocol &k) mutable { k.done(now, load_epoch, req_id, state_version, step, std::move(d)); });
}

// A step the protocol no longer wants still calls back now and then (a real compute side finishes
// what it began): with the state version it was given, and data that is not what it should be
void World::late_callback(int n, const Fake::Run &r)
{
	if (fc.late_cb <= 0 || !r.begun || rng_cb[n].uniform() >= fc.late_cb)
		return;
	late_cbs++;
	const Job job = r.job;
	const uint32_t load_epoch = nodes[n].fake.load_epoch;
	const int allreduce = r.allreduces_done;
	const uint64_t acc = r.acc ^ 0x5a5a5a5a5a5a5a5aULL;
	later_for(n, (uint64_t)(fc.step_ms * 1e6 * rng_cb[n].uniform()), [this, n, job, load_epoch, allreduce, acc] {
		NodeProtocol &k = *nodes[n].protocol;
		if (allreduce < regular())
			k.partial_out(now, load_epoch, job.req_id, job.state_version, job.step, (uint32_t)allreduce, model::bytes(acc, fc.partial_bytes * job.T));
		Done d;
		if (!lay.last_stage(nodes[n].fake.shard))
			d.hidden = model::bytes(model::hidden(acc), fc.hidden_bytes * job.T);
		else if (job.final) {
			d.has_token = true;
			d.token = (int32_t)(acc % (uint64_t)fc.vocab);
		}
		k.done(now, load_epoch, job.req_id, job.state_version, job.step, std::move(d));
	});
}

// Every 100 ms, each node's memory as FakeConfig counts it (mem_mb); a node over goes off
void World::mem_tick()
{
	at(now + 100000000ULL, [this] { mem_tick(); });
	for (int n = 0; n < lay.N; n++) {
		Node &nd = nodes[n];
		if (!alive(n))
			continue;
		int T = 1;
		for (const auto &[k, r] : nd.fake.runs)
			if (r.begun)
				T = std::max(T, r.job.T);
		double mb = fc.mem_base + fc.mem_tok_kb * T / 1024 + nd.protocol->counts.held_now / 1048576.0;
		for (const auto &[k, st] : nd.fake.states)
			mb += fc.graph_mb + fc.state_kb * st.n_past / 1024;
		mem_most = std::max(mem_most, mb);
		if (fc.mem_mb > 0 && mb > fc.mem_mb) {
			char buf[160];
			snprintf(buf, sizeof(buf), "at %.3f node %d: out of memory (%.1f MiB, %zu requests, a step of %d tokens)",
				 now / 1e9, n, mb, nd.fake.states.size(), T);
			mem_over.push_back(buf);
			log(std::string("simulation: ") + buf);
			power_off(n);
		}
	}
}

void World::NodeIo::forget(uint32_t req_id)
{
	Fake &f = w.nodes[id].fake;
	auto r = f.runs.find(req_id);
	if (r != f.runs.end())
		w.late_callback(id, r->second);
	f.states.erase(req_id);
	f.runs.erase(req_id);
}

// asked between two steps: the state's bytes, a little later
void World::NodeIo::snapshot(uint32_t req_id, uint32_t state_version)
{
	Fake &f0 = w.nodes[id].fake;
	if (f0.loading || !f0.ok || f0.runs.count(req_id)) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u's state asked for %s", id, req_id,
			 f0.runs.count(req_id) ? "while a step of it is being computed" : "without its shard loaded");
		w.log(buf);
	}
	const uint32_t load_epoch = f0.load_epoch;
	// twice the state's bytes at the device's memory bandwidth: read, and written into the snapshot
	auto at = f0.states.find(req_id);
	const uint64_t ns = (uint64_t)(2.0 * (double)w.state_bytes(at == f0.states.end() ? 0 : at->second.n_past) / w.fc.mem_gbs);
	w.later_for(id, ns, [this, req_id, state_version, load_epoch] {
		Fake &f = w.nodes[id].fake;
		auto it = f.states.find(req_id);
		if (f.load_epoch != load_epoch)
			return;
		const Fake::St st = it == f.states.end() ? Fake::St{ 0, model::state0(f.shard, req_id) } : it->second;
		w.answer(id, [this, load_epoch, req_id, state_version, n_past = st.n_past, blob = w.state_blob(f.shard, st)](NodeProtocol &k) mutable {
			k.snapshot_ready(w.now, load_epoch, req_id, state_version, n_past, std::move(blob));
		});
	});
}

// a state put in place: bytes that are not a state of this shard at that position are the protocol's error
void World::NodeIo::restore(uint32_t req_id, uint32_t, int32_t n_past, std::vector<char> &&blob)
{
	Fake &f = w.nodes[id].fake;
	auto r = f.runs.find(req_id);
	if (r != f.runs.end())
		w.late_callback(id, r->second);
	f.runs.erase(req_id);
	Fake::St &st = f.states[req_id];
	st.n_past = n_past;
	int32_t q = -1, n = -1;
	if (blob.size() >= 16) {
		memcpy(&st.hash, blob.data(), 8);
		memcpy(&q, blob.data() + 8, 4);
		memcpy(&n, blob.data() + 12, 4);
	}
	const bool size_ok = blob.size() == w.state_blob(f.shard, Fake::St{ n_past, 0 }).size();
	if (f.loading || !f.ok || q != f.shard || n != n_past || !size_ok) {
		char buf[260];
		snprintf(buf, sizeof(buf), "node %d: WRONG: request %u restored on shard %d at %d from %zu bytes of shard %d at %d%s", id,
			 req_id, f.shard, n_past, blob.size(), q, n, f.loading || !f.ok ? ", its shard not read" : "");
		w.log(buf);
	}
}

// A shard load: every state goes. Fetched first when another node's storage has it and this one's has
// not (over the network, sharing the links: World::bulk); the fetch fails if its path stays broken
// for the connection timeout from when it broke, or its source no longer stores the shard when it ends.
// A read from storage that a later one replaced still ends, and says so with its load epoch; a fetch
// that ends is in the storage. A fetch stops, failed, as the runtime's (runtime/shard.cpp), when a
// later load replaces it, when the node is gone, or when its source is up again after a restart (the new
// process does not serve it). In a counterfactual (World::frozen) none ends: the judge's world is frozen with
// the nodes on the shards they are on, and one whose load ended would be one it does not have.
void World::NodeIo::load(int shard, int from, uint32_t load_epoch)
{
	World &W = w;
	const int n = id;
	Fake &f = W.nodes[n].fake;
	for (const auto &[k, r] : f.runs)
		W.late_callback(n, r);
	f.states.clear();
	f.runs.clear();
	f.loading = true;
	f.ok = false;
	f.shard = shard;
	f.load_epoch = load_epoch;
	const uint64_t no = f.load_no = ++W.serial, life = W.nodes[n].life;
	for (const auto &[k, t] : W.transfers)
		if (t.wanted && !t.wanted()) {	// a fetch for a load this one replaces: stopped now
			W.reflow();
			break;
		}
	const bool warm = W.fc.warm && W.nodes[n].incarnation == 1 && from < 0 && W.now < 1000000000ULL;
	auto read = [&W, n, no, shard, load_epoch, warm](bool in_storage) {
		W.later_for(n, in_storage && !warm ? (uint64_t)(W.fc.load_ms * 1e6) : 0, [&W, n, no, shard, load_epoch, in_storage] {
			if (W.frozen)
				return;
			Node &nd = W.nodes[n];
			const bool ok = in_storage && W.stored[n].count(shard);
			W.last_work = W.now;
			if (nd.fake.load_no == no) {
				nd.fake.loading = false;
				nd.fake.ok = ok;
				if (ok)
					nd.t_ready = W.now;
				W.schedule(n);
			}
			W.answer(n, [&W, load_epoch, ok](NodeProtocol &k) { k.loaded(W.now, load_epoch, ok); });
		});
	};
	if (from < 0 || W.stored[n].count(shard)) {
		read(true);
		return;
	}
	const double size = W.fc.fetch_ms / 1000 * W.net.rate_mbit * 1e6 / 8;
	const uint64_t from_life = W.nodes[from].life;
	W.bulk(
		from, n, size,
		[&W, n, from, shard, life, read](bool ok) {
			Node &nd = W.nodes[n];
			if (nd.life != life)
				return;
			ok = ok && W.stored[from].count(shard);
			if (ok) {
				W.stored[n].insert(shard);
				W.answer(n, [&W, shard](NodeProtocol &k) { k.stored(W.now, shard); });
			}
			read(ok);
		},
		[&W, n, no, life, from, from_life] {
			const Node &s = W.nodes[from];
			return W.nodes[n].life == life && W.nodes[n].fake.load_no == no && (s.life == from_life || s.power == Power::off);
		});
}
