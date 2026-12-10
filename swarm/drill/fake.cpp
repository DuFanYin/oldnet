// The drill's compute side (world.h, model.h). A node has one CPU. Each conversation has at most one
// step being computed; a step is syncs + 1 pieces of compute, and at each sync the node's part goes
// to its core (part_out) and the step waits for the sum of the group's (sum_in). While a step waits, the CPU
// goes to another conversation's step: the conversations take it in turn.
//
// It holds the core to the contract of core.h (Compute) and writes WRONG where the core breaks it:
// a step asked while the share is not read, a second step of a conversation while one is computed, a
// step beyond the conversation's last, a step given at another position than its state's, a state
// restored from bytes that are not a state of its seat at that position. Its answers reach the core
// a little later, as the runtime's do (FakeConfig::cb_ms); answers to work since replaced come too:
// a share read that another read replaced still says it is done, with its epoch.
#include <cstdio>

#include "swarm/drill/world.h"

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

void World::answer(int n, std::function<void(Core &)> fn)
{
	const uint64_t dt = fc.cb_ms > 0 ? (uint64_t)(fc.cb_ms * 1e6 * rng_cb[n].uniform()) : 0;
	later_for(n, dt, [this, n, fn = std::move(fn)] { fn(*nodes[n].core); });
}

int World::n_syncs(int seat, bool final) const
{
	return lay.P < 2 ? 0 : regular() + (lay.last_group(seat) && final ? 1 : 0);
}

// A state's bytes, as a snapshot or a save carries them: its hash, its seat and position, then its
// real size (FakeConfig::state_mb); 16 bytes with tiny
std::vector<char> World::state_blob(int seat, const Fake::St &st) const
{
	const size_t n_bytes = 16 + (fc.tiny ? 0 : (size_t)((fc.state_mb + fc.state_attn_mb * std::min(1.0, st.n_past / fc.state_pos)) * 1e6));
	std::vector<char> blob(n_bytes, 0);
	const int32_t q = seat, n = st.n_past;
	memcpy(blob.data(), &st.hash, 8);
	memcpy(blob.data() + 8, &q, 4);
	memcpy(blob.data() + 12, &n, 4);
	return blob;
}

void World::NodeIo::compute(Job &&j)
{
	Fake &f = w.nodes[id].fake;
	const uint32_t conv = j.conv;
	char buf[240];
	const char *bad = nullptr;
	auto ref = w.refs.find(conv);
	if (f.loading || !f.ok)
		bad = "without its share read";
	else if (f.runs.count(conv))
		bad = "while a step of it is being computed";
	else if (ref != w.refs.end() && j.step > ref->second.last())
		bad = "beyond its last step";
	if (bad) {
		snprintf(buf, sizeof(buf), "node %d: WRONG: conversation %u step %d asked of the compute side %s", id, conv, j.step, bad);
		w.log(buf);
	}
	Fake::Run r;
	r.job = std::move(j);
	r.no = ++w.serial;
	r.ready = true;
	f.runs[conv] = std::move(r);
	w.schedule(id);
}

// the CPU to the next conversation whose step wants it
void World::schedule(int n)
{
	Node &nd = nodes[n];
	Fake &f = nd.fake;
	if (f.busy || f.loading || f.runs.empty())
		return;
	bool held = false;		// the broken compute side: a step begun keeps the others out
	if (fc.hold)
		for (const auto &[k, r] : f.runs)
			held = held || r.begun;
	Fake::Run *pick = nullptr;
	auto it = f.runs.upper_bound(f.last);
	for (size_t i = 0; i < f.runs.size() && !pick; i++, ++it) {
		if (it == f.runs.end())
			it = f.runs.begin();
		if (it->second.ready && (!held || it->second.begun))
			pick = &it->second;
	}
	if (!pick)
		return;
	Fake::Run &r = *pick;
	const uint32_t conv = r.job.conv;
	if (!r.begun) {
		Fake::St &st = f.states.try_emplace(conv, Fake::St{ 0, model::state0(f.seat, conv) }).first->second;
		if (st.n_past != r.job.pos) {
			char buf[200];
			snprintf(buf, sizeof(buf), "node %d: WRONG: conversation %u step %d given at %d, the state is at %d", n, conv,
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
	f.last = conv;
	const uint64_t piece_no = f.piece = ++serial, run_no = r.no;
	const uint64_t dt = (uint64_t)(fc.step_ms * 1e6 / (fc.syncs + 1) * (r.job.T == 1 ? 1 : 1 + 0.05 * r.job.T) *
				       (slow.empty() ? 1.0 : slow[n]));
	later_for(n, dt, [this, n, conv, run_no, piece_no] { piece(n, conv, run_no, piece_no); });
}

// a piece of a step computed: the next sync, or the step's end
void World::piece(int n, uint32_t conv, uint64_t run_no, uint64_t piece_no)
{
	Node &nd = nodes[n];
	Fake &f = nd.fake;
	if (!f.busy || f.piece != piece_no)
		return;
	f.busy = false;
	auto it = f.runs.find(conv);
	if (it == f.runs.end() || it->second.no != run_no) {	// forgotten meanwhile
		schedule(n);
		return;
	}
	Fake::Run &r = it->second;
	if (r.seg >= n_syncs(f.seat, r.job.final)) {
		finish(n, conv);
		schedule(n);
		return;
	}
	std::vector<char> part;
	if (r.seg < regular())	// this seat's part: what any node of the seat would give
		part = model::bytes(model::part(f.states[conv].hash, r.acc, r.seg), fc.part_bytes * r.job.T);
	else {			// the head: the best token of this seat's rows
		const model::Best b = model::head(r.acc, lay.rank(f.seat), lay.P, fc.vocab);
		part.resize(8);
		memcpy(part.data(), &b.token, 4);
		memcpy(part.data() + 4, &b.logit, 4);
	}
	const uint32_t sync = (uint32_t)r.seg++, gen = r.job.gen, ep = f.epoch;
	const int32_t step = r.job.step;
	r.waiting = true;
	answer(n, [this, ep, conv, gen, step, sync, part = std::move(part)](Core &k) mutable {
		k.part_out(now, ep, conv, gen, step, sync, std::move(part));
	});
	schedule(n);
}

// A sync's sum: of partial sums, a value of a part's size that says the hash of the parts in rank
// order; of the head's parts, the best of them. A function of the parts alone; nothing when the
// parts' sizes differ (the core's contract: it asks again).
std::vector<char> World::NodeIo::sum(uint32_t, int32_t, uint32_t sync, std::vector<std::vector<char>> &&parts)
{
	for (const auto &p : parts)
		if (p.size() != parts[0].size())
			return {};
	if ((int)sync < w.regular()) {
		uint64_t s = 0;
		for (const auto &p : parts)
			s = mix64(s, model::digest(p));
		return model::bytes(s, parts.empty() ? 8 : parts[0].size());
	}
	std::vector<char> out(8, 0);
	float best = -1;		// the head: the highest logit, the lower rank of equals
	for (const auto &p : parts) {
		float l = -1;
		if (p.size() >= 8)
			memcpy(&l, p.data() + 4, 4);
		if (l > best) {
			best = l;
			out = p;
		}
	}
	return out;
}

void World::NodeIo::sum_in(uint32_t conv, uint32_t gen, int32_t step, uint32_t sync, std::vector<char> &&sum)
{
	Fake &f = w.nodes[id].fake;
	auto it = f.runs.find(conv);
	if (it == f.runs.end())
		return;
	Fake::Run &r = it->second;
	if (!r.waiting || r.job.gen != gen || r.job.step != step || (int)sync != r.seg - 1 || sum.size() < 8)
		return;
	r.waiting = false;
	if ((int)sync < w.regular()) {
		uint64_t s;
		memcpy(&s, sum.data(), 8);
		r.acc = mix64(r.acc, s);
		r.ready = true;
		w.schedule(id);
		return;
	}
	memcpy(&r.token, sum.data(), 4);
	const uint64_t run_no = r.no;
	w.later_for(id, 0, [this, conv, run_no] {
		Fake &ff = w.nodes[id].fake;
		auto i2 = ff.runs.find(conv);
		if (i2 == ff.runs.end() || i2->second.no != run_no)
			return;
		w.finish(id, conv);
		w.schedule(id);
	});
}

// the step's end: the state takes it in; what the group hands on, or the step's token
void World::finish(int n, uint32_t conv)
{
	Node &nd = nodes[n];
	Fake &f = nd.fake;
	Fake::Run r = std::move(f.runs[conv]);
	f.runs.erase(conv);
	Fake::St &st = f.states[conv];
	st.hash = model::next_state(st.hash, r.acc);
	st.n_past = r.job.pos + r.job.T;
	auto ref = refs.find(conv);	// bit for bit the state of the conversation computed in one place
	if (ref != refs.end() && r.job.step < (int32_t)ref->second.state.size() && ref->second.state[r.job.step][f.seat] != st.hash) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: conversation %u step %d on seat %d: the state is not the reference's", n,
			 conv, r.job.step, f.seat);
		log(buf);
	}
	Done d;
	if (!lay.last_group(f.seat))
		d.hidden = model::bytes(model::hidden(r.acc), fc.hidden_bytes * r.job.T);
	else if (r.job.final) {
		d.has_token = true;
		d.token = lay.P < 2 ? model::head(r.acc, 0, 1, fc.vocab).token : r.token;
	}
	last_work = now;
	const uint32_t ep = f.epoch, gen = r.job.gen;
	const int32_t step = r.job.step;
	answer(n, [this, ep, conv, gen, step, d = std::move(d)](Core &k) mutable { k.done(now, ep, conv, gen, step, std::move(d)); });
}

// M47: a step the core no longer wants still calls back now and then (a real compute side finishes
// what it began): with the generation it was given, and data that is not what it should be
void World::late_callback(int n, const Fake::Run &r)
{
	if (fc.late_cb <= 0 || !r.begun || rng_cb[n].uniform() >= fc.late_cb)
		return;
	late_cbs++;
	const Job job = r.job;
	const uint32_t ep = nodes[n].fake.epoch;
	const int sync = r.seg;
	const uint64_t acc = r.acc ^ 0x5a5a5a5a5a5a5a5aULL;
	later_for(n, (uint64_t)(fc.step_ms * 1e6 * rng_cb[n].uniform()), [this, n, job, ep, sync, acc] {
		Core &k = *nodes[n].core;
		if (sync < regular())
			k.part_out(now, ep, job.conv, job.gen, job.step, (uint32_t)sync, model::bytes(acc, fc.part_bytes * job.T));
		Done d;
		if (!lay.last_group(nodes[n].fake.seat))
			d.hidden = model::bytes(model::hidden(acc), fc.hidden_bytes * job.T);
		else if (job.final) {
			d.has_token = true;
			d.token = (int32_t)(acc % (uint64_t)fc.vocab);
		}
		k.done(now, ep, job.conv, job.gen, job.step, std::move(d));
	});
}

// M47: every 100 ms, each node's memory as section 11.1 counts it; a node over goes off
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
		double mb = fc.mem_base + fc.mem_tok_kb * T / 1024 + nd.core->held_now / 1048576.0;
		for (const auto &[k, st] : nd.fake.states)
			mb += fc.graph_mb + fc.state_kb * st.n_past / 1024;
		mem_most = std::max(mem_most, mb);
		if (fc.mem_mb > 0 && mb > fc.mem_mb) {
			char buf[160];
			snprintf(buf, sizeof(buf), "at %.3f node %d: out of memory (%.1f MiB, %zu conversations, a step of %d tokens)",
				 now / 1e9, n, mb, nd.fake.states.size(), T);
			mem_over.push_back(buf);
			log(std::string("drill: ") + buf);
			power_off(n);
		}
	}
}

void World::NodeIo::forget(uint32_t conv)
{
	Fake &f = w.nodes[id].fake;
	auto r = f.runs.find(conv);
	if (r != f.runs.end())
		w.late_callback(id, r->second);
	f.states.erase(conv);
	f.runs.erase(conv);
}

// asked between two steps: the state's bytes, a little later
void World::NodeIo::snapshot(uint32_t conv, uint32_t gen)
{
	Fake &f0 = w.nodes[id].fake;
	if (f0.loading || !f0.ok || f0.runs.count(conv)) {
		char buf[200];
		snprintf(buf, sizeof(buf), "node %d: WRONG: conversation %u's state asked for %s", id, conv,
			 f0.runs.count(conv) ? "while a step of it is being computed" : "without its share read");
		w.log(buf);
	}
	const uint32_t ep = f0.epoch;
	w.later_for(id, (uint64_t)(w.fc.snapshot_ms * 1e6), [this, conv, gen, ep] {
		Fake &f = w.nodes[id].fake;
		auto it = f.states.find(conv);
		if (f.epoch != ep)
			return;
		const Fake::St st = it == f.states.end() ? Fake::St{ 0, model::state0(f.seat, conv) } : it->second;
		w.answer(id, [this, ep, conv, gen, n_past = st.n_past, blob = w.state_blob(f.seat, st)](Core &k) mutable {
			k.snapshot_ready(w.now, ep, conv, gen, n_past, std::move(blob));
		});
	});
}

// a state put in place: bytes that are not a state of this seat at that position are the core's error
void World::NodeIo::restore(uint32_t conv, uint32_t, int32_t n_past, std::vector<char> &&blob)
{
	Fake &f = w.nodes[id].fake;
	auto r = f.runs.find(conv);
	if (r != f.runs.end())
		w.late_callback(id, r->second);
	f.runs.erase(conv);
	Fake::St &st = f.states[conv];
	st.n_past = n_past;
	int32_t q = -1, n = -1;
	if (blob.size() >= 16) {
		memcpy(&st.hash, blob.data(), 8);
		memcpy(&q, blob.data() + 8, 4);
		memcpy(&n, blob.data() + 12, 4);
	}
	const bool size_ok = blob.size() == w.state_blob(f.seat, Fake::St{ n_past, 0 }).size();
	if (f.loading || !f.ok || q != f.seat || n != n_past || !size_ok) {
		char buf[260];
		snprintf(buf, sizeof(buf), "node %d: WRONG: conversation %u restored on seat %d at %d from %zu bytes of seat %d at %d%s", id,
			 conv, f.seat, n_past, blob.size(), q, n, f.loading || !f.ok ? ", its share not read" : "");
		w.log(buf);
	}
}

// A share read: every state goes. Copied first when another node's storage has it and this one's has
// not (over the network, sharing the links: World::bulk); the copy fails if its path stays broken
// for the connection timeout, or its source no longer stores the share when it ends. A read that a
// later one replaced still ends, and says so with its epoch; a copy that ends is in the storage.
void World::NodeIo::load(int seat, int from, uint32_t epoch)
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
	f.seat = seat;
	f.epoch = epoch;
	const uint64_t no = f.load_no = ++W.serial, life = W.nodes[n].life;
	const bool warm = W.fc.warm && W.nodes[n].inc == 1 && from < 0 && W.now < 1000000000ULL;
	auto read = [&W, n, no, seat, epoch, warm](bool copied) {
		W.later_for(n, copied && !warm ? (uint64_t)(W.lay.load_ms * 1e6) : 0, [&W, n, no, seat, epoch, copied] {
			Node &nd = W.nodes[n];
			const bool ok = copied && W.stored[n].count(seat);
			W.last_work = W.now;
			if (nd.fake.load_no == no) {
				nd.fake.loading = false;
				nd.fake.ok = ok;
				if (ok)
					nd.t_ready = W.now;
				W.schedule(n);
			}
			W.answer(n, [&W, epoch, ok](Core &k) { k.loaded(W.now, epoch, ok); });
		});
	};
	if (from < 0 || W.stored[n].count(seat)) {
		read(true);
		return;
	}
	const double size = W.lay.netcopy_ms / 1000 * W.net.rate_mbit * 1e6 / 8;
	W.bulk(from, n, size, [&W, n, from, seat, life, read](bool ok) {
		Node &nd = W.nodes[n];
		if (nd.life != life)
			return;
		ok = ok && W.stored[from].count(seat);
		if (ok) {
			W.stored[n].insert(seat);
			W.answer(n, [&W, seat](Core &k) { k.stored(W.now, seat); });
		}
		read(ok);
	});
}
