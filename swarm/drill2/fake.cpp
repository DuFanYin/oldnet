// The drill's compute side (world.h, model.h). A node has one CPU. Each conversation has at most one
// step being computed; a step is syncs + 1 pieces of compute, and at each sync the node's part goes
// to its core (part_out) and the step waits for the sum of the group's (sum_in). While a step waits, the CPU
// goes to another conversation's step: the conversations take it in turn.
#include <cstdio>

#include "swarm/drill2/world.h"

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

// the syncs of a step on that seat, the head's included
int World::n_syncs(int seat, const Job &j) const
{
	if (lay.P < 2)
		return 0;
	return fc.syncs + (lay.last_group(seat) && j.final ? 1 : 0);
}

void World::NodeIo::compute(Job &&j)
{
	Fake &f = w.nodes[id].fake;
	const uint32_t conv = j.conv;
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
	const int regular = lay.P < 2 ? 0 : fc.syncs;
	if (r.seg >= n_syncs(f.seat, r.job)) {
		finish(n, conv);
		schedule(n);
		return;
	}
	std::vector<char> part;
	if (r.seg < regular)	// this seat's part: what any node of the seat would give
		part = model::bytes(model::part(f.states[conv].hash, r.acc, r.seg), fc.part_bytes * r.job.T);
	else {			// the head: the best token of this seat's rows
		const model::Best b = model::head(r.acc, lay.rank(f.seat), lay.P, fc.vocab);
		part.resize(8);
		memcpy(part.data(), &b.token, 4);
		memcpy(part.data() + 4, &b.logit, 4);
	}
	const uint32_t sync = (uint32_t)r.seg++, gen = r.job.gen;
	const int32_t step = r.job.step;
	r.waiting = true;
	nd.core->part_out(now, f.epoch, conv, gen, step, sync, std::move(part));
	schedule(n);
}

// A sync's sum: of partial sums, a value of a part's size that says the hash of the parts in rank
// order; of the head's parts, the best of them. A function of the parts alone.
std::vector<char> World::NodeIo::sum(uint32_t, int32_t, uint32_t sync, std::vector<std::vector<char>> &&parts)
{
	const int regular = w.lay.P < 2 ? 0 : w.fc.syncs;
	if ((int)sync < regular) {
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
	const int regular = w.lay.P < 2 ? 0 : w.fc.syncs;
	if ((int)sync < regular) {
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
	last_step = now;
	nd.core->done(now, f.epoch, conv, r.job.gen, r.job.step, std::move(d));
}

// M47: a step the core no longer wants still calls back now and then (a real compute side finishes
// what it began): with the generation it was given, and data that is not what it should be
void World::late_callback(int n, const Fake::Run &r)
{
	if (fc.late_cb <= 0 || !r.begun || rng.uniform() >= fc.late_cb)
		return;
	late_cbs++;
	const Job job = r.job;
	const uint32_t ep = nodes[n].fake.epoch;
	const int sync = r.seg;
	const uint64_t acc = r.acc ^ 0x5a5a5a5a5a5a5a5aULL;
	later_for(n, (uint64_t)(fc.step_ms * 1e6 * rng.uniform()), [this, n, job, ep, sync, acc] {
		Core &k = *nodes[n].core;
		if (sync < (lay.P < 2 ? 0 : fc.syncs))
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
		if (!nd.inc || nd.power == Power::off)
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

// asked between two steps: the state's hash and position, a little later
void World::NodeIo::snapshot(uint32_t conv, uint32_t gen)
{
	const uint32_t ep = w.nodes[id].fake.epoch;
	w.later_for(id, (uint64_t)(w.fc.snapshot_ms * 1e6), [this, conv, gen, ep] {
		Fake &f = w.nodes[id].fake;
		auto it = f.states.find(conv);
		if (f.epoch != ep)
			return;
		const Fake::St st = it == f.states.end() ? Fake::St{ 0, model::state0(f.seat, conv) } : it->second;
		std::vector<char> blob(8);
		if (!w.fc.tiny)	// M47: the state's real size, on the links (only the hash is read back)
			blob.resize(8 + (size_t)((w.fc.state_mb + w.fc.state_attn_mb * std::min(1.0, st.n_past / w.fc.state_pos)) * 1e6));
		memcpy(blob.data(), &st.hash, 8);
		w.nodes[id].core->snapshot_ready(w.now, ep, conv, gen, st.n_past, std::move(blob));
	});
}

void World::NodeIo::restore(uint32_t conv, uint32_t, int32_t n_past, std::vector<char> &&blob)
{
	Fake &f = w.nodes[id].fake;
	auto r = f.runs.find(conv);
	if (r != f.runs.end())
		w.late_callback(id, r->second);
	f.runs.erase(conv);
	Fake::St &st = f.states[conv];
	st.n_past = n_past;
	if (blob.size() >= 8)
		memcpy(&st.hash, blob.data(), 8);
}

// A share read: every state goes. Copied first when another node's storage has it and this one's has
// not (over the network, sharing the links: World::bulk); the copy fails if its path stays broken
// for the connection timeout, or its source no longer stores the share when it ends.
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
			if (nd.fake.load_no != no)
				return;
			nd.fake.loading = false;
			const bool ok = copied && W.stored[n].count(seat);
			nd.fake.ok = ok;
			if (ok)
				nd.t_ready = W.now;
			nd.core->loaded(W.now, epoch, ok);
			W.schedule(n);
		});
	};
	if (from < 0 || W.stored[n].count(seat)) {
		read(true);
		return;
	}
	const double size = W.lay.netcopy_ms / 1000 * W.net.rate_mbit * 1e6 / 8;
	W.bulk(from, n, size, [&W, n, from, seat, life, no, read](bool ok) {
		Node &nd = W.nodes[n];
		if (nd.life != life || nd.fake.load_no != no)
			return;
		ok = ok && W.stored[from].count(seat);
		if (ok) {
			W.stored[n].insert(seat);
			nd.core->stored(W.now, seat);
		}
		read(ok);
	});
}
