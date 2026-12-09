// The drill's compute side (world.h): each node works through its jobs one at a time, in the order
// its core gives them. A step is syncs + 1 pieces of compute; at each sync the node's partial sum
// goes to its core (part_out) and the step waits for the sum (sum_in). Everything that comes out is a
// hash of what went in: a seat's state, the step's tokens and hidden state, the sums in rank order.
#include <cstring>

#include "swarm/drill/world.h"

static uint64_t digest_of(const std::vector<char> &d)
{
	uint64_t h = 0x84222325cbf29ce4ULL ^ d.size();
	for (size_t i = 0; i + 8 <= d.size() && i < 64; i += 8) {
		uint64_t x;
		memcpy(&x, d.data() + i, 8);
		h = mix64(h, x);
	}
	return h;
}

static std::vector<char> bytes_of(uint64_t h, size_t n)
{
	std::vector<char> d(std::max<size_t>(n, 8), 0);
	memcpy(d.data(), &h, 8);
	return d;
}

void World::later_for(int n, uint64_t dt, std::function<void()> fn)
{
	at(now + dt, [this, n, fn = std::move(fn)]() mutable {
		Node &nd = nodes[n];
		if (nd.power == Power::off)
			return;
		if (nd.power == Power::stopped)
			nd.on_resume.push_back(std::move(fn));
		else
			fn();
	});
}

void World::NodeIo::compute(Job &&j)
{
	Fake::Task t{ Fake::Task::compute, std::move(j), 0 };
	w.nodes[id].fake.q.push_back(std::move(t));
	w.run_next(id);
}

void World::NodeIo::replay(uint32_t seq, int32_t pos, int T, std::vector<char> &&packed)
{
	Fake::Task t{ Fake::Task::replay, Job{}, 0 };
	t.job.seq = seq;
	t.job.pos = pos;
	t.job.T = T;
	t.job.hidden = std::move(packed);
	w.nodes[id].fake.q.push_back(std::move(t));
	w.run_next(id);
}

void World::NodeIo::finish(uint32_t seq, uint64_t round, int32_t end_pos)
{
	Fake::Task t{ Fake::Task::finish, Job{}, round };
	t.job.seq = seq;
	t.job.pos = end_pos;
	w.nodes[id].fake.q.push_back(std::move(t));
	w.run_next(id);
}

void World::NodeIo::forget(uint32_t seq)
{
	Fake::Task t{ Fake::Task::forget, Job{}, 0 };
	t.job.seq = seq;
	w.nodes[id].fake.q.push_back(std::move(t));
	w.run_next(id);
}

void World::NodeIo::load(int seat)
{
	w.later_for(id, (uint64_t)(w.fc.load_ms * 1e6), [this, seat] {
		Node &nd = w.nodes[id];
		nd.fake.states.clear();
		nd.core->loaded(w.now, seat);
	});
}

// the copy succeeds if its source is still there and reachable when it ends
void World::NodeIo::fetch(int seat, int from)
{
	w.later_for(id, (uint64_t)((w.fc.netcopy_ms + w.fc.load_ms) * 1e6), [this, seat, from] {
		Node &nd = w.nodes[id];
		nd.fake.states.clear();
		const bool ok = w.reachable(id, from) && w.nodes[from].power == Power::up;
		nd.core->loaded(w.now, seat, ok);
	});
}

// in order with the steps: the state after the jobs before it
void World::NodeIo::snapshot(uint32_t seq)
{
	Fake::Task t{ Fake::Task::snapshot, Job{}, 0 };
	t.job.seq = seq;
	w.nodes[id].fake.q.push_back(std::move(t));
	w.run_next(id);
}

void World::NodeIo::restore(uint32_t seq, int32_t n_past, std::vector<char> &&blob)
{
	Fake::Task t{ Fake::Task::restore, Job{}, 0 };
	t.job.seq = seq;
	t.job.pos = n_past;
	t.job.hidden = std::move(blob);
	w.nodes[id].fake.q.push_back(std::move(t));
	w.run_next(id);
}

void World::NodeIo::abort(uint32_t seq)
{
	Fake &f = w.nodes[id].fake;
	if (!f.running || f.job.seq != seq || f.aborted)
		return;
	f.aborted = true;
	if (f.waiting) {		// leave now
		f.waiting = false;
		const uint64_t g = f.gen;
		w.later_for(id, 0, [this, g] { w.segment(id, g); });
	}
}

void World::NodeIo::sum_in(uint32_t seq, uint64_t round, int32_t pos, uint32_t sync,
			   std::vector<std::vector<char>> &&parts)
{
	Fake &f = w.nodes[id].fake;
	if (!f.running || !f.waiting || f.job.seq != seq || f.job.round != round || f.job.pos != pos ||
	    (int)sync != f.seg - 1)
		return;
	uint64_t s = 0;
	for (const auto &p : parts)	// in rank order
		s = mix64(s, digest_of(p));
	f.digest = mix64(f.digest, s);
	f.waiting = false;
	const uint64_t g = f.gen;
	const uint64_t dt = (uint64_t)(w.fc.step_ms * 1e6 / (w.fc.syncs + 1) * (f.job.T == 1 ? 1 : 1 + 0.05 * f.job.T));
	w.later_for(id, dt, [this, g] { w.segment(id, g); });
}

// the next task, if none runs
void World::run_next(int n)
{
	Node &nd = nodes[n];
	Fake &f = nd.fake;
	while (!f.running && !f.q.empty()) {
		Fake::Task t = std::move(f.q.front());
		f.q.pop_front();
		const uint32_t seq = t.job.seq;
		switch (t.kind) {
		case Fake::Task::replay: {	// the copy's state follows: the hash after the tokens
			Fake::St &st = f.states[seq];
			uint64_t h;
			memcpy(&h, t.job.hidden.data() + (size_t)t.job.T * sizeof(int32_t), 8);
			if (st.n_past != t.job.pos)
				log("drill: WRONG: node " + std::to_string(n) + " replays sequence " + std::to_string(seq) +
				    " at " + std::to_string(t.job.pos) + ", its state at " + std::to_string(st.n_past));
			st.hash = h;
			st.n_past = t.job.pos + t.job.T;
			continue;
		}
		case Fake::Task::finish: {
			auto it = f.states.find(seq);
			const Core &c = *nd.core;
			if (it != f.states.end()) {
				endings[{ seq, t.round }].push_back(Ending{ n, c.seat, it->second.n_past, t.job.pos, it->second.hash });
				char buf[160];
				snprintf(buf, sizeof(buf), "node %d: seat %d: sequence %u round %llu ends at %d, state %016llx", n,
					 c.seat, seq, (unsigned long long)t.round, it->second.n_past,
					 (unsigned long long)it->second.hash);
				log(buf);
				f.states.erase(it);
			}
			continue;
		}
		case Fake::Task::forget:
			f.states.erase(seq);
			continue;
		case Fake::Task::snapshot: {	// the state's hash and position, given back a little later
			const Fake::St st = f.states[seq];
			std::vector<char> blob(8);
			memcpy(blob.data(), &st.hash, 8);
			const int32_t at = st.n_past;
			later_for(n, (uint64_t)(fc.snapshot_ms * 1e6), [this, n, seq, at, blob]() mutable {
				nodes[n].core->snapshot_ready(now, seq, at, std::move(blob));
			});
			continue;
		}
		case Fake::Task::restore: {
			Fake::St &st = f.states[seq];
			if (t.job.hidden.size() >= 8)
				memcpy(&st.hash, t.job.hidden.data(), 8);
			st.n_past = t.job.pos;
			continue;
		}
		case Fake::Task::compute:
			break;
		}
		// a step: syncs + 1 pieces of compute; a head-only seat (a pipeline's) has no syncs
		f.running = true;
		f.aborted = f.waiting = false;
		f.job = std::move(t.job);
		f.seg = 0;
		Fake::St &st = f.states[seq];
		if (!f.job.head_only && st.n_past != f.job.pos)
			log("drill: WRONG: node " + std::to_string(n) + " computes sequence " + std::to_string(seq) + " at " +
			    std::to_string(f.job.pos) + ", its state at " + std::to_string(st.n_past));
		uint64_t d = mix64(st.hash, (uint64_t)f.job.pos);
		for (int32_t tok : f.job.tokens)
			d = mix64(d, (uint64_t)(uint32_t)tok);
		f.digest = mix64(d, digest_of(f.job.hidden));
		const uint64_t g = ++f.gen;
		const uint64_t dt = (uint64_t)(fc.step_ms * 1e6 / (fc.syncs + 1) * (f.job.T == 1 ? 1 : 1 + 0.05 * f.job.T));
		later_for(n, dt, [this, n, g] { segment(n, g); });
	}
}

// a piece of the step done: the next sync, or the step's end
void World::segment(int n, uint64_t g)
{
	Node &nd = nodes[n];
	Fake &f = nd.fake;
	if (!f.running || f.gen != g || f.waiting)
		return;
	const Layout &L = lay;
	const int q = nd.core->seat;
	const bool split = L.P > 1 && !f.job.head_only;
	if (f.aborted || q < 0) {
		f.running = false;
		f.gen++;
		Done d;
		d.left = true;
		nd.core->done(now, std::move(d));
		run_next(n);
		return;
	}
	if (split && f.seg < fc.syncs) {	// this node's part: what any member of the seat would give
		const uint64_t p = mix64(mix64(f.digest, (uint64_t)f.seg), (uint64_t)(q % L.P));
		f.seg++;
		f.waiting = true;
		nd.core->part_out(now, f.job.seq, f.job.round, f.job.pos, (uint32_t)(f.seg - 1),
				  bytes_of(p, fc.part_bytes * f.job.T));
		return;
	}
	Fake::St &st = f.states[f.job.seq];	// the step's end
	Done d;
	const Links &k = L.links[q];
	if (!f.job.head_only) {
		st.hash = mix64(st.hash, f.digest);
		st.n_past = f.job.pos + f.job.T;
	}
	if (k.head && f.job.final) {		// its best token of its rows, and its logit
		const uint64_t h = mix64(mix64(f.digest, 0x7031), (uint64_t)(q % L.P));
		const int chunk = fc.vocab / std::max(1, k.n_heads);
		d.has_token = true;
		d.token = (int32_t)(h % (uint64_t)chunk) + (q % L.P) * chunk;
		d.logit = (float)((h >> 40) & 0xffff) / 65536.0f;
	} else
		d.hidden = bytes_of(mix64(f.digest, 0x41dd), fc.hidden_bytes * f.job.T);
	if (f.job.pack) {			// for the copies: the tokens, then the state's hash
		d.packed.resize((size_t)f.job.T * sizeof(int32_t) + 8);
		memcpy(d.packed.data(), f.job.tokens.data(), (size_t)f.job.T * sizeof(int32_t));
		memcpy(d.packed.data() + (size_t)f.job.T * sizeof(int32_t), &st.hash, 8);
	}
	f.running = false;
	f.gen++;
	nd.core->done(now, std::move(d));
	run_next(n);
}
