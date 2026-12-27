#include "simulator/oracle/pace.h"

#include <algorithm>
#include <format>

#include "protocol/serving/log.h"

using namespace protocol;

namespace simulator {

const char *name_of(Part p)
{
	constexpr const char *names[parts] = { "found", "pulled", "loaded", "caught-up", "stepped", "walked", "refilled", "core-walk", "core-recovery" };
	return names[(size_t)p];
}

std::vector<int> Rates::Step::paced_by(const std::vector<std::set<int>> &kinds) const
{
	std::vector<int> out;
	const size_t P = kinds.size() / stages.size();
	for (size_t g = 0; g < stages.size(); g++) {
		const auto faster = [&](int a, int b) { return stages[g].compute_s[(size_t)a] < stages[g].compute_s[(size_t)b]; };
		int last = -1;
		for (size_t q = g * P; q < (g + 1) * P; q++)
			if (!kinds[q].empty())
				if (const int first = *std::min_element(kinds[q].begin(), kinds[q].end(), faster); last < 0 || faster(last, first))
					last = first;
		out.push_back(std::max(last, 0));
	}
	return out;
}

double Rates::Step::through_s(const std::vector<int> &paced) const
{
	double compute = 0, wait = ask_s;
	for (int k : paced)
		compute = std::max(compute, head_s[(size_t)k]);
	for (size_t g = 0; g < stages.size(); g++)
		compute += stages[g].compute_s[(size_t)paced[g]], wait += stages[g].wait_s;
	return compute + wait;
}

size_t Rates::Step::slowest(const std::vector<int> &paced) const
{
	size_t most = 0;
	for (size_t g = 1; g < stages.size(); g++)
		if (caught_up_s(g, paced) > caught_up_s(most, paced))
			most = g;
	return most;
}

double Rates::Step::log_most_s() const
{
	return std::max_element(stages.begin(), stages.end(), [](const Stage &a, const Stage &b) { return a.log_s < b.log_s; })->log_s;
}

double Rates::Step::up_most_s() const
{
	return std::max_element(stages.begin(), stages.end(), [](const Stage &a, const Stage &b) { return a.up_s < b.up_s; })->up_s;
}

void Pace::add(Part p, int node, int shard, uint32_t request, double took_s, double due_s)
{
	if (due_s > 0)
		took.push_back(Took{ p, node, shard, request, now_s(), took_s, due_s });
}

std::string Pace::said(const Took &t)
{
	const std::string who = t.node < 0 ? std::string() : t.shard < 0 ? std::format("node {}, on no shard, ", t.node) : std::format("node {}, on shard {}, ", t.node, t.shard);
	if (t.part == Part::core_walk || t.part == Part::core_recovery)
		return std::format("{}had its core at the protocol's and its kernel's work {:.1f}% of {:.0f} s {}, {:.0f}% at the most ({})", who, 100 * t.times(),
				   t.due_s, t.part == Part::core_walk ? "in which a request went on" : "in which one recovered", 100 * most[(size_t)t.part], name_of(t.part));
	constexpr const char *what[] = { "was sent there", "pulled its weights", "loaded them", "caught up last", "went a step on", "went on", "took its storage's shards in again" };
	return std::format("at {:.3f} {}{}{} in {:.1f} s, to take {:.1f} s: {:.2f} times, {:.2f} at the most ({})", t.at_s,
			   t.request ? std::format("request {}: ", t.request) : "", who, what[(size_t)t.part], t.took_s, t.due_s, t.times(), most[(size_t)t.part],
			   name_of(t.part));
}

std::vector<std::string> Pace::slow() const
{
	std::vector<std::string> out;
	auto judge = [&](const Took &t, const char *still) {
		if (t.due_s > 0 && t.times() > most[(size_t)t.part])
			out.push_back(said(t) + still);
	};
	for (const Took &t : took)
		judge(t, "");
	for (const auto &[q, g] : gaps)
		if (const double gone = (sim.env.queue.now - g.since) / 1e9, due_s = (g.until - g.since) / 1e9; gone > most[(size_t)Part::found] * due_s)
			out.push_back(std::format("at {:.3f} shard {} has had no node for {:.1f} s, one was to come in {:.1f} s: {:.2f} times, {:.2f} at the most "
						  "(found)", now_s(), q, gone, due_s, gone / due_s, most[(size_t)Part::found]));
	for (const auto &[n, r] : refills)
		if (r.left <= 0)
			judge(Took{ Part::refilled, n, truth.serves(n), 0, now_s(), (sim.env.queue.now - r.since) / 1e9, due(r) }, ", and lacks some still");
	for (const Pull &p : pulls)
		if (p.timed && p.left <= 0)
			judge(Took{ Part::pulled, p.node, p.shard, 0, now_s(), p.took_s, due(p) }, ", and has not all");
	for (const auto &[k, a] : again)	// (after its last step a request goes no step on)
		if (a.doing != Again::Doing::waits && a.to + 1 < sim.env.refs.at(k).steps.L())
			judge(Took{ a.doing == Again::Doing::steps ? Part::stepped : Part::caught_up, -1, -1, k, now_s(), (sim.env.queue.now - a.since) / 1e9, a.due_s },
			      ", and has not yet");
	return out;
}

// ---- a shard with no node

uint64_t Pace::to_come(uint64_t failed) const
{
	return failed + s_ns(rates.timeout_s + 2 * rates.told_s + rates.answer_s);
}

void Pace::left(int shard, uint64_t t)
{
	for (const SimulatedNode &n : sim.nodes)
		if (sim.running(n.machine.id) && truth.serves(n.machine.id) == shard)
			return;
	gaps.try_emplace(shard, Gap{ t, to_come(t) });
}

// ---- the weights

// h's storage has what p pulls
bool Pace::gives(int h, const Pull &p) const
{
	const SimulatedNode &nd = sim.nodes[(size_t)h];
	return h != p.node && sim.running(h) && nd.store.shards.count(p.shard);
}

// what waits for the shard waits for p: of the other nodes on it none's storage has it, nor is it a lower one's to pull
bool Pace::first(const Pull &p) const
{
	return std::none_of(sim.nodes.begin(), sim.nodes.end(), [&](const SimulatedNode &nd) {
		const int x = nd.machine.id;
		return x != p.node && sim.running(x) && truth.serves(x) == p.shard && (x < p.node || nd.store.shards.count(p.shard));
	});
}

void Pace::carry()
{
	const uint64_t now = sim.env.queue.now;
	const double dt = (now - carried) / 1e9;
	carried = now;
	if (dt <= 0)
		return;
	for (Pull &p : pulls)
		p.first = first(p);
	std::map<int, double> gives_each, refills_each;	// by node that is asked: the bytes it gives each of those that pull a first copy of it; or, none, each that refills of it
	for (const SimulatedNode &nd : sim.nodes) {
		const int h = nd.machine.id;
		double &before = ahead[h];
		double free = std::max(0.0, rates.up * dt - before);
		before = std::max(0.0, before - rates.up * dt);
		const auto asked = std::count_if(pulls.begin(), pulls.end(), [&](const Pull &p) { return p.first && p.left > 0 && gives(h, p); });
		const auto refilled = asked ? 0 : std::count_if(refills.begin(), refills.end(), [&](const auto &r) { return r.second.left > 0 && refills_of(h, r.first); });
		if (!asked && !refilled)
			continue;
		if (const double reads = storage(h).rate; reads > 0) {	// (beside a load, three ranges are read for others, and each has its turn)
			const bool loads = nd.compute.loading && nd.store.shards.count(nd.compute.shard);
			free = std::min(free, reads * dt * (loads ? 3.0 / 4 : 1));
			if (loads)
				at[h].lent_s += free / reads;
		}
		free /= (double)(asked ? asked : refilled);
		// (each asks it for two ranges at once: while the last pieces of one are asked for again the other leaves)
		const double leaves = free > 0 ? dt * rates.range_bytes / free : 0;	// a range's time
		(asked ? gives_each : refills_each)[h] = free > 0 ? dt * rates.range_bytes / std::max(leaves, (leaves + rates.range_again_s) / 2) : 0;
	}
	const int at_once = std::max(2, (int)(rates.down / rates.up));	// (Link::givers_at_once)
	for (auto &[n, r] : refills) {
		std::vector<double> each;
		for (const auto &[h, b] : refills_each)
			if (refills_of(h, n))
				each.push_back(b);
		bool any = false;	// (one that holds what it lacks, given to others first, takes the time too)
		for (const SimulatedNode &nd : sim.nodes)
			any = any || refills_of(nd.machine.id, n);
		const int q = truth.on_shard(n);	// (it catches a request up: these wait, as the protocol has them)
		const bool behind = q >= 0 && std::any_of(going.begin(), going.end(), [&](uint32_t k) { return truth.step(n, k) + 1 < truth.made(k, world, false); });
		if (!any || r.left <= 0 || behind)
			continue;
		std::sort(each.rbegin(), each.rend());
		double come = 0;
		for (size_t i = 0; i < each.size() && (int)i < at_once; i++)
			come += each[i];
		come = std::min(come, rates.down * dt);
		if (const double writes = storage(n).rate; writes > 0)
			come = std::min(come, writes * dt);
		r.due_s += come >= r.left ? dt * r.left / come : dt;
		r.left = std::max(0.0, r.left - come);
	}
	for (Pull &p : pulls) {
		if (!p.first)
			continue;
		double come = 0;
		bool any = false;
		for (const SimulatedNode &nd : sim.nodes)
			if (gives(nd.machine.id, p)) {
				any = true;
				if (const auto it = gives_each.find(nd.machine.id); it != gives_each.end())
					come += it->second;
			}
		if (!any)
			continue;	// (nobody could give it: no time of the pull's)
		come = std::min(come, rates.down * dt);
		if (const double writes = storage(p.node).rate; writes > 0)
			come = std::min(come, writes * dt);
		p.took_s += dt;
		if (p.left <= 0)
			continue;
		p.due_s += come >= p.left ? dt * p.left / come : dt;
		p.left = std::max(0.0, p.left - come);
	}
}

// (one that had them sooner than they can come, for some were there: at the rate they came at until then)
double Pace::due(const Pull &p) const
{
	const double came = rates.shard_bytes - p.left;
	return came > 0 ? p.due_s * rates.shard_bytes / came + rates.answer_s : 0;
}

void Pace::sent(int from, size_t bytes)
{
	ahead[from] += (double)bytes;
}

// ---- a storage emptied

bool Pace::refills_of(int h, int n) const
{
	if (h == n || !sim.running(h))
		return false;
	const SimulatedNode &nd = sim.nodes[(size_t)n], &by = sim.nodes[(size_t)h];
	for (int q : sim.env.layout.stores[(size_t)n])
		if (!nd.store.shards.count(q) && by.store.shards.count(q))
			return true;
	for (int g : sim.env.layout.tables_held(n))
		if (!nd.store.tables.count(g) && by.store.tables.count(g))
			return true;
	return false;
}

// (as a pull's: one done sooner than its bytes could come, at the rate they came at)
double Pace::due(const Refill &r) const
{
	const double came = r.bytes - r.left;
	return came > 0 ? r.due_s * r.bytes / came + rates.answer_s : 0;
}

// A storage that lacks some of the layout's shards or tables is timed from when it is seen to, while the world is to be asked
// anything, until it has them all; anew after its node fails or is stopped
void Pace::refill_looked(int n)
{
	const SimulatedNode &nd = sim.nodes[(size_t)n];
	const std::set<int> &want = sim.env.layout.stores[(size_t)n], tables = sim.env.layout.tables_held(n);
	const auto lacks = std::count_if(want.begin(), want.end(), [&](int q) { return !nd.store.shards.count(q); });
	const auto lacks_tables = std::count_if(tables.begin(), tables.end(), [&](int g) { return !nd.store.tables.count(g); });
	auto it = refills.find(n);
	if (it != refills.end() && (it->second.life != nd.machine.life || !sim.running(n))) {
		refills.erase(it);
		it = refills.end();
	}
	if (it == refills.end()) {
		if ((lacks || lacks_tables) && sim.running(n) && !world.empty()) {
			carry();
			const double bytes = (double)lacks * rates.shard_bytes + (double)lacks_tables * rates.table_bytes;
			refills.emplace(n, Refill{ nd.machine.life, sim.env.queue.now, bytes, bytes, 0 });
		}
		return;
	}
	if (!lacks && !lacks_tables) {
		carry();
		add(Part::refilled, n, truth.serves(n), 0, (sim.env.queue.now - it->second.since) / 1e9, due(it->second));
		refills.erase(it);
	}
}

// ---- a node

void Pace::look(int n)
{
	const SimulatedNode &nd = sim.nodes[(size_t)n];
	const uint64_t now = sim.env.queue.now;
	const int q = truth.serves(n);
	At &a = at[n];
	const auto over = [&] { std::erase_if(pulls, [&](const Pull &p) { return p.node == n; }); };
	if (a.life != nd.machine.life || a.shard != q) {
		const At was = a;
		const bool moved = was.life == nd.machine.life && !was.gone, anew = was.life != nd.machine.life && nd.machine.life > 1;
		a = At{ nd.machine.life, now, q };
		if (!moved)	// it runs again: it may be the one to go, and takes no node as gone before it has listened a timeout
			for (auto &[shard, g] : gaps)
				g.until = std::max(g.until, to_come(now));
		carry();
		over();
		if (const auto g = gaps.find(q); g != gaps.end()) {
			if (moved)
				add(Part::found, n, q, 0, (now - g->second.since) / 1e9, (g->second.until - g->second.since) / 1e9);
			gaps.erase(g);
		}
		if (moved && was.shard >= 0 && !world.empty())
			left(was.shard, now);
		// (the run's first loads take no time; nor does one that comes back to the shard it still has loaded)
		if (q >= 0 && (moved || anew) && truth.on_shard(n) != q) {
			const bool timed = !world.empty();
			if (!nd.store.shards.count(q)) {
				a.doing = Doing::pulls;
				pulls.push_back(Pull{ .node = n, .shard = q, .left = rates.shard_bytes, .timed = timed });
			} else if (timed)
				a.doing = Doing::loads;
		}
	}
	if (a.doing == Doing::pulls && nd.store.shards.count(q)) {
		carry();
		for (const Pull &p : pulls)
			if (p.node == n && p.timed)
				add(Part::pulled, n, q, 0, p.took_s, due(p));
		over();
		a.doing = Doing::loads;
		a.since = now;
		a.lent_s = 0;
	}
	if (a.doing == Doing::loads && truth.on_shard(n) == q) {
		carry();
		const double load_s = storage(n).load_s;
		add(Part::loaded, n, q, 0, (now - a.since) / 1e9, load_s > 0 ? load_s + a.lent_s : 0);
		a.doing = Doing::nothing;
	}
	refill_looked(n);
}

// ---- a request

std::vector<int32_t> Pace::farthest(uint32_t request) const
{
	std::vector<int32_t> to((size_t)sim.env.layout.S, NONE);
	for (const SimulatedNode &nd : sim.nodes)
		if (const int q = truth.on_shard(nd.machine.id); q >= 0)
			to[(size_t)q] = std::max(to[(size_t)q], truth.step(nd.machine.id, request));
	return to;
}

bool Pace::chunk(uint32_t request, int32_t i) const
{
	const RequestSteps &steps = sim.env.refs.at(request).steps;
	return steps.T(std::clamp(i, 0, steps.L() - 1)) > 1;
}

// How many times a node gives each of its values in a step, where the nodes that compute are spread most unevenly: those
// of a shard give theirs to every node of each other shard of their stage and of the next's, shared among them: on each
// stage, of the shard whose nodes give the most, as many times as where every shard has as many nodes (1 at the least)
std::vector<double> Pace::times_given() const
{
	const Layout &l = sim.env.layout;
	std::vector<int> on((size_t)l.S);
	for (const SimulatedNode &nd : sim.nodes)
		if (const int q = truth.on_shard(nd.machine.id); q >= 0)
			on[(size_t)q]++;
	std::vector<double> most((size_t)l.G, 1.0);
	for (int q = 0; q < l.S; q++) {
		int shards = 0, nodes = 0;
		for (int to = l.stage(q) * l.P; on[(size_t)q] && to < std::min((l.stage(q) + 2) * l.P, l.S); to++)
			if (to != q)
				shards++, nodes += on[(size_t)to];
		if (shards)
			most[(size_t)l.stage(q)] = std::max(most[(size_t)l.stage(q)], (double)nodes / on[(size_t)q] / shards);
	}
	return most;
}

// A storage reads or writes a piece at a time, and what a step waits for goes before the next: with copies under way at
// it (what some node's storage lacks of the layout's, written there and read of those that have it), a log's write
// waits for a piece, and so does the read of a step's rows, the token's that the step before made, where no other
// storage has the stage's tables (rows)
double Pace::copying_s(bool rows, double log_s) const
{
	const Layout &l = sim.env.layout;
	std::set<int> shards, tables, at;	// what is copied, and the nodes that take it in
	for (const SimulatedNode &nd : sim.nodes) {
		const int n = nd.machine.id;
		if (!sim.running(n))
			continue;
		std::set<int> qs = l.stores[(size_t)n], gs = l.tables_held(n);
		std::erase_if(qs, [&](int q) { return nd.store.shards.count(q); });
		std::erase_if(gs, [&](int g) { return nd.store.tables.count(g); });
		if (!qs.empty() || !gs.empty())
			at.insert(n);
		shards.merge(qs);
		tables.merge(gs);
	}
	if (at.empty())
		return 0;
	const auto free = [&](const SimulatedNode &nd) {	// its storage takes in no copy and gives none
		return !at.count(nd.machine.id) && std::none_of(shards.begin(), shards.end(), [&](int q) { return nd.store.shards.count(q); }) &&
		       std::none_of(tables.begin(), tables.end(), [&](int g) { return nd.store.tables.count(g); });
	};
	const bool wait = rows && std::any_of(l.table_stages.begin(), l.table_stages.end(), [&](int g) {
		return std::none_of(sim.nodes.begin(), sim.nodes.end(), [&](const SimulatedNode &nd) { return sim.running(nd.machine.id) && nd.store.tables.count(g) && free(nd); });
	});
	return rates.piece_s / (wait ? 1 : steps_unwritten_most) + log_s;
}

std::vector<int> Pace::paced() const
{
	std::vector<std::set<int>> kinds((size_t)sim.env.layout.S);
	for (const SimulatedNode &nd : sim.nodes)
		if (const int q = truth.on_shard(nd.machine.id); q >= 0)
			kinds[(size_t)q].insert(sim.env.devices.kind(nd.machine.id));
	return rates.token.paced_by(kinds);
}

// Step i's time, on the slowest stage or through every one, on the nodes there are
double Pace::step_s(uint32_t request, int32_t i, bool through) const
{
	const Rates::Step &s = chunk(request, i) ? rates.chunk : rates.token;
	const std::vector<int> on = paced();
	const std::vector<double> times = times_given();
	double takes = 0, log_s = 0;
	if (through) {	// it waits on each stage for its nodes' giving
		takes = s.through_s(on);
		double more = 0;
		for (size_t g = 0; g < times.size(); g++)
			more += (times[g] - 1) * s.stages[g].up_s;
		takes += more;
		log_s = s.log_most_s();
	} else {	// ... on the stage that gives the most
		const size_t g = s.slowest(on);
		takes = s.caught_up_s(g, on) + (*std::max_element(times.begin(), times.end()) - 1) * s.up_most_s();
		log_s = s.stages[g].log_s;
	}
	return (rates.piece_s + log_s > takes ? std::max(takes, copying_s(through, log_s)) : takes) * (double)std::max<size_t>(1, going.size());
}

// Does every shard have a node that computes? As it comes to, each request that waits for it goes on from what there is
void Pace::compute_looked()
{
	std::set<int> on;
	for (const SimulatedNode &nd : sim.nodes)
		if (const int q = truth.on_shard(nd.machine.id); q >= 0)
			on.insert(q);
	const bool all = (int)on.size() == sim.env.layout.S;
	if (!all)
		for (uint32_t k : going)
			again[k] = Again{};
	computed = all;
	if (!all) {
		for (uint32_t k : going)
			walked(k);
		return;
	}
	for (auto &[k, a] : again)
		if (a.doing == Again::Doing::waits)
			catch_up(k, a);
}

// From the step the farthest behind is at to the last made: a step's time each, on the slowest stage, and one more for
// each stage after the first
void Pace::catch_up(uint32_t request, Again &a)
{
	const std::vector<int32_t> to = farthest(request);
	a.doing = Again::Doing::catches_up;
	a.since = sim.env.queue.now;
	a.to = truth.made(request, world, true);
	a.due_s = 0;
	const int32_t from = std::max(*std::min_element(to.begin(), to.end()), EMPTY);
	for (int32_t i = from + 1; i <= a.to; i++)
		a.due_s += step_s(request, i, false);
	if (a.due_s > 0)
		a.due_s += (rates.stages - 1) * step_s(request, a.to, false);
	else
		steps_on(request, a);
}

// Of the last step made, as the last stage's KV caches and the headers say (a log's value may be put before its step
// ends), and a request with a step still to make. (The shards of a stage end a step one after another: one a step
// behind the last made is at the step under way)
bool Pace::behind(uint32_t request) const
{
	const int32_t made = truth.made(request, world, false);
	if (made + 1 >= sim.env.refs.at(request).steps.L())
		return false;
	const std::vector<int32_t> to = farthest(request);
	return std::max(*std::min_element(to.begin(), to.end()), EMPTY) + 1 < made;
}

void Pace::goes_on(uint32_t request)
{
	if (!computed || again.count(request) || !behind(request))
		return;
	walked(request);
	catch_up(request, again[request]);
}

void Pace::steps_on(uint32_t request, Again &a)
{
	const bool caught_up = a.due_s > 0;
	a = Again{ Again::Doing::steps, sim.env.queue.now, std::max(truth.made(request, world, false), EMPTY), 0 };
	const Rates::Step &step = chunk(request, a.to) ? rates.chunk : rates.token;
	a.due_s = step_s(request, a.to + 1, true) + rates.stages * rates.round_s / 2 +
		  (caught_up ? steps_unwritten_most * step.stages[step.slowest(paced())].log_s : 0);
}

void Pace::on(int n, uint32_t request, Again &a)
{
	const uint64_t now = sim.env.queue.now;
	if (a.doing == Again::Doing::catches_up) {
		const std::vector<int32_t> to = farthest(request);
		if (*std::min_element(to.begin(), to.end()) < a.to)
			return;
		add(Part::caught_up, n, truth.serves(n), request, (now - a.since) / 1e9, a.due_s);
		steps_on(request, a);
	} else if (a.doing == Again::Doing::steps && truth.made(request, world, false) > a.to) {
		add(Part::stepped, n, truth.serves(n), request, (now - a.since) / 1e9, a.due_s);
		again.erase(request);
	}
}

// ---- a request that goes on with nothing lost, and the cores

void Pace::walk(uint32_t request, int32_t made)
{
	Walk &w = walks[request];
	const RequestSteps &steps = sim.env.refs.at(request).steps;
	if (made < 0 || made <= w.to)
		return;
	if (w.from == NONE && steps.T(made) == 1)
		w = Walk{ sim.env.queue.now, 0, made, made, 0 };
	else if (w.from != NONE) {
		w.due_s += (made - w.to) * step_s(request, made, true);
		w.to = made, w.at = sim.env.queue.now;
	}
}

void Pace::walked(uint32_t request)
{
	const auto it = walks.find(request);
	if (it == walks.end())
		return;
	const Walk &w = it->second;
	if (w.to >= w.from + 5)		// (of a few steps the time says little)
		add(Part::walked, -1, -1, request, (w.at - w.since) / 1e9, w.due_s);
	walks.erase(it);
}

void Pace::end()
{
	for (const auto &[k, ref] : sim.env.refs)
		walked(k);
	for (int i = 0; i < 2; i++) {
		int most_of = -1;
		double share = 0;
		for (const auto &[n, c] : cores)
			if (c.s[i] >= 5 && c.took_s[i] / c.s[i] > share)
				share = c.took_s[i] / c.s[i], most_of = n;
		if (most_of >= 0)
			add(i ? Part::core_recovery : Part::core_walk, most_of, truth.serves(most_of), 0, cores[most_of].took_s[i], cores[most_of].s[i]);
	}
}

void Pace::after(int n, bool made)
{
	const At was = at[n];
	look(n);
	const At &is = at[n];
	if (world.empty())
		return;
	if (was.life != is.life || was.shard != is.shard || (was.doing == Doing::loads && is.doing == Doing::nothing))
		compute_looked();
	if (!made)
		return;
	const int q = truth.on_shard(n);
	for (uint32_t k : std::set<uint32_t>(going)) {
		goes_on(k);
		if (const auto it = again.find(k); it != again.end())
			on(n, k, it->second);
		else if (q >= 0 && sim.env.layout.last_stage(q))
			walk(k, truth.made(k, world, false));
	}
}

void Pace::second(const std::vector<int> &nodes, bool feasible, const std::set<uint32_t> &requests)
{
	const uint64_t now = sim.env.queue.now;
	std::set<int> running;
	for (const SimulatedNode &nd : sim.nodes)
		if (sim.running(nd.machine.id))
			running.insert(nd.machine.id);
	carry();
	// the cores over the last second: with something lost, or with nothing; a node's own storage too
	for (const SimulatedNode &nd : sim.nodes) {
		Core &c = cores[nd.machine.id];
		const bool same = c.life == nd.machine.life && running.count(nd.machine.id);
		if (same && !going.empty() && !world.empty()) {
			const OffLayout storage = nd.store.said(sim.env.layout, nd.machine.id);
			const int i = !gaps.empty() || !pulls.empty() || !again.empty() || !computed || storage.lacks || storage.no_tables;
			c.s[i]++;
			c.took_s[i] += (nd.machine.core_charged - c.charged) / 1e9;
		}
		c.life = nd.machine.life;
		c.charged = nd.machine.core_charged;
	}
	if (!feasible || nodes.size() != running.size()) {	// no more is to be asked: what is under way is no recovery's to time
		world.clear();
		gaps.clear();
		std::erase_if(pulls, [&](const Pull &p) { return !running.count(p.node); });
		for (Pull &p : pulls)
			p.timed = false;
		again.clear();
		walks.clear();
		refills.clear();
		for (auto &[n, a] : at)
			if (a.doing == Doing::loads)
				a.doing = Doing::nothing;
		up = running;
		return;
	}
	const bool first = world.empty();
	world = nodes;
	for (uint32_t k : going)
		if (!requests.count(k))
			walked(k);
	going = requests;
	std::erase_if(again, [&](const auto &a) { return !going.count(a.first); });
	// the nodes that failed or were stopped since the last second, at the time they were
	uint64_t failed = 0;
	std::map<int, uint64_t> lost;	// by shard: when the last of them left it
	for (int n : up)
		if (!running.count(n)) {
			const uint64_t t = std::max(sim.deaths_at[(size_t)n], sim.stopped_at[(size_t)n]);
			failed = std::max(failed, t);
			At &a = at[n];
			if (a.shard >= 0)
				lost[a.shard] = std::max(lost[a.shard], t);
			std::erase_if(pulls, [&](const Pull &p) { return p.node == n; });
			refills.erase(n);
			a = At{ a.life, now, -1, Doing::nothing, true };
		}
	up = running;
	if (failed && !first)
		for (auto &[q, g] : gaps)
			g.until = std::max(g.until, to_come(failed));
	if (failed)		// (the walks go on from the next step made: the steps wait for a node to be missed)
		for (uint32_t k : going)
			walked(k);
	if (!first)
		for (const auto &[q, t] : lost)
			left(q, t);
	std::erase_if(gaps, [&](const auto &g) {	// (one stopped that goes on fills its shard itself)
		return std::any_of(running.begin(), running.end(), [&](int n) { return truth.serves(n) == g.first; });
	});
	if (!lost.empty() || first || !computed)
		compute_looked();
	for (uint32_t k : going)
		goes_on(k);
	for (int n : running)
		refill_looked(n);
}

}	// namespace simulator
