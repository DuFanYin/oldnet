// The oracle (oracle.h): as the run goes, what each node says and each that leaves its shard, and every second how far
// each request is; at its end, the checks, and where a run that did not finish waits.
#include "simulator/oracle/oracle.h"

#include <algorithm>
#include <format>
#include <utility>

#include "protocol/base/graph.h"

using namespace protocol;

namespace simulator {

namespace {

// node k's lane l is told of request `request` (its number in the run)
bool lane_of(const Node &k, int l, uint32_t request)
{
	return k.told(l).admission.epoch != 0 && (uint32_t)(k.told(l).request().requester - k.layout.N) + 1 == request;
}

}	// namespace

void Oracle::after(int n, const NodeSays &before)
{
	const SimulatedNode &nd = sim.nodes[(size_t)n];
	const Node &k = *nd.machine.node;
	const Self &self = k.self();
	if (nd.compute.kv_caches.size() > (size_t)k.lanes())
		wrong.push_back(std::format("at {:.3f} node {}: {} KV caches on its compute side", sim.env.queue.now / 1e9, n, nd.compute.kv_caches.size()));
	const bool again = std::exchange(process[n], nd.machine.incarnation) != nd.machine.incarnation;	// a process started again
	const bool lost_log = std::exchange(logs_lost[n], nd.store.logs_lost) != nd.store.logs_lost;
	for (int l = 0; l < k.lanes() && (size_t)l < before.told.size(); l++) {
		const Told &t = k.told(l), &t0 = before.told[(size_t)l];
		const LaneRecord &r = k.record(l), &r0 = before.rec[(size_t)l];
		if (t.done)
			told_over[{ n, sim.env.request_no(t.request()) }] = nd.machine.incarnation;
		if (!again && t.live() && t0.live() && t.admission == t0.admission && r0.cache >= 0 && r.cache < r0.cache) {
			taken_back++;
			if (self.shard == before.self.shard && self.role == before.self.role)
				taken_back_for_others.push_back(std::format("at {:.3f} node {} (shard {}, request {}) gave up its KV cache of step {} for step {}, and it neither failed nor moved",
									    sim.env.queue.now / 1e9, n, self.shard, sim.env.request_no(t.request()), r0.cache, r.cache));
		}
		if (r.step != NONE && r.step != r0.step && self.shard >= 0 && !self.role && t.live())
			replayed += begun_of_log(n, l);
		if (t.admission < t0.admission)
			wrong.push_back(std::format("at {:.3f} node {}: lane {} went back from epoch {} to {}", sim.env.queue.now / 1e9, n, l,
						    t0.admission.epoch, t.admission.epoch));
		// (of the steps its record says its log is put through and it made, those it came past since the last time; all of
		// them when it may be of another log or KV cache, or when its storage lost values of its logs since)
		if (lost_log || !(r == r0) || t.admission != t0.admission)
			says_true(n, l, !lost_log && t.admission == t0.admission && self.shard == before.self.shard ? r0 : LaneRecord{});
		if (r.cache > r0.cache && t.live() && sim.env.layout.last_stage(self.shard))
			if (const uint32_t request = sim.env.request_no(t.request()); r.cache == sim.env.refs.at(request).steps.L() - 1)
				made.emplace(request, sim.env.queue.now);
	}
	// a node left its shard, by its own move (one started again is at home by a fault, with no word)
	if (!again && !before.self.role && before.self.shard >= 0 && (self.role || self.shard != before.self.shard))
		left(n, before.self.shard);
}

// The step node n's lane computes takes nothing of another that its log of its stage does not hold: of what the step
// begins with, its rows and the sums it waits at, those the stage's log is to hold (logged) are all there, and there
// is one such at least
bool Oracle::begun_of_log(int n, int lane) const
{
	const SimulatedNode &nd = sim.nodes[(size_t)n];
	const Node &k = *nd.machine.node;
	const Told &t = k.told(lane);
	const int32_t q = k.self().shard;
	const Layout &layout = sim.env.layout;
	const Log *log = k.log(LogId{ t.request(), layout.stage(q) });
	if (!log)
		return false;
	const Recipe rc = graph.recipe(t.request(), sim.env.refs.at(sim.env.request_no(t.request())).steps, q, n, nd.as_loaded(), k.record(lane).step);
	std::vector<Name> takes;
	for (const std::optional<Name> &v : { rc.input, rc.rows })
		if (v)
			takes.push_back(*v);
	for (const Round &a : rc.rounds)
		takes.push_back(a.sum);
	std::erase_if(takes, [&](const Name &v) { return !logged(layout, q, v); });
	return !takes.empty() && std::all_of(takes.begin(), takes.end(), [&](const Name &v) { return log->has(v); });
}

// Node n left shard `from`, by its own move. With a node up on the shard still, nothing is asked. Else the words it went
// by are followed, as they are at this moment: n went on the word of a node (Node::spared_by) that said it was on the
// shard; that node, the same process and up, is not on it, so it left it too, on another's word; and so on. A node of
// them that is not up, or is a process after the one that gave its word, failed after it: the fault that excuses the
// move. The words that end at no such node (none to go on, a node that never left, or words that come back to a node)
// emptied the shard with no fault of theirs
void Oracle::left(int n, int from)
{
	const SimulatedNode &nd = sim.nodes[(size_t)n];
	const Node &k = *nd.machine.node;
	Leave mine{ k.spared_by(), Life{}, nd.machine.incarnation };
	if (const auto e = k.evidence().seen.find(mine.on); e != k.evidence().seen.end())
		mine.word = e->second.stamp.life;
	leaves[{ n, from }] = mine;
	for (const SimulatedNode &o : sim.nodes)
		if (o.machine.id != n && o.machine.node && o.machine.incarnation > 0 && o.machine.power == Power::up && !o.machine.node->role() &&
		    o.machine.node->shard() == from)
			return;
	const Leave *l = &mine;
	for (int i = 0; i < sim.env.layout.N && l && l->on >= 0; i++) {
		const Machine &m = sim.nodes[(size_t)l->on].machine;
		if (m.power != Power::up || !m.node || m.node->evidence().life.draw != l->word.draw)
			return;
		const auto it = leaves.find({ l->on, from });
		l = it != leaves.end() && it->second.incarnation == m.incarnation ? &it->second : nullptr;
	}
	emptied.push_back(Emptied{ sim.env.queue.now, n, from, mine.on });
}

// Node n says it holds v, of its lane's request (Graph::holds, which every node and the coordinator go by), and has it
// neither in its memory nor in a log of the request in its storage, of whatever stage (written or not): what it gives
// (Node::asked_of)
void Oracle::said_held(int n, int lane, const Name &v)
{
	const SimulatedNode &nd = sim.nodes[(size_t)n];
	const Node &k = *nd.machine.node;
	const Told &t = k.told(lane);
	const Self &self = k.self();
	const auto logs = [&] {
		for (int g = 0; g < sim.env.layout.G; g++)
			if (nd.store.log_value(LogId{ t.request(), g }, v, true))
				return true;
		return false;
	};
	if (graph.holds(self, k.record(lane), t, v) && !k.has(lane, v) && !logs())
		untrue.push_back(std::format("at {:.3f} node {} (shard {}, request {}) says it has {}, and has not", sim.env.queue.now / 1e9, n, self.shard,
					     sim.env.request_no(t.request()), v.str()));
}

// ... and its storage has each value of its stage's log of the steps from..to (its shard's parts of the handoff, or the
// others), of those through the step its record says they are put to (LaneRecord::log_to), whatever its memory has:
// written, or being written
void Oracle::log_true(int n, int lane, bool parts, int32_t from, int32_t to)
{
	const Node &k = *sim.nodes[(size_t)n].machine.node;
	const Told &t = k.told(lane);
	const Self &self = k.self();
	if (!t.live() || self.shard < 0 || untrue.size() > 20)
		return;
	const RequestSteps &steps = sim.env.refs.at(sim.env.request_no(t.request())).steps;
	const LogTo &said = k.record(lane).log_to;
	to = std::min({ to, parts ? said.parts : said.shared, steps.L() - 1 });
	for (int32_t i = std::max(from, 0); i <= to; i++)
		for (const Name &v : logged_of(sim.env.layout, self.shard, graph.recipe(t.request(), steps, self.shard, n, self.storage, i)))
			if ((v.kind == Kind::part) == parts && !sim.nodes[(size_t)n].store.log_value(LogId{ t.request(), sim.env.layout.stage(self.shard) }, v, true))
				untrue.push_back(std::format("at {:.3f} node {} (shard {}, request {}) says it has {} in its log, and has not", sim.env.queue.now / 1e9, n,
							     self.shard, sim.env.request_no(t.request()), v.str()));
}

// Does node n have what its record says? Of the values of the steps it says it made, with the KV cache it has and with
// those it let go of, and of the step it computes (what its stage hands on and its part of the head's all-reduce too),
// those there are, the tokens, the request, the checkpoints its storage has written; and its stage's log. Of the steps
// made and logged, those past what its record said when this was last looked at (seen; none: a record of nothing): those
// before were looked at as its record came past them, and are again when its storage loses some (after)
void Oracle::says_true(int n, int lane, const LaneRecord &seen)
{
	const SimulatedNode &nd = sim.nodes[(size_t)n];
	const Node &k = *nd.machine.node;
	const LaneRecord &r = k.record(lane);
	const Told &t = k.told(lane);
	const Self &self = k.self();
	if (!t.live() || untrue.size() > 20)
		return;
	const RequestId &id = t.request();
	auto check = [&](const Name &v) { said_held(n, lane, v); };
	check(request_name(id));
	const int32_t first = sim.env.refs.at(sim.env.request_no(id)).steps.M() - 1;	// the prompt's steps before give none
	if (r.tokens > first)
		check(token_name(id, r.tokens - 1));
	for (const auto &[q, c] : r.stored)
		if (!nd.store.flash.count(CheckpointId{ lane, t.admission, q, c }))
			untrue.push_back(std::format("at {:.3f} node {} says its storage has shard {}'s checkpoint after step {}, and it has not", sim.env.queue.now / 1e9, n, q, c));
	if (self.shard < 0)
		return;
	const RequestSteps &steps = sim.env.refs.at(sim.env.request_no(id)).steps;
	log_true(n, lane, false, seen.log_to.shared + 1, r.log_to.shared);
	log_true(n, lane, true, seen.log_to.parts + 1, r.log_to.parts);
	// what it says of its stage's log says nothing of another stage's: the values of that step there, on the shard of its rank
	const Layout &layout = sim.env.layout;
	if (const int32_t to = r.log_to.shared; to >= 0 && to < steps.L())
		for (int g = 0; g < layout.G; g++)
			if (const int32_t q = g * layout.P + layout.rank(self.shard); g != layout.stage(self.shard))
				for (const Name &v : logged_of(layout, q, graph.recipe(id, steps, q, n, self.storage, to)))
					check(v);
	// of a step on shard q, by its recipe (Graph::recipe): the sums it waits at and its own parts of them, and what it
	// gives besides
	auto step = [&](int32_t q, int32_t i) {
		const Recipe rc = graph.recipe(id, steps, q, n, self.storage, i);
		for (const Round &a : rc.rounds) {
			check(a.sum);
			for (const Name &p : a.parts)
				if (p.at == q)
					check(p);
		}
		for (const Name &v : rc.gives)
			check(v);
	};
	if (r.made != seen.made)
		for (const Made &m : r.made)
			for (int32_t i = std::max(m.since + 1, 0); i <= m.upto; i++)
				step(m.shard, i);
	if (r.cache == NONE)
		return;
	const bool same = seen.attempt == r.attempt && seen.since == r.since && seen.cache != NONE;
	for (int32_t i = std::max((same ? seen.cache : r.since) + 1, 0); i <= r.cache; i++) {
		step(self.shard, i);
		if (i >= first)
			check(token_name(id, i));
	}
	if (r.step != NONE)
		step(self.shard, r.step);
}

// Is node n idle with all it takes for a step of some request? It computes on its shard, begins no step, waits for
// nothing it asked of its compute side between two steps (a KV cache being copied, or a snapshot copied and not yet
// given to it: until it has the bytes it is still making the snapshot, and begins no step), stays on its shard, and its
// memory has the step's input
void Oracle::idling(int n)
{
	const SimulatedNode &nd = sim.nodes[(size_t)n];
	const int32_t q = truth.on_shard(n);
	if (q < 0 || nd.machine.power != Power::up || !nd.machine.core_free())
		return;
	const Node &k = *nd.machine.node;
	for (int l = 0; l < k.lanes(); l++) {
		const LaneRecord &r = k.record(l);
		const Told &t = k.told(l);
		const uint32_t run = k.run_no(l), request = run ? sim.env.request_no(t.request()) : 0;
		if (!run || r.cache == NONE || r.step != NONE || r.attempt != t.attempt || !r.prompt || nd.compute.copies.count(run) ||
		    nd.compute.snapshot_coming(run) || nd.compute.steps.count(run))
			continue;
		const RequestSteps &steps = sim.env.refs.at(request).steps;
		const int32_t i = r.cache + 1;
		if (i >= steps.L() || k.held_back(l))	// (its storage is behind: the step waits for that alone)
			continue;
		const OffLayout loaded = nd.as_loaded();	// (as its own steps go by it: Residence::as_loaded)
		const Recipe rc = graph.recipe(t.request(), steps, q, n, loaded, i);
		const bool input = !rc.input || k.has(l, *rc.input), rows = !rc.rows || k.has(l, *rc.rows);
		if (input && rows && idle++ == 0)
			idle_first = std::format("at {:.3f} node {} (shard {}): request {} step {}; {}", sim.env.queue.now / 1e9, n, q, request, i, k.waits());
	}
}

double Recovery::s(const RequestSteps &steps, int32_t next, int32_t behind, int pulls) const
{
	const auto step = [&](int32_t i) { return steps.T(i) > 1 ? chunk_s : token_s; };
	next = std::clamp(next, 0, steps.L() - 1);
	double again = (stages - 1) * step(next);
	for (int32_t i = std::max(next - behind, 0); i <= next; i++)
		again += step(i);
	return found_s + std::min(pulls, pulls_most) * pull_s + load_s + again;
}

bool Oracle::over(uint32_t request) const
{
	const Requester *q = sim.requester_of(request);
	if (!q || q->done() || !sim.alive(q->id) || sim.given_up(request))
		return q != nullptr;
	if (!sim.net.cut_off(q->id, true))
		return false;
	const std::set<int> there = sim.there();
	const int32_t made = truth.made(request, { there.begin(), there.end() }, false);
	return made == NONE || made == sim.env.refs.at(request).steps.L() - 1;
}

std::vector<Oracle::Stand> Oracle::stand(uint32_t request, const std::vector<int> &world) const
{
	std::vector<Stand> on((size_t)sim.env.layout.N);
	for (int x : world)
		on[(size_t)x] = Stand{ sim.nodes[(size_t)x].machine.life, truth.serves(x), truth.step(x, request) };
	return on;
}

// Something the request stood on is lost: a node failed, or is not of the world any more, and none on its shard is as far
// as it was, a step less at the most; or a shard has no node any more. (The nodes that serve no shard, for the
// coordinator's role, are as those of one more)
bool Oracle::lost(const std::vector<Stand> &before, const std::vector<Stand> &now) const
{
	for (size_t x = 0; x < before.size(); x++) {
		const Stand &was = before[x];
		const bool failed = now[x].life != was.life;
		if (was.life == 0 || (!failed && now[x].shard == was.shard))
			continue;
		if (std::none_of(now.begin(), now.end(), [&](const Stand &y) { return y.life != 0 && y.shard == was.shard && (!failed || y.step >= was.step - 1); }))
			return true;
	}
	return false;
}

// Every second, of each request: is it to go on, and how long has it not? It is to while the nodes there are to be
// counted on (GroundTruth::world) can compute one, and
// - its last step made: its requester and they reach each other (it is to have a token more);
// - before that: they have it, or its requester and they reach each other; and a lane holds it or is free.
// The seconds in which it was to are counted from the last in which it went on or lost something it stood on, by nothing
// else: not by a fault beside it, nor by what is on its way anywhere, nor by who leads
void Oracle::second()
{
	const Layout &layout = sim.env.layout;
	for (int n = 0; n < layout.N; n++)
		if (sim.running(n))
			idling(n);
	const std::vector<int> world = truth.world();
	if (world.empty())
		return;
	const bool feasible = sim.feasible({ world.begin(), world.end() });
	std::vector<GroundTruth::Held> lanes;
	for (int l = 0; l < sim.env.set.requests_at_once; l++)
		lanes.push_back(truth.held(l, world));
	std::set<int> served;
	int pulls = 0;		// the nodes on a shard whose weights their storage lacks, and those to be sent to a shard with no node
	for (int x : world)
		if (const int q = truth.serves(x); q >= 0) {
			served.insert(q);
			pulls += !sim.nodes[(size_t)x].store.shards.count(q);
		}
	pulls += layout.S - (int)served.size();
	for (const auto &[k, ref] : sim.env.refs) {
		if (over(k)) {
			watched.erase(k);
			continue;
		}
		Watched &w = watched[k];
		Going &g = w.going;
		const Requester &q = *sim.requester_of(k);
		const size_t had = q.tokens().out().size();
		std::vector<Stand> on = stand(k, world);
		if (!g.looked || lost(w.on, on))
			g = Going{ true, truth.made(k, world, true), had };
		w.on = std::move(on);
		const int32_t made = truth.made(k, world, false);
		if (made > g.made || had > g.had)
			g = Going{ true, std::max(made, g.made), had };
		const int32_t last = ref.steps.L() - 1;
		const bool there = q.on() && truth.joined(q.id, world);
		const bool lane = std::any_of(lanes.begin(), lanes.end(), [&](const GroundTruth::Held &h) { return h.request == 0 || h.done || h.request == k; });
		if (!feasible || !(g.made == last ? there : (there || truth.known(k, world)) && lane))
			continue;
		std::vector<int32_t> to((size_t)layout.S, EMPTY);	// by shard: the farthest of its nodes
		for (const Stand &x : w.on)
			if (x.life != 0 && x.shard >= 0)
				to[(size_t)x.shard] = std::max(to[(size_t)x.shard], x.step);
		g.waited_s++;
		g.behind = std::max(g.behind, std::max(g.made, EMPTY) - *std::min_element(to.begin(), to.end()));
		g.pulls = std::max(g.pulls, pulls);
		const double most = recovery.s(ref.steps, g.made + 1, g.behind, g.pulls);
		nearest = std::max(nearest, g.waited_s / most);
		if (g.told || g.waited_s <= most)
			continue;
		g.told = true;
		stuck.push_back(std::format("at {:.3f} request {}: it stands still for {:.0f} s, a recovery takes {:.0f} s at the most; {}", sim.env.queue.now / 1e9, k,
					    g.waited_s, most, where(k, w.on, g.made)));
		sim.env.record.note(stuck.back());
		// in full: what every node waits for (the one that holds the request up is seldom the one named above: it is
		// behind what that one waits for)
		if (sim.env.record.verbose)
			for (const SimulatedNode &n : sim.nodes)
				if (n.machine.node)
					sim.env.record.note("  " + n.machine.node->waits());
	}
}

// what the request waits at, its steps made up to `made`: the shard furthest behind, its nodes, and what the farthest of
// them waits for
std::string Oracle::where(uint32_t request, const std::vector<Stand> &on, int32_t made) const
{
	const Requester *q = sim.requester_of(request);
	const std::string has = std::format("{} of {} tokens at its requester", q->tokens().out().size(), sim.env.refs.at(request).n_gen);
	if (made == sim.env.refs.at(request).steps.L() - 1)
		return "its last step is made, " + has;
	if (made == NONE)
		return "no node has it";
	int behind = -1, at = -1;		// the shard, its farthest node
	int32_t least = INT32_MAX;
	for (int s = 0; s < sim.env.layout.S; s++) {
		int best = -1;
		for (size_t x = 0; x < on.size(); x++)
			if (on[x].life != 0 && on[x].shard == s && (best < 0 || on[x].step > on[(size_t)best].step))
				best = (int)x;
		if (const int32_t to = best < 0 ? NONE - 1 : on[(size_t)best].step; to < least)
			least = to, behind = s, at = best;
	}
	std::string nodes;
	for (size_t x = 0; x < on.size(); x++)
		if (on[x].life != 0 && on[x].shard == behind)
			nodes += std::format(" {}:{}", x, on[x].step == NONE ? "not loaded" : on[x].step == EMPTY ? "none" : std::to_string(on[x].step));
	return std::format("step {} is not made, {}; the furthest behind, shard {}, by node the step its KV cache is after:{}{}", made + 1, has, behind,
			   nodes.empty() ? " no node" : nodes, at < 0 ? "" : "; " + sim.nodes[(size_t)at].machine.node->waits());
}

Oracle::Verdict Oracle::verify() const
{
	Verdict v;
	v.wrong = sim.env.record.wrong.size();
	std::vector<std::string> &bad = v.problems;
	auto some = [&](size_t count, auto line) {
		for (size_t i = 0; i < count && i < 5; i++)
			bad.push_back(line(i));
		if (count > 5)
			bad.push_back(std::format("... {} of them", count));
	};
	some(sim.env.record.wrong.size(), [&](size_t i) { return sim.env.record.wrong[i]; });
	some(wrong.size(), [&](size_t i) { return wrong[i]; });
	some(untrue.size(), [&](size_t i) { return untrue[i]; });
	some(stuck.size(), [&](size_t i) { return stuck[i]; });
	some(taken_back_for_others.size(), [&](size_t i) { return taken_back_for_others[i]; });
	if (idle)
		bad.push_back(std::format("a node idle with its next step's inputs, {} times seen; the first {}", idle, idle_first));
	some(emptied.size(), [&](size_t i) {
		const Emptied &e = emptied[i];
		return std::format("at {:.3f} node {} left shard {} on node {}'s word, and no node is on it; no node of the words it went by failed",
				   e.t / 1e9, e.node, e.from, e.on);
	});
	// every request: its requester has all its tokens, the reference's; so has every node of those it has
	for (const auto &[k, ref] : sim.env.refs) {
		const Requester *q = sim.requester_of(k);
		if (!q || !q->on()) {
			if (!q || sim.alive(q->id))	// (one gone before it asked is not asked for)
				bad.push_back(std::format("request {}: no requester started", k));
			continue;
		}
		if (!over(k))
			bad.push_back(std::format("request {}: no progress to its end: {} of {} tokens", k, q->tokens().out().size(), ref.n_gen));
		const std::vector<int32_t> &out = q->tokens().out();
		size_t others = 0;	// than the reference's
		for (size_t i = 0; i < out.size(); i++)
			if ((i >= ref.tokens.size() || out[i] != ref.tokens[i]) && others++ == 0)
				bad.push_back(std::format("request {}: the requester's token {} is {}, the reference's {}", k, i, out[i],
							  i < ref.tokens.size() ? ref.tokens[i] : -1));
		v.wrong += others;
		for (const SimulatedNode &nd : sim.nodes)
			for (int l = 0; nd.machine.node && l < nd.machine.node->lanes(); l++)
				for (const auto &[step, token] : lane_of(*nd.machine.node, l, k) ? nd.machine.node->tokens(l) : std::map<int32_t, int32_t>{}) {
					const int32_t i = step - (ref.steps.M() - 1);
					if (i < 0 || i >= (int32_t)ref.tokens.size() || ref.tokens[(size_t)i] != token) {
						bad.push_back(std::format("request {}: node {}'s token of step {} is {}, the reference's {}", k, nd.machine.id, step,
									  token, i >= 0 && i < (int32_t)ref.tokens.size() ? ref.tokens[(size_t)i] : -1));
						break;
					}
				}
	}
	for (const std::string &d : sim.mem_over)
		bad.push_back(d);
	return v;
}

// LetGo: every node that takes part keeps nothing of a request that is over (over), and, unless its requester has
// every token, whose lane is another's: not its run, not its KV cache, not its checkpoints; nor, once the node's process
// was told of its end, its logs (they are the request's, not a lane's: one that heard of the lane's next request alone
// does not know that this one ended)
std::vector<std::string> Oracle::let_go() const
{
	std::vector<std::string> bad;
	std::vector<Admission> last((size_t)sim.env.set.requests_at_once);	// by lane: the latest a node is told of
	for (int n = 0; n < sim.env.layout.N; n++)
		for (int l = 0; sim.takes_part(n) && l < sim.nodes[(size_t)n].machine.node->lanes(); l++)
			last[(size_t)l] = std::max(last[(size_t)l], sim.nodes[(size_t)n].machine.node->told(l).admission);
	for (const auto &[k, ref] : sim.env.refs) {
		const Requester *q = sim.requester_of(k);
		const bool in_lane = std::any_of(last.begin(), last.end(), [&](const Admission &a) { return a.epoch != 0 && sim.env.request_no(a.request) == k; });
		if (!q || !over(k) || (!q->done() && in_lane))
			continue;
		for (int n = 0; n < sim.env.layout.N; n++) {
			if (!sim.takes_part(n))
				continue;
			const SimulatedNode &nd = sim.nodes[(size_t)n];
			for (int l = 0; l < nd.machine.node->lanes(); l++)
				if (lane_of(*nd.machine.node, l, k) && nd.machine.node->told(l).live())
					bad.push_back(std::format("node {} is not told request {} is done", n, k));
			for (const auto &[run, kv] : nd.compute.kv_caches)
				if (sim.env.request_no(kv.request) == k)
					bad.push_back(std::format("node {}'s compute side still holds request {}'s KV cache", n, k));
			for (const auto &[c, v] : nd.store.flash)	// (one the node dropped is let go of: its storage deletes it in its turn)
				if (sim.env.request_no(c.admission.request) == k && !nd.store.dropping.count(c)) {
					bad.push_back(std::format("node {}'s storage still holds request {}'s checkpoint of shard {} after step {}", n, k,
								  c.shard, c.step));
					break;
				}
			const auto told = told_over.find({ n, k });
			if (told == told_over.end() || told->second != nd.machine.incarnation)
				continue;
			const auto of = [&](const auto &logs) { return std::any_of(logs.begin(), logs.end(), [&](const auto &l) { return sim.env.request_no(l.first.request) == k; }); };
			if (of(nd.store.logs) || of(nd.store.logs_unwritten))
				bad.push_back(std::format("node {}'s storage still holds request {}'s log, and it was told the request is over", n, k));
		}
	}
	if (bad.size() > 8) {
		const size_t more = bad.size() - 8;
		bad.resize(8);
		bad.push_back(std::format("... {} more", more));
	}
	return bad;
}

// where each request that is not over waits, by the nodes to be counted on (none: by those that run), and what each node
// waits for
std::vector<std::string> Oracle::waiting(size_t most) const
{
	std::vector<std::string> out;
	std::vector<int> world = truth.world();
	if (world.empty())
		for (int x = 0; x < sim.env.layout.N; x++)
			if (sim.running(x))
				world.push_back(x);
	for (const auto &[k, ref] : sim.env.refs)
		if (const Requester *q = sim.requester_of(k); q && q->on() && !over(k))
			out.push_back(std::format("request {}: {}", k, where(k, stand(k, world), truth.made(k, world, true))));
	const bool some = !out.empty();
	for (int x : world)
		if (some && out.size() < most + sim.env.refs.size())
			out.push_back("  " + sim.nodes[(size_t)x].machine.node->waits());
	return out;
}

}	// namespace simulator
