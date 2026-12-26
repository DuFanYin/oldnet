// The oracle (oracle.h): as the run goes, each node that leaves its shard and each attempt begun; at its end, the checks,
// and where a run that did not finish waits.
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

// The last fault as coordinator c begins an attempt: the run's; each node c takes as absent, from when
// it took it so (a timeout after it first asked it since it last heard it); with two coordinators, the later's taking
// over
uint64_t Oracle::fault_of(int c) const
{
	uint64_t f = sim.last_fault;
	const Machine &m = sim.nodes[(size_t)c].machine;
	const Evidence &ev = m.node->evidence();
	const uint64_t now = m.clock();	// the node's clock, as its evidence is of
	for (const auto &[x, e] : ev.seen)
		if (sim.net.is_node(x) && ev.absent(x, now))
			f = std::max(f, m.world_time(e.asked + ev.timeout));
	if (const std::vector<int> cs = sim.coordinators(); cs.size() > 1)
		for (int x : cs)
			if (auto it = role_since.find(x); it != role_since.end())
				f = std::max(f, it->second);
	return f;
}

// The start of the attempt coordinator c begins is in no storage of a node it believes, one having been wiped since it
// asked them all (asking_since, of its clock)
bool Oracle::start_gone(int c, const Told &told, uint64_t asking_since) const
{
	const Machine &m = sim.nodes[(size_t)c].machine;
	if (told.attempt.start == EMPTY || asking_since == 0 || sim.last_wipe < m.world_time(asking_since))
		return false;
	std::set<int32_t> held;	// the shards whose checkpoint of that step is in a storage
	for (const SimulatedNode &nd : sim.nodes)
		if (nd.machine.id == c || !m.node->evidence().absent(nd.machine.id, m.clock()))
			for (const auto &[k, v] : nd.store.flash)
				if (k.admission == told.admission && k.step == told.attempt.start)
					held.insert(k.shard);
	return held.size() < (size_t)sim.env.layout.S;
}

// gone: its start is (start_gone), by a fault that counts as after it
void Oracle::attempt_begun(int c, uint32_t request, uint32_t attempt, bool gone)
{
	uint32_t &b = begun[request];
	if (attempt <= b)
		return;
	b = attempt;
	const uint64_t fault = fault_of(c);
	auto &[since, attempts] = since_fault[request];
	if (fault > since) {
		since = fault;
		attempts.clear();
	}
	attempts.insert(b);
	if (attempts.size() > 1) {
		again.push_back(Again{ sim.env.queue.now, fault, request, b });
		sim.env.record.note("the recomputation is not the first since the last fault");
	}
	if (gone)
		attempts.clear();
}

void Oracle::after(int n, const NodeSays &before)
{
	const SimulatedNode &nd = sim.nodes[(size_t)n];
	const Node &k = *nd.machine.node;
	const Self &self = k.self();
	if (self.role && !before.self.role)
		role_since[n] = sim.env.queue.now;
	else if (!self.role)
		role_since.erase(n);
	if (nd.compute.kv_caches.size() > (size_t)k.lanes())
		wrong.push_back(std::format("at {:.3f} node {}: {} KV caches on its compute side", sim.env.queue.now / 1e9, n, nd.compute.kv_caches.size()));
	const bool again = std::exchange(process[n], nd.machine.incarnation) != nd.machine.incarnation;	// a process started again
	for (int l = 0; l < k.lanes() && (size_t)l < before.told.size(); l++) {
		const Told &t = k.told(l), &t0 = before.told[(size_t)l];
		const LaneRecord &r = k.record(l), &r0 = before.rec[(size_t)l];
		if (!again && t.live() && t0.live() && t.admission == t0.admission && r0.cache >= 0 && r.cache < r0.cache)
			taken_back++;
		if (r.step != NONE && r.step != r0.step && self.shard >= 0 && !self.role && t.live())
			replayed += begun_of_log(n, l);
		if (t.admission < t0.admission)
			wrong.push_back(std::format("at {:.3f} node {}: lane {} went back from epoch {} to {}", sim.env.queue.now / 1e9, n, l,
						    t0.admission.epoch, t.admission.epoch));
		// an attempt begun: by a coordinator, the first to begin it
		if (self.role && t0.admission.epoch != 0 && t.admission == t0.admission && t.attempt.number > t0.attempt.number) {
			const uint32_t request = sim.env.request_no(t.request());
			if (auto b = begun.find(request); b == begun.end() || t.attempt.number > b->second)
				judge(request, t0.attempt);
			attempt_begun(n, request, t.attempt.number, start_gone(n, t, before.asking_since[(size_t)l]));
		}
		// (of the steps its record says its log is put through and it made, those it came past since the last time, all
		// of them when it may be of another log or KV cache)
		if (!(r == r0) || t.admission != t0.admission)
			says_true(n, l, t.admission == t0.admission && self.shard == before.self.shard ? r0 : LaneRecord{});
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

// A recomputation begins: could the attempt it ends have gone on? By what there is, a node given to each shard that has
// none (GroundTruth::reach). The oracle's check of itself (RunAgain): the same by the run made again from its start with
// that recomputation, and any after, not begun, no fault more: it is done in time, or not
void Oracle::judge(uint32_t request, const Attempt &ended)
{
	GroundTruth::Where w = truth.where(request);
	w.attempt = ended;
	const GroundTruth::Reach reach = truth.reach(request, w, true);
	const uint64_t now = sim.env.queue.now;
	if (reach.whole) {
		needless.push_back(Needless{ now, request, ended.number + 1 });
		sim.env.record.note(std::format("the recomputation of request {} was not needed", request));
	} else
		sim.env.record.note(std::format("the recomputation of request {} was needed: {}", request, reach.lacks));
	if (!run_again || sim.env.refs.size() != 1 || !sim.running(sim.requester_of(request)->id))	// (no one there to end it)
		return;
	std::unique_ptr<SimulatedCluster> other = run_again((int)ended.number);
	const Requester *q = other->requester_of(request);
	other->run_until(now);
	other->counterfactual = true;
	uint64_t moved = now;
	size_t tokens = q->tokens().out().size();
	while (!q->done() && other->env.queue.now - moved < truth.repaired_by() + 2 * truth.going_by()) {
		other->run_until(other->env.queue.now + 1000000000ULL);
		if (q->tokens().out().size() != tokens) {
			tokens = q->tokens().out().size();
			moved = other->env.queue.now;
		}
	}
	if (q->done() != reach.whole)
		disagree.push_back(std::format("at {:.3f} request {}: what there is {} to the last step{}, the run made again without the recomputation {}", now / 1e9,
					       request, reach.whole ? "gets" : "does not get", reach.whole ? "" : " (" + reach.lacks + ")",
					       q->done() ? "is done" : std::format("stops at {} tokens", tokens)));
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

// ... each value of its stage's log of the steps from..to, of those through the step its record says the log is put
// to (LaneRecord::log_to)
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
			said_held(n, lane, v);
			if ((v.kind == Kind::part) == parts && !sim.nodes[(size_t)n].store.log_value(LogId{ t.request(), sim.env.layout.stage(self.shard) }, v, true))
}

// Does node n have what its record says? Of the values of the steps it says it made, with the KV cache it has and with
// those it let go of, and of the step it computes (what its stage hands on and its part of the head's all-reduce too),
// those there are, the tokens, the request, the checkpoints its storage has written; and its stage's log. Of the steps
// made and logged, those past what its record said when this was last looked at (seen; none: a record of nothing): those
// before were looked at as its record came past them, and a log only grows (it is looked at again in its turn: second)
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

// Every second, while a request can be computed by the nodes there are (SimulatedCluster::feasible): does each one go on? Its
// time runs from when it last looked otherwise (GroundTruth::look), the last fault, or the last piece a node took of a
// value it lacked (came: a value on its way is moved as fast as the links and the cores give, however many take it of
// one node, and that is no standing still), the latest. Once that is as long as going on may take (going_by), what
// there is is gone over (reach): with it the request gets to its last step, and has not gone on; or it does not, and is
// to be repaired in time (repaired_by): a new attempt, or a node on the shard it lacks, a time that does not run while
// a node loads or pulls a shard. One in no lane, its requester reaching a node that holds the role and a lane free, is
// to be admitted in time
void Oracle::second()
{
	const uint64_t now = sim.env.queue.now;
	if (sim.counterfactual)
		return;
	// what a record says of its log is so still, whether the record changed or not: of each node that runs, a few steps
	// of each lane's log each second, in turn from the first (a node's check does not grow with the request's steps)
	for (int n = 0; n < sim.env.layout.N; n++)
		if (sim.running(n) && sim.nodes[(size_t)n].machine.node)
			for (int l = 0; l < sim.nodes[(size_t)n].machine.node->lanes(); l++) {
				int32_t &at = log_looked[{ n, l }];
				if (at > sim.nodes[(size_t)n].machine.node->record(l).log_to)
					at = 0;
				log_true(n, l, at, at + log_steps_a_second - 1);
				at += log_steps_a_second;
			}
	if (!sim.feasible(sim.there())) {
		watched.clear();
		return;
	}
	for (int n = 0; n < sim.env.layout.N; n++)
		if (sim.running(n))
			idling(n);
	const std::vector<int> cs = sim.coordinators();
	const bool coordinated = std::any_of(cs.begin(), cs.end(), [&](int c) { return sim.running(c); });
	for (const SimulatedNode &nd : sim.nodes)
		if (nd.machine.power == Power::up && (nd.compute.loading || (nd.store.written_shard >= 0 && now - nd.store.written_at < 2000000000ULL)))
			loaded = now;
	if (const Node::Counts c = sim.counts(); c.pieces_in - c.pieces_unused != pieces) {
		pieces = c.pieces_in - c.pieces_unused;
		came = now;
	}
	for (const auto &[k, ref] : sim.env.refs) {
		Still &p = watched[k];
		const Requester *q = sim.requester_of(k);
		if (!q || !q->on() || q->done() || !sim.running(q->id) || sim.net.cut_off(q->id) || !coordinated) {
			p = Still{};
			continue;
		}
		GroundTruth::Look look = truth.look(k);
		// one in no lane: it can be admitted while a lane is free and its requester reaches the coordinator; its time runs
		// from then, not from when it began to wait for a lane
		bool admissible = false;
		if (look.where.lane < 0) {
			const Node &c = *sim.nodes[(size_t)cs.front()].machine.node;
			for (int l = 0; l < c.lanes(); l++)
				admissible = admissible || !c.told(l).live();
			admissible = admissible && sim.net.reach(cs.front(), sim.env.layout.N + (int)k - 1);
		}
		if (p.since == 0 || look != p.look || (look.where.lane < 0 && !admissible))
			p = Still{ now, std::move(look), false };
		uint64_t for_ns = now - std::max({ p.since, sim.last_fault, came });
		if (p.told || for_ns < truth.going_by())
			continue;
		const GroundTruth::Where &w = p.look.where;
		GroundTruth::Reach reach;
		if (w.lane >= 0 && !w.done)
			reach = truth.reach(k, w);
		if (w.lane >= 0 && !reach.whole)
			for_ns = std::min(for_ns, now - loaded);
		if (!reach.whole && for_ns < truth.repaired_by())
			continue;
		if (w.lane < 0)
			stuck.push_back(std::format("at {:.3f} request {}: a lane is free, and it is not admitted for {:.0f} s", now / 1e9, k, for_ns / 1e9));
		else if (reach.whole && reach.next < 0)		// no step is left to make: what stands still is the tokens' way to the requester
			stuck.push_back(std::format("at {:.3f} request {}: its last step is made, and its requester has not all its tokens for {:.0f} s", now / 1e9, k,
						    for_ns / 1e9));
		else if (reach.whole)
			stuck.push_back(std::format("at {:.3f} request {}: it can go on to its last step, and has not gone on for {:.0f} s; node {} can make step {} now: {}", now / 1e9, k,
						    for_ns / 1e9, reach.next, reach.next_step, sim.nodes[(size_t)reach.next].machine.node->waits()));
		else
			stuck.push_back(std::format("at {:.3f} request {}: it cannot go on, and is not computed again for {:.0f} s; {}", now / 1e9, k, for_ns / 1e9, reach.lacks));
		sim.env.record.note(stuck.back());
		// in full: what every node waits for (the one that holds the request up is seldom the one named above: it is
		// behind what that one waits for)
		if (sim.env.record.verbose)
			for (const auto &n : sim.nodes)
				if (n.machine.node)
					sim.env.record.note("  " + n.machine.node->waits());
		p.told = true;
	}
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
	some(disagree.size(), [&](size_t i) { return "the oracle disagrees with itself: " + disagree[i]; });
	if (idle)
		bad.push_back(std::format("a node idle with its next step's inputs, {} times seen; the first {}", idle, idle_first));
	some(again.size(), [&](size_t i) {
		return std::format("request {}: recomputed again at {:.3f} (attempt {}), the last fault at {:.3f}", again[i].request, again[i].t / 1e9,
				   again[i].attempt, again[i].fault / 1e9);
	});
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
		if (!q->done() && sim.alive(q->id))	// (of one that went away no more is asked)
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

// NothingLeft: every node that takes part keeps nothing of a request that is over: not its run, not its KV cache, not its
// checkpoints. Over: done; or its requester gone and its lane another's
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
		if (!q || !(q->done() || (!sim.alive(q->id) && !in_lane)))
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
		}
	}
	if (bad.size() > 8) {
		const size_t more = bad.size() - 8;
		bad.resize(8);
		bad.push_back(std::format("... {} more", more));
	}
	return bad;
}

// where each request not done waits: what its requester has, its coordinators, each shard's farthest KV cache in the
// attempt of the nodes on it that run
std::vector<std::string> Oracle::waiting(size_t most) const
{
	std::vector<std::string> out;
	for (const auto &[k, ref] : sim.env.refs) {
		const Requester *q = sim.requester_of(k);
		if (!q || !q->on() || q->done())
			continue;
		std::string cs;
		Told told;
		int lane = -1;
		for (int c : sim.coordinators()) {
			cs += std::format(" {}", c);
			const Node &n = *sim.nodes[(size_t)c].machine.node;
			for (int l = 0; l < n.lanes(); l++)
				if (lane_of(n, l, k)) {
					lane = l;
					told.join(n.told(l));
				}
		}
		out.push_back(std::format("request {}: {} of {} tokens; coordinators{}; lane {}; attempt {} from {}, low watermark {}, completed {}", k,
					  q->tokens().out().size(), ref.n_gen, cs.empty() ? " none" : cs, lane, told.attempt.number, told.attempt.start,
					  told.watermark, told.completed));
		for (int s = 0; s < sim.env.layout.S && out.size() < most; s++) {
			std::string line;
			for (const SimulatedNode &nd : sim.nodes) {
				if (!nd.machine.node || nd.machine.power != Power::up)
					continue;
				const Node &n = *nd.machine.node;
				if (n.self().role || n.self().shard != s)
					continue;
				const LaneRecord &r = lane >= 0 && lane_of(n, lane, k) ? n.record(lane) : at_start;
				line += std::format(" {}:{}{}{}", nd.machine.id, r.cache, r.attempt == told.attempt ? "" : "(other attempt)",
						    n.self().loaded ? "" : "(not loaded)");
			}
			out.push_back(std::format("  shard {}:{}", s, line.empty() ? " no node" : line));
		}
		// what the nodes furthest behind wait for, and the coordinators
		int32_t low = INT32_MAX;
		for (const SimulatedNode &nd : sim.nodes)
			if (lane >= 0 && nd.machine.node && nd.machine.power == Power::up && lane_of(*nd.machine.node, lane, k) && !nd.machine.node->role())
				low = std::min(low, nd.machine.node->record(lane).cache);
		size_t shown = 0;
		for (const SimulatedNode &nd : sim.nodes)
			if (nd.machine.node && nd.machine.power == Power::up &&
			    (nd.machine.node->role() || (lane >= 0 && lane_of(*nd.machine.node, lane, k) && nd.machine.node->record(lane).cache == low)) &&
			    shown++ < 24)
				out.push_back("  " + nd.machine.node->waits());
	}
	return out;
}

}	// namespace simulator
