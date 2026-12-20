// The simulation's own oracle of a shard's chain: does any node on the shard get beyond where the shard is, in the
// run frozen as it is now? It shares no code with the protocol and takes none of its judgments: it reads facts only
// (who is on, loaded, how far each KV cache is, what each node and storage holds, who reaches whom).
// A fixed point over steps: a node can do step i of its stage when it holds the KV cache after step i - 1, can get
// the step's input and, for every other shard of its stage, that shard's partial sums of step i; what it does it then
// holds, and it takes the KV cache of a node of its shard that it reaches and that is farther on. Repeated until
// nothing changes. By when the protocol must have done what it can: GroundTruth::times.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

#include "simulator/oracle/ground_truth.h"

using namespace device;
using namespace protocol;

namespace simulator {

namespace {
// what a node holds of a request: shard q's partial sums of step i, what stage g hands on after step i,
// the token of step i, the request, shard q's partial sum of the head of step i (q of a stage before the last)
enum class Kind { part, hid, tok, req, head, handoff };
using Item = std::tuple<Kind, int, int32_t>;
}

int GroundTruth::on_shard(int x) const
{
	return sim.running(x) && !nodes[x].compute.loading && nodes[x].compute.ok ? nodes[x].compute.shard : -1;
}

const NodeRequest *GroundTruth::kv_cache_that_can_progress(int x, uint32_t request_id, uint64_t attempt) const
{
	if (!sim.alive(x))
		return nullptr;
	const NodeRequest *c = nodes[x].protocol->request(request_id);
	return c && c->attempt() == attempt && can_progress_from(*c, nodes[x].protocol->assignment().ready()) ? c : nullptr;
}

uint64_t GroundTruth::greatest_attempt(uint32_t request_id) const
{
	return sim.coordinator_tally(request_id).attempt;
}

// the step after which a compute side's KV cache of the request is, by its position (-1: the empty KV cache; -2: none)
int32_t GroundTruth::step_of(uint32_t request_id, int32_t n_past) const
{
	const Reference &ref = refs.at(request_id);
	if (n_past == 0)
		return -1;
	for (int32_t i = 0; i <= ref.last(); i++)
		if (ref.steps.pos(i) + ref.steps.T(i) == n_past)
			return i;
	return -2;
}

// Who holds a KV cache that can progress of a request in an attempt, as the protocol's rules have it, from facts only.
// A node on a shard (it runs, its shard read) holds the KV cache its compute side holds of the attempt. With none of the
// attempt (it has not the request, has it in an older attempt, or has no KV cache of it), it takes the attempt's start
// (Follow the attempt, The start): the empty KV cache when the attempt starts from the beginning; else its shard's
// checkpoint of the start (The attempt's start), its own, or one that any other node that runs stores. Each checkpoint by its location
// in order, as the storage has them (written, then not yet written). Who reaches whom is not asked here.
std::vector<GroundTruth::KvCacheSource> GroundTruth::held(uint32_t request_id, uint64_t attempt) const
{
	std::vector<KvCacheSource> out;
	const int32_t start = attempt_start(attempt);
	auto checkpoints = [&](int x, int y, int q, KvCacheSource::Kind kind) {
		auto fits = [&](const auto &key) { return std::get<0>(key) == request_id && std::get<1>(key) == q && std::get<2>(key) == start; };
		for (const auto &[key, v] : nodes[y].store.flash)
			if (fits(key))
				out.push_back(KvCacheSource{ kind, x, y, q, start });
		for (const auto &[key, v] : nodes[y].store.unwritten)
			if (fits(key))
				out.push_back(KvCacheSource{ kind, x, y, q, start });
	};
	for (int x = 0; x < layout.N; x++) {
		const int q = on_shard(x);
		if (q < 0)
			continue;
		const Node &k = *nodes[x].protocol;
		const NodeRequest *c = k.request(request_id);
		auto kv = nodes[x].compute.kv_caches.find(request_id);
		const int32_t mine = c && c->attempt() == attempt && kv != nodes[x].compute.kv_caches.end()
					     ? step_of(request_id, kv->second.n_past)
					     : -2;
		if (mine >= -1)
			out.push_back(KvCacheSource{ KvCacheSource::Kind::memory, x, -1, q, mine });
		else if (start < 0)
			out.push_back(KvCacheSource{ KvCacheSource::Kind::empty, x, -1, q, -1 });
		else
			for (int y = 0; y < layout.N; y++)
				if (y == x || sim.running(y))
					checkpoints(x, y, q, y == x ? KvCacheSource::Kind::own : KvCacheSource::Kind::given);
	}
	return out;
}

GroundTruth::ChainReach GroundTruth::fixed_point(uint32_t request_id, uint64_t attempt) const
{
	const Reference &ref = refs.at(request_id);
	const RequestSteps &steps = ref.steps;
	const int M = steps.M();
	const int32_t last = ref.last();
	const int N = layout.N, S = layout.S;
	auto on = [&](int x) { return on_shard(x); };
	// who reaches whom, both running (FakeNetwork::reach_sets)
	const std::vector<std::vector<uint64_t>> reach_bits = net.reach_sets();
	auto reach_ = [&](int a, int b) { return sim.running(a) && sim.running(b) && (reach_bits[a][b / 64] >> (b % 64) & 1); };
	// the coordinators of the request the devices hold: what they have, and the nodes that reach one of them (a node of
	// stage 0 asks its coordinator for the request and its tokens)
	std::vector<char> reaches_coordinator(N, 0);
	size_t coordinator_tokens = 0;
	for (const Coordinator *c : sim.coordinators_of(request_id)) {
		coordinator_tokens = std::max(coordinator_tokens, c->tokens().out().size());
		for (int x = 0; x < N; x++)
			reaches_coordinator[x] = reaches_coordinator[x] || (on(x) >= 0 && layout.first_stage(on(x)) && net.reach(x, c->id));
	}
	auto coordinator_reached = [&](int x) { return reaches_coordinator[x] != 0; };
	// the rows of the tables stage g reads, for node x: none read, held, or from a node that holds them
	// (runtime/node/rows.h: a connection, no relay)
	auto rows_reached = [&](int x, int g) {
		if (!layout.reads_tables(g) || layout.holds_tables(x, g))
			return true;
		for (int h = 0; h < N; h++)
			if (layout.holds_tables(h, g) && sim.running(h) && net.conn(x, h))
				return true;
		return false;
	};
	auto allreduces = [&](int q, int32_t i) { return sim.n_allreduces(q, steps.final(i)); };

	// the KV caches held (GroundTruth::held): each node's own to begin with, and the checkpoints it can take, by location
	const std::vector<KvCacheSource> hs = held(request_id, attempt);
	std::vector<int32_t> done(N, -2);
	std::vector<std::vector<const KvCacheSource *>> takes(N);
	ChainReach out;
	out.farthest.assign(S, -2);
	for (const KvCacheSource &h : hs) {
		if (h.kind == KvCacheSource::Kind::memory || h.kind == KvCacheSource::Kind::empty)
			done[h.node] = h.step;
		else
			takes[h.node].push_back(&h);
		out.farthest[h.shard] = std::max(out.farthest[h.shard], h.step);
	}
	std::map<Item, std::vector<int>> locations;
	for (int x = 0; x < N; x++) {
		if (!sim.running(x))
			continue;
		const Node &k = *nodes[x].protocol;
		if (!k.request(request_id))
			continue;
		const NodeRequest &c = *k.request(request_id);
		if (c.shape().has_request())
			locations[{ Kind::req, 0, 0 }].push_back(x);
		std::map<std::pair<int, int32_t>, std::set<int>> partials;	// (shard, step) -> the all-reduces held
		c.values().each([&](const ValueName &n, const Value &) {
			if (n.kind == v_hidden)
				locations[{ Kind::hid, n.at, n.step }].push_back(x);
			else if (n.kind == v_partial && n.allreduce == head_allreduce && !layout.last_stage(n.at))	// the head's, of
				locations[{ Kind::head, n.at, n.step }].push_back(x);						// another stage
			else if (n.kind == v_partial && n.allreduce == handoff_allreduce)	// the handoff's, apart from the
				locations[{ Kind::handoff, n.at, n.step }].push_back(x);	// stage's own all-reduces
			else if (n.kind == v_sum && n.allreduce == handoff_allreduce) {	// stands for every shard's partial sum of it
				for (int kk = 0; kk < layout.P; kk++)
					locations[{ Kind::handoff, layout.shard(n.at, kk), n.step }].push_back(x);
			} else if (n.kind == v_partial) {
				partials[{ n.at, n.step }].insert(n.allreduce);
				if (n.allreduce == head_allreduce)	// a partner's: made of the shards' whose partner it is
					for (int q : layout.head_served(n.at))
						locations[{ Kind::head, q, n.step }].push_back(x);
			}
			else if (n.kind == v_sum) {		// stands for every shard's partial sum of that all-reduce
				for (int kk = 0; kk < layout.P; kk++)
					partials[{ layout.shard(n.at, kk), n.step }].insert(n.allreduce);
				if (n.allreduce == head_allreduce)
					for (int q = 0; q < S; q++)
						if (!layout.last_stage(q))
							locations[{ Kind::head, q, n.step }].push_back(x);
			}
		});
		for (const auto &[qi, held] : partials)
			if ((int)held.size() >= allreduces(qi.first, qi.second))
				locations[{ Kind::part, qi.first, qi.second }].push_back(x);
		for (const auto &[i, t] : c.values().tokens())
			if (t.token != no_token)
				locations[{ Kind::tok, 0, i }].push_back(x);
	}
	auto has = [&](int x, const Item &it) {
		auto h = locations.find(it);
		if (h != locations.end())
			for (int y : h->second)
				if (reach_(x, y))
					return true;
		return false;
	};
	auto give = [&](int x, const Item &it) {
		std::vector<int> &h = locations[it];
		if (std::find(h.begin(), h.end(), x) == h.end())
			h.push_back(x);
	};
	out.from.assign(S, -2);
	for (int x = 0; x < N; x++)
		if (on(x) >= 0)
			out.from[on(x)] = std::max(out.from[on(x)], done[x]);

	for (bool changed = true; changed;) {
		changed = false;
		// a farther KV cache of its own shard, or with none the start's checkpoint
		for (int x = 0; x < N; x++) {
			const int q = on(x);
			if (q < 0)
				continue;
			int32_t best = done[x];
			size_t t = 0;
			for (int y = 0; y < N; y++) {
				const size_t t0 = t;
				while (t < takes[x].size() && takes[x][t]->from == y)
					t++;
				if (!reach_(x, y))
					continue;
				if (set.kv_cache_transfer && on(y) == q)
					best = std::max(best, done[y]);
				for (size_t j = t0; j < t; j++)
					best = std::max(best, takes[x][j]->step);
			}
			if (best > done[x]) {
				done[x] = best;
				changed = true;
			}
		}
		// the steps
		for (int g = 0; g < layout.G; g++)
			for (int32_t i = 0; i <= last; i++) {
				std::vector<int> can;
				for (int x = 0; x < N; x++) {
					const int q = on(x);
					if (q < 0 || layout.stage(q) != g || done[x] != i - 1)
						continue;
					bool in;
					if (g > 0) {	// what the stage before hands on, and its handoff: every shard's partial sum of it
						in = has(x, { Kind::hid, g - 1, i });
						for (int kk = 0; kk < layout.P && in && sim.hands_in(g); kk++)
							in = has(x, { Kind::handoff, layout.shard(g - 1, kk), i });
					}
					else if (i < M)
						in = has(x, { Kind::req, 0, 0 }) || coordinator_reached(x);
					else
						in = has(x, { Kind::tok, 0, i - 1 }) || (coordinator_reached(x) && coordinator_tokens > (size_t)(i - (M - 1) - 1));
					if (in && rows_reached(x, g))
						can.push_back(x);
				}
				// those that lack a shard's partial sums go; at the last stage, of a step whose head runs, those of
				// the head of the shards whose partner the node's shard is too: held, or made of no KV cache by a node on
				// the shard it reaches (another shard's partner, which this one takes the partial sum of, goes if it
				// lacks its own). Unless the node has the step's token or reaches a node or coordinator that has it: it
				// stands for the head's sum (a node with it runs the step without the head)
				for (bool out_ = true; out_ && !can.empty();) {
					out_ = false;
					for (size_t a = 0; a < can.size(); a++) {
						const int x = can[a];
						const bool head = g == layout.G - 1 && steps.final(i) && !has(x, { Kind::tok, 0, i }) &&
								  !(coordinator_reached(x) && coordinator_tokens > (size_t)(i - (M - 1)));
						bool ok = true;
						for (int kk = 0; kk < layout.P && ok; kk++) {
							const int q2 = layout.shard(g, kk);
							if (q2 == on(x) || allreduces(q2, i) == 0 || has(x, { Kind::part, q2, i }))
								continue;
							ok = false;
							for (int y : can)
								ok = ok || (on(y) == q2 && reach_(x, y));
						}
						for (int q2 : head ? layout.head_served(on(x)) : std::vector<int>{}) {
							if (!ok)
								break;
							if (has(x, { Kind::head, q2, i }))
								continue;
							ok = false;
							for (int y = 0; y < N && !ok; y++)
								ok = on(y) == q2 && reach_(x, y);
						}
						if (!ok) {
							can.erase(can.begin() + (long)a);
							out_ = true;
							break;
						}
					}
				}
				for (int x : can) {
					done[x] = i;
					changed = true;
					give(x, { Kind::part, on(x), i });
					if (sim.hands_off(g))
						give(x, { Kind::handoff, on(x), i });
					if (!layout.last_stage(on(x)))
						give(x, { Kind::hid, g, i });
					else if (steps.final(i))
						give(x, { Kind::tok, 0, i });
				}
			}
	}
	out.to.assign(S, -2);
	for (int x = 0; x < N; x++)
		if (on(x) >= 0)
			out.to[on(x)] = std::max(out.to[on(x)], done[x]);
	return out;
}

// The oracle's times. The fixed point says what the frozen run can do, not when: these say by when, each
// the longest a legitimate way to it takes, from the run's facts: the protocol's periods as they are set, the
// links' delay and rate, the compute side's times, the device's core's costs, the storage's rate and time an
// operation, the sizes of what a node gets. A checkpoint is charged its storage's work and its read, and its bytes on
// the links; a KV cache, its snapshot and its bytes. None is fixed, so they hold at any speed of the storage, the links,
// the core and the compute side; with datagrams lost, a question is asked again as often as it takes but for a chance
// in a million (no time holds for every draw of a loss).
GroundTruth::OracleTimes GroundTruth::times() const
{
	const Settings &s = set;
	OracleTimes t;
	// sizes: a checkpoint, as a KV cache sent whole, is at most a request's KV cache at its last step (12 bytes, the KV cache's
	// bytes: Snapshot). A step has a token (decoding) or a chunk of the prompt, at most Tm
	int requests = 0, Tm = 1;
	for (const auto &[k, r] : refs) {
		const int32_t last = r.last();
		t.checkpoint = std::max(t.checkpoint, 12 + sim.kv_cache_bytes(r.steps.pos(last) + r.steps.T(last)));
		for (int32_t i = 0; i < r.steps.M(); i++)
			Tm = std::max(Tm, r.steps.T(i));
		requests++;
	}
	// b bytes from a node to another leave the sender's link up, cross the network in its delay and the most jitter,
	// and come in through the receiver's link down; also behind a copy on the sender's link up and one on the
	// receiver's link down for each of the other k - 1 nodes that may want the same of the sender at the same time.
	// The sender's core sends the first of their datagrams, the receiver's takes the last in
	// (SimulationConfig::device); the rest go as the links take them, or each as the slower core does it
	const double up = net.cfg.up_mbit * 1e6, down = net.cfg.down_mbit * 1e6;
	const double delay_s = (net.cfg.delay_ms + 2 * net.cfg.jitter_ms) / 1e3;
	const CoreCosts &core = sim.host.device.core;
	const double datagram_ns = (link.datagram_max + sizeof(MsgHeader)) * 8 / std::min(up, down) * 1e9;
	const double core_over = std::max(0.0, (double)std::max(core.in, core.out) - datagram_ns);	// a datagram's
	auto cross = [&](double b, int k) {
		const double bits = (b + sizeof(MsgHeader)) * 8;
		const double rest = std::max(0.0, std::ceil(b / link.datagram_max) - 1);
		return s_ns(delay_s + k * (bits / up + bits / down)) + core.out + core.in + (uint64_t)(rest * core_over);
	};
	const int per_shard = (layout.N + layout.S - 1) / layout.S, per_stage = (layout.N + layout.G - 1) / layout.G;
	// a question and its answer, each a datagram of a packet, lost at random or late (as good as lost while
	// it is late): asked again until both come, as often as it takes but for a chance in a million
	const double fail = 1 - (1 - net.cfg.loss) * (1 - net.cfg.loss) * (1 - net.cfg.late) * (1 - net.cfg.late);
	for (double p = fail; fail < 1 && p > 1e-6; p *= fail)
		t.tries++;
	// find: a node silent for failure_timeout_ms has failed; one not heard from for two poll periods is asked through
	// others; what is asked and does not come is asked again after ask_after_ms and the value's trip, and a
	// record not had comes the next poll period
	t.find = ms_ns(s.failure_timeout_ms + 2 * s.poll_ms) + t.tries * ms_ns(s.poll_ms + s.ask_after_ms + s.trip_ms);
	// read: a storage does one thing at a time. It ends what it is doing (a write, of a checkpoint at most),
	// then the reads asked before (one a request for each shard it gives checkpoints of, The locations: those it stores
	// by the layout, the one it is on, and every shard its storage holds a checkpoint of now, wherever it got it), then
	// this one; each its latency and its bytes at its rate. No checkpoints, none read
	size_t gives = 1;
	for (int n = 0; n < layout.N; n++) {
		std::set<int> qs(layout.stores[n].begin(), layout.stores[n].end());
		for (const auto &[key, v] : nodes[n].store.flash)
			qs.insert(std::get<1>(key));
		for (const auto &[key, v] : nodes[n].store.unwritten)
			qs.insert(std::get<1>(key));
		gives = std::max(gives, qs.size() + 1);
	}
	t.ops = 1 + requests * (int)gives;
	t.snapshot = (uint64_t)(2.0 * (double)t.checkpoint / host.device.gbs);	// the device's memory, as the runtime charges it
	if (host.device.storage.on() && s.checkpoint_every > 0)
		t.read = host.device.storage.ns(t.ops, t.ops * t.checkpoint);
	// a step of T tokens, what a node's link down takes at most: its input and its all-reduces' partial sums, pushed
	// whole within its tensor-parallel group, or in slices (device::allreduce_in_slices, of what is added after a node's own
	// bytes): then a slice of each other rank's partial sum and each other slice of the sum, its own bytes before it; a
	// value of one datagram datagram_copies times. (A hot standby takes each sum whole instead, one partial sum's
	// bytes: less.) With a handoff (SimulationEnvironment::hands_in), the stage before's partial sums of it besides, from
	// each of its ranks (all added: no own bytes), or in slices the slice of this node's rank of each and each other
	// slice of the sum.
	const int ar = sim.n_allreduces(layout.shard(layout.G - 1, 0), true);
	const bool handoff = sim.hands_in(layout.G - 1);	// every stage after the first takes one, then
	auto partial = [&](int T) { return (double)host.model.partial_bytes * T; };
	auto own = [&](int T) { return (double)std::min(host.model.own_bytes, host.model.partial_bytes) * T; };
	auto slice = [&](int T) { return (partial(T) - own(T)) / layout.P; };
	auto input = [&](int T) { return (double)sim.handed_bytes() * T; };
	auto sliced = [&](int T) { return device::allreduce_in_slices(link, set.delivery(), layout.P, (size_t)partial(T), (size_t)own(T)); };
	auto handoff_sliced = [&](int T) { return device::allreduce_in_slices(link, set.delivery(), layout.P, (size_t)partial(T), 0, true); };
	auto copied = [&](double b) { return (b <= link.datagram_max ? std::max(1, s.datagram_copies) : 1) * b; };
	auto handoff_in = [&](int T) {
		if (!handoff)
			return 0.0;
		const double a = partial(T) / layout.P;
		return handoff_sliced(T) ? layout.P * copied(a) + (layout.P - 1) * copied(a) : layout.P * copied(partial(T));
	};
	auto values = [&](int T) {
		const double a = slice(T), sum = own(T) + a;
		return input(T) + ar * (layout.P - 1) * (sliced(T) ? copied(a) + copied(sum) : copied(partial(T))) + handoff_in(T);
	};
	// pulls: a step's values that did not come (their push lost, or sent while a node had failed or cut off). Of
	// each, after its push's time, nothing come: it is asked about after its wait (missing_timeout_ms for an all-reduce's
	// partial sum, ask_after_ms for the input), a datagram, and the answer, a datagram (larger than one, the value
	// is not in it: the record of a node that has it); once nothing has come for missing_timeout_ms its pieces are
	// pulled from that node, a datagram, and come. (Pieces of it lost, others come, are pulled by piece: sooner.) In
	// slices, an all-reduce's two in turn: a slice of a partial sum, then a slice of the sum. The head's partial sum of
	// a node of another stage, its input lost: pulled by its partner, which has the node pull the input; then the
	// partner's partial sum, pulled by the last stage (its own bests and those of the shards whose partner it is)
	const int served = (layout.G - 1 + layout.P - 1) / layout.P;	// the most stages a shard is the partner of
	auto pull = [&](uint64_t wait, double b) { return 2 * cross(b, 1) + wait + ms_ns(s.missing_timeout_ms) + 3 * cross(link.datagram_max, 1); };
	auto pulls = [&](int T) {
		const uint64_t q = ms_ns(s.missing_timeout_ms);
		const uint64_t a = sliced(T) ? pull(q, slice(T)) + pull(q, own(T) + slice(T)) : pull(q, partial(T));
		const uint64_t h = !handoff ? 0 : handoff_sliced(T) ? 2 * pull(q, partial(T) / layout.P) : pull(q, partial(T));
		return ar * a + h + pull(ms_ns(s.ask_after_ms), input(T)) +
		       (layout.G > 1 ? pull(q, 8) + pull(0, (double)host.model.head_in_bytes) + pull(q, 8.0 * (1 + layout.P * served)) : 0);
	};
	// step: its stretches of compute (SimulationEnvironment::stretch_ns), the head's all-reduce's included, on the slowest node, after a step
	// of each other request (one CPU; theirs taken as chunks), a snapshot and its rows of the tables; its values
	// over the links, a compute side's answer for each stretch; its all-reduces in slices, each a trip more and an
	// answer more (the slices' sums, added, go after the slices); with datagrams lost or late, every one of its
	// values pulled (far more than are lost)
	double slowest = 1;
	for (double x : slow)
		slowest = std::max(slowest, x);
	auto compute = [&](int T) { return sim.stretch_ns(T) / 1e9 * (ar + 1) * slowest; };
	// the head, of a step whose head runs, with more than one stage: the last stage's input to it to each other stage
	// from its partner (to each of their nodes), a shard's rows on the slowest node, each such stage's shards' bests back
	// to its partner, the partners' partial sums to the last stage, an answer each
	const uint64_t head = layout.G > 1 ? s_ns(host.model.head_ms / 1e3 * slowest) + cross((double)host.model.head_in_bytes, served * per_stage) +
						  cross(8.0, layout.P * served) + cross(8.0 * (1 + layout.P * served), layout.P - 1) +
						  3 * ms_ns(host.model.cb_ms)
					: 0;
	// a node of stage 0 that does not hold the tables has a step's rows first: a question and its answer a table
	// (FakeCompute::rows_ns)
	auto rows = [&](int T) {
		return cross(12 + 4.0 * T * host.model.rows_embd, 1) + cross(8 + (double)T * host.model.rows_embd * host.model.row_embd_bytes, 1) +
		       cross(12 + 4.0 * T * host.model.rows_ple, 1) + cross(8 + (double)T * host.model.rows_ple * host.model.row_ple_bytes, 1);
	};
	// what a node pushes in a step of T tokens, bytes, at most: its partial sums to its group's node of each other rank,
	// or in slices a slice to each of them and its slice of the sum, its own bytes before it (a value of one datagram
	// datagram_copies times, at most from this node: its shard's only node in groups); each sum whole to its shard's hot standbys; what the stage hands on to each
	// node of the next stage's shard (the one node of its shard in a group); with a handoff, its partial sum of it to
	// the next stage's node of each rank (or a slice to each), and the slice of the stage before's sum it adds to its
	// group's node of each other rank, and the sum whole to its shard's hot standbys
	auto pushes = [&](int T) {
		const double a = slice(T), sum = own(T) + a, h = partial(T) / layout.P;
		const double hs = !handoff ? 0
				  : handoff_sliced(T) ? layout.P * copied(h) + (layout.P - 1) * copied(h)
						      : layout.P * copied(partial(T));
		return ar * ((layout.P - 1) * (sliced(T) ? copied(a) + copied(sum) : copied(partial(T))) + (per_shard - 1) * copied(partial(T))) +
		       hs + (handoff ? (per_shard - 1) * copied(partial(T)) : 0) + input(T) * per_shard;
	};
	// a step's compute waits behind the high work its core is charged meanwhile (device/core.h), at most: every datagram of
	// its values in, every one it pushes out, and the node's ticks for as long as it computes
	auto core_of = [&](int T) {
		return (uint64_t)(std::ceil(values(T) / link.datagram_max) * (double)core.in + std::ceil(pushes(T) / link.datagram_max) * (double)core.out +
				  compute(T) * (double)core.per_s);
	};
	auto step = [&](int T) {
		uint64_t x = s_ns(compute(T) + (requests - 1) * compute(Tm)) + core_of(T) + (uint64_t)(requests - 1) * core_of(Tm) + t.snapshot +
			     rows(T) + head + cross(values(T), per_stage) + (ar + 1 + handoff) * ms_ns(host.model.cb_ms) +
			     (sliced(T) ? ar * (cross(0, 1) + ms_ns(host.model.cb_ms)) : 0) +
			     (handoff && handoff_sliced(T) ? cross(0, 1) + ms_ns(host.model.cb_ms) : 0);
		return x + (net.cfg.loss > 0 || net.cfg.late > 0 ? pulls(T) : 0);
	};
	t.pulls = pulls(Tm);
	t.step = step(Tm);
	t.decode = step(1);
	// get: a node without a KV cache has one from a checkpoint (read), or from a node of its shard (a snapshot);
	// then its bytes come over the links (wanted at once by the nodes of every shard its location gives checkpoints of), and the
	// compute side takes it. A checkpoint's pieces leave the giver's link up only once what else it sends has
	// left it (In flight): they wait behind the values the giver pushes meanwhile (pushes, the most a node pushes
	// being as the one node of its shard), a step's at most once a step's compute, and behind one step's of them
	// when they begin
	auto pushed = [&](int T) {	// on the link up, seconds
		const double b = pushes(T);
		return (b + std::ceil(b / link.datagram_max) * sizeof(MsgHeader)) * 8 / up;
	};
	double behind_values = 0, most = 0;	// the share of the time the values take, a step's
	for (int T : { 1, Tm }) {
		if (compute(T) > 0)
			behind_values = std::max(behind_values, pushed(T) / compute(T));
		most = std::max(most, pushed(T));
	}
	const uint64_t in = cross((double)t.checkpoint, (int)gives * per_shard);
	t.get_read = t.read + in + (uint64_t)((double)in * behind_values);
	t.get_node = t.snapshot + in + (uint64_t)((double)in * behind_values);
	t.get = std::max(t.get_read, t.get_node) + s_ns(most) + ms_ns(host.model.cb_ms);
	// can_progress: found, got, a step's values pulled (those sent while a fault lasted; asked again as a question
	// is), and the steps computed again before the last stage is further on: those since the KV cache got (at
	// most retention_chunks of the prompt and retention_steps decoding: beyond, the values they need are gone, and the
	// chain is broken, not whole) and one on each stage after
	t.can_progress = t.find + t.get + t.tries * t.pulls + (uint64_t)(s.retention_chunks + layout.G) * t.step + (uint64_t)s.retention_steps * t.decode;
	// broken: found (a shard gone), a node assigned to it (its shard read from storage, or fetched and read as
	// it comes), seen to hold nothing, and the checkpoint the nodes that wait on it wait for got (one being read
	// says its KV cache able to progress meanwhile, and a node that needs its values does not find its lost value before it has it)
	t.broken = t.find + ms_ns(std::max(host.model.fetch_ms, host.model.load_ms)) + t.get;
	// The other checks' times. tick: what is due is done at the protocol's next tick. trip: a datagram (a
	// record, a question, an answer, a poll) from an endpoint to another: across the network, behind what was sent
	// before it on its path, and behind what may be on its sender's link up and its receiver's link down at once: on
	// both, each request's step's values for each node of a stage (as step); on the link up, the pieces of checkpoints
	// and KV caches it lets go at once (Uplink::pace: a millisecond of the link, and the piece that crosses its end);
	// on the link down, those it lets be asked and not come (Downlink::window: a round trip with nothing queued, and a
	// millisecond, of the link down). Its bulk pieces wait behind its values in the protocol, not on the links
	t.tick = ms_ns(s.tick_ms);
	auto behind = [&](double bytes) { return s_ns(bytes * 8 / up + bytes * 8 / down); };
	const double copies = (double)gives * per_shard * (t.checkpoint + sizeof(MsgHeader));
	// a path's datagrams keep their order: one comes no sooner than what was sent before it on its path, which
	// the network carries as one message of a datagram or a bundle of a value's pieces (FakeNetwork::bundle_bytes bytes, a
	// header each piece but the first) at most
	const double bundle = std::max<double>(link.datagram_max, FakeNetwork::bundle_bytes + (std::ceil((double)FakeNetwork::bundle_bytes / link.datagram_max) - 1) * sizeof(MsgHeader));
	const double piece = link.datagram_max + sizeof(MsgHeader), step_values = (double)requests * per_stage * (values(Tm) + sizeof(MsgHeader));
	const double bulk_up = up / 8e3 + piece;
	const double bulk_down = std::max<double>(link.burst_pieces(), (double)(2 * cross(link.datagram_max, 1) + ms_ns(1)) / (double)link.down_ns((uint64_t)link.datagram_max)) * piece;
	t.trip = cross(bundle, 1) + s_ns((step_values + bulk_up) * 8 / up + (step_values + bulk_down) * 8 / down);
	// heal: two endpoints that could not talk can again. A node that waited on the other hears its record
	// within a poll period and a tick, and the record's trip; asks again after ask_after_ms and a tick, the
	// question's and the answer's trips. A coordinator decides by the answers to the poll it sent a period and a
	// tick before: its decision is informed once that poll came to the node after it
	t.heal = ms_ns(2 * s.poll_ms + s.ask_after_ms) + 3 * t.tick + 3 * t.trip;
	// picture: a coordinator decides by the answers to the poll it sent a period and a tick before, and the
	// assignment it sends then takes two trips through a node; a node it can talk to again is in its picture
	// once the answer to its next poll has come, two trips after it was sent
	t.picture = ms_ns(s.poll_ms) + t.tick + 4 * t.trip;
	// pass: a request computed once from its start: its prompt's chunks through every stage, each a step
	// behind the one before, then each token through every stage, and behind each of its checkpoints' copies
	// (in the prompt after every checkpoint_every chunks, at its last step and every checkpoint_every tokens after)
	for (const auto &[k, r] : refs) {
		const uint64_t in_prompt = s.prompt_checkpoints && s.checkpoint_every > 0 ? (uint64_t)((r.steps.M() - 1) / s.checkpoint_every) : 0;
		const uint64_t checkpoints = s.checkpoint_every > 0 ? in_prompt + 1 + (uint64_t)(r.n_gen / s.checkpoint_every) : 0;
		t.pass = std::max(t.pass, (uint64_t)(r.steps.M() + layout.G) * t.step + (uint64_t)r.n_gen * (uint64_t)layout.G * t.decode +
						  checkpoints * behind(copies));
	}
	return t;
}

}	// namespace simulator
