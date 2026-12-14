// The simulation's own judge of a shard's chain: does any node on the shard get beyond where the shard is,
// in the run frozen as it is now? It shares no code with the protocol and takes none of its judgments: it
// reads facts only. Which nodes are on (the simulation's power), on which shard and whether it is loaded
// (the compute side's own load), how far each one's state is (the compute side's own position), which values
// and tokens each protocol holds (what is in its memory, not what it says of it), which checkpoints each
// storage holds, who reaches whom (the simulation's network; a question can go through a third node that
// both reach, as the relay feature does).
//
// A fixed point over steps. A node can do step i of its stage when it holds the state after step
// i - 1 and can get the step's input (stage 0: the prompt, or the token of step i - 1, and the step's rows of the
// tables: it holds them, or talks both ways with a node that holds them and runs; the others:
// what the stage before hands on), and, for every other shard of its stage, that shard's partial sums of step
// i: some node it reaches holds them, or some node on that shard that it reaches does the step too
// (the largest such set of nodes: those that lack a shard are taken out until none does). What a node
// does it then holds. A node takes the state of a node of its own shard that it reaches and that is
// farther on (state transfer), or a checkpoint of its shard farther on than its state (C6), from the
// attempt's start up to the farther of the common checkpoint told and the last stage's step in the attempt
// (as the last stage goes on, so does the bound): its own, or one that a node it reaches stores (any node:
// holders_give; without it a giver of the shard, on it or storing it by the layout: D2), whatever state it
// has (stuck_takes; without it only a node without a state). A checkpoint carries the tokens its taker had
// (D1: on the last stage the token of every generated step up to its own, or it is not taken whole; on the
// middle stages usually none), as its bytes say; the others are got as any token is. A node that has not the
// request, or has it in an older attempt, or has it in the attempt without a state (empty_checkpoint), starts
// from the empty state when the attempt starts from the beginning. Repeated until nothing changes. By when the
// protocol must have done what it can: Simulation::times, from the run's facts.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>

#include "simulator/simulation.h"

namespace {
// what a node holds of a request: shard q's partial sums of step i, what stage g hands on after step i,
// the token of step i, the request, shard q's partial sum of the head of step i (q of a stage before the last)
enum Kind { PART, HID, TOK, REQ, HEAD };
using Item = std::tuple<int, int, int32_t>;

// the steps whose tokens a checkpoint carries, from its bytes as the protocol packs a snapshot
// (protocol/msg.cpp: M, last, n_past and the number of tokens, int32 each, then a step and a token for each)
std::vector<int32_t> carried_tokens(const std::vector<char> &d)
{
	std::vector<int32_t> steps;
	int32_t head[4];
	if (d.size() < sizeof(head))
		return steps;
	memcpy(head, d.data(), sizeof(head));
	if (head[3] < 0 || (d.size() - sizeof(head)) / 8 < (size_t)head[3])
		return steps;
	for (int32_t j = 0; j < head[3]; j++) {
		int32_t st[2];
		memcpy(st, d.data() + sizeof(head) + 8 * (size_t)j, sizeof(st));
		if (st[1] != NO_TOKEN)
			steps.push_back(st[0]);
	}
	return steps;
}
}

// the step after which a compute side's state of the request is, by its position (-1: the empty state; -2: none)
int32_t Simulation::step_of(uint32_t req_id, int32_t n_past) const
{
	const Reference &ref = refs.at(req_id);
	if (n_past == 0)
		return -1;
	for (int32_t i = 0; i <= ref.last(); i++)
		if (ref.steps.pos(i) + ref.steps.T(i) == n_past)
			return i;
	return -2;
}

// C6's bound in an attempt, from facts: the farther of its start, the common checkpoint its clients told in it,
// and the last stage's step in it (a node of the last stage whose compute side holds a state of the attempt; a
// token made in the attempt that a node holds)
int32_t Simulation::bound(uint32_t req_id, uint64_t attempt) const
{
	int32_t b = attempt_start(attempt);
	for (const auto &cl : clients)
		if (cl.c && cl.c->req_id == req_id && cl.c->attempt == attempt)
			b = std::max(b, cl.c->common);
	for (int x = 0; x < lay.N; x++) {
		if (!running(x))
			continue;
		const NodeProtocol &k = *nodes[x].protocol;
		auto it = k.requests.find(req_id);
		if (it == k.requests.end() || it->second.attempt != attempt)
			continue;
		for (const auto &[i, y] : it->second.kept.ys)
			if (y.token != NO_TOKEN && y.made == attempt)
				b = std::max(b, i);
		const int q = on_shard(x);
		auto st = nodes[x].compute.states.find(req_id);
		if (q >= 0 && lay.last_stage(q) && st != nodes[x].compute.states.end())
			b = std::max(b, step_of(req_id, st->second.n_past));
	}
	return b;
}

// Who holds a usable state of a request in an attempt, as the protocol's rules have it, from facts only.
// A node on a shard (it runs, its shard read) holds the state its compute side holds of the attempt; or the
// empty state, when the attempt starts from the beginning and it holds it (it heard of the attempt while
// ready, or without a state: empty_checkpoint) or would take it on hearing of the attempt (R6: it has not the
// request, or has it in an older attempt). It can take its own checkpoint of the shard from the attempt's start
// on, written or not (C6); and one that another node stores (any: holders_give; else a giver of the shard, on it or
// storing it by the layout: D2), holding no state or any (stuck_takes), with the tokens it carries (D1): of the
// last stage only whole, with the token of every generated step up to its own. Bounded (C6): none past Simulation::bound;
// unbounded for the fixed point, whose bound rises with the last stage. Each checkpoint by its holder in order, as
// the storage has them (written, then not yet written). Who reaches whom is not asked here.
std::vector<Simulation::Held> Simulation::held(uint32_t req_id, uint64_t attempt, bool bounded) const
{
	std::vector<Held> out;
	const Reference &ref = refs.at(req_id);
	const RequestSteps &steps = ref.steps;
	const int32_t start = attempt_start(attempt), hi = bounded ? bound(req_id, attempt) : INT32_MAX;
	auto whole = [&](int q, int32_t step, const std::vector<char> &d) {
		if (!lay.last_stage(q) || step < steps.M() - 1)
			return true;
		const std::vector<int32_t> c = carried_tokens(d);
		const std::set<int32_t> has(c.begin(), c.end());
		for (int32_t i = steps.M() - 1; i <= step; i++)
			if (!has.count(i))
				return false;
		return true;
	};
	auto checkpoints = [&](int x, int y, int q, Held::Kind kind) {
		auto fits = [&](const auto &key, const std::vector<char> &d) {
			return std::get<0>(key) == req_id && std::get<1>(key) == q && std::get<2>(key) >= start && std::get<2>(key) <= hi &&
			       whole(q, std::get<2>(key), d);
		};
		for (const auto &[key, v] : nodes[y].store.flash)
			if (fits(key, v.first))
				out.push_back(Held{ kind, x, y, q, std::get<2>(key), &v.first });
		for (const auto &[key, v] : nodes[y].store.unwritten)
			if (fits(key, v.data))
				out.push_back(Held{ kind, x, y, q, std::get<2>(key), &v.data });
	};
	for (int x = 0; x < lay.N; x++) {
		const int q = on_shard(x);
		if (q < 0)
			continue;
		const NodeProtocol &k = *nodes[x].protocol;
		auto it = k.requests.find(req_id);
		auto st = nodes[x].compute.states.find(req_id);
		int32_t mine = -2;
		if (it != k.requests.end() && it->second.attempt == attempt) {
			if (st != nodes[x].compute.states.end())
				mine = step_of(req_id, st->second.n_past);
			else if (start < 0 && (it->second.state.held || set.empty_checkpoint))
				mine = -1;
		} else if (start < 0 && (it == k.requests.end() || it->second.attempt < attempt))
			mine = -1;
		if (mine >= -1)
			out.push_back(Held{ st != nodes[x].compute.states.end() && it != k.requests.end() && it->second.attempt == attempt ? Held::MEMORY : Held::EMPTY,
					    x, -1, q, mine, nullptr });
		for (int y = 0; y < lay.N; y++) {
			if (y == x)
				checkpoints(x, x, q, Held::OWN);
			else if ((mine < -1 || set.stuck_takes) && running(y) &&
				 (set.holders_give || lay.gives_checkpoint(y, nodes[y].compute.shard, q)))
				checkpoints(x, y, q, Held::GIVEN);
		}
	}
	return out;
}

Simulation::Reach Simulation::fixed_point(uint32_t req_id, uint64_t attempt) const
{
	const Reference &ref = refs.at(req_id);
	const RequestSteps &steps = ref.steps;
	const int M = steps.M();
	const int32_t last = ref.last();
	const int N = lay.N, S = lay.S;
	auto on = [&](int x) { return on_shard(x); };
	// who reaches whom, both running (FakeNet::reach_sets)
	const std::vector<std::vector<uint64_t>> reach_bits = net.reach_sets();
	auto reach_ = [&](int a, int b) { return running(a) && running(b) && (reach_bits[a][b / 64] >> (b % 64) & 1); };
	// the clients of the request: what they have, and the nodes that reach one of them (a node of stage 0
	// asks its client for the request and its tokens)
	std::vector<char> reaches_client(N, 0);
	size_t client_tokens = 0;
	for (size_t i = 0; i < clients.size(); i++)
		if (clients[i].c && clients[i].c->req_id == req_id) {
			client_tokens = std::max(client_tokens, clients[i].c->out.size());
			for (int x = 0; x < N; x++)
				reaches_client[x] = reaches_client[x] || (on(x) >= 0 && lay.first_stage(on(x)) && net.reach(x, lay.N + (int)i));
		}
	auto client_reached = [&](int x) { return reaches_client[x] != 0; };
	// the rows of the tables stage g reads, for node x: none read, held, or from a node that holds them
	// (runtime/rows.h: a connection, no relay)
	auto rows_reached = [&](int x, int g) {
		if (!lay.reads_tables(g) || lay.holds_tables(x, g))
			return true;
		for (int h = 0; h < N; h++)
			if (lay.holds_tables(h, g) && running(h) && net.conn(x, h))
				return true;
		return false;
	};
	auto allreduces = [&](int q, int32_t i) { return n_allreduces(q, steps.final(i)); };

	// the states held (Simulation::held): each node's own to begin with, and the checkpoints it can take, by holder;
	// C6's bound as the facts have it now (the farthest held counts within it), rising with the last stage's steps
	const std::vector<Held> hs = held(req_id, attempt, false);
	const int32_t bound0 = bound(req_id, attempt);
	std::vector<int32_t> done(N, -2);
	std::vector<std::vector<const Held *>> takes(N);
	Reach out;
	out.best.assign(S, -2);
	for (const Held &h : hs) {
		if (h.kind == Held::MEMORY || h.kind == Held::EMPTY)
			done[h.node] = h.step;
		else
			takes[h.node].push_back(&h);
		if (h.kind == Held::MEMORY || h.kind == Held::EMPTY || h.step <= bound0)
			out.best[h.shard] = std::max(out.best[h.shard], h.step);
	}
	std::map<Item, std::vector<int>> holders;
	for (int x = 0; x < N; x++) {
		if (!running(x))
			continue;
		const NodeProtocol &k = *nodes[x].protocol;
		auto it = k.requests.find(req_id);
		if (it == k.requests.end())
			continue;
		const RequestState &c = it->second;
		if (c.known.has_req)
			holders[{ REQ, 0, 0 }].push_back(x);
		std::map<std::pair<int, int32_t>, std::set<int>> partials;	// (shard, step) -> the all-reduces held
		for (const auto &[n, v] : c.kept.vals) {
			if (n.kind == V_HIDDEN)
				holders[{ HID, n.at, n.step }].push_back(x);
			else if (n.kind == V_PARTIAL && n.allreduce == HEAD_ALLREDUCE && !lay.last_stage(n.at))	// the head's, of
				holders[{ HEAD, n.at, n.step }].push_back(x);						// another stage
			else if (n.kind == V_PARTIAL) {
				partials[{ n.at, n.step }].insert(n.allreduce);
				if (n.allreduce == HEAD_ALLREDUCE)	// a partner's: made of the shards' whose partner it is
					for (int q : lay.head_served(n.at))
						holders[{ HEAD, q, n.step }].push_back(x);
			}
			else if (n.kind == V_SUM) {		// stands for every shard's partial sum of that all-reduce
				for (int kk = 0; kk < lay.P; kk++)
					partials[{ lay.shard(n.at, kk), n.step }].insert(n.allreduce);
				if (n.allreduce == HEAD_ALLREDUCE)
					for (int q = 0; q < S; q++)
						if (!lay.last_stage(q))
							holders[{ HEAD, q, n.step }].push_back(x);
			}
		}
		for (const auto &[qi, held] : partials)
			if ((int)held.size() >= allreduces(qi.first, qi.second))
				holders[{ PART, qi.first, qi.second }].push_back(x);
		for (const auto &[i, t] : c.kept.ys)
			if (t.token != NO_TOKEN)
				holders[{ TOK, 0, i }].push_back(x);
	}
	auto has = [&](int x, const Item &it) {
		auto h = holders.find(it);
		if (h != holders.end())
			for (int y : h->second)
				if (reach_(x, y))
					return true;
		return false;
	};
	auto give = [&](int x, const Item &it) {
		std::vector<int> &h = holders[it];
		if (std::find(h.begin(), h.end(), x) == h.end())
			h.push_back(x);
	};
	out.from.assign(S, -2);
	for (int x = 0; x < N; x++)
		if (on(x) >= 0)
			out.from[on(x)] = std::max(out.from[on(x)], done[x]);

	for (bool changed = true; changed;) {
		changed = false;
		int32_t hi = bound0;
		for (int x = 0; x < N; x++)
			if (on(x) >= 0 && lay.last_stage(on(x)))
				hi = std::max(hi, done[x]);
		// a farther state of its own shard, or a checkpoint within the bound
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
				if (set.state_transfer && on(y) == q)
					best = std::max(best, done[y]);
				for (size_t j = t0; j < t; j++)
					if (takes[x][j]->step > best && takes[x][j]->step <= hi) {
						best = takes[x][j]->step;
						for (int32_t i : carried_tokens(*takes[x][j]->data))
							give(x, { TOK, 0, i });
					}
			}
			if (best > done[x]) {
				done[x] = best;
				changed = true;
			}
		}
		// the steps
		for (int g = 0; g < lay.G; g++)
			for (int32_t i = 0; i <= last; i++) {
				std::vector<int> can;
				for (int x = 0; x < N; x++) {
					const int q = on(x);
					if (q < 0 || lay.stage(q) != g || done[x] != i - 1)
						continue;
					bool in;
					if (g > 0)
						in = has(x, { HID, g - 1, i });
					else if (i < M)
						in = has(x, { REQ, 0, 0 }) || client_reached(x);
					else
						in = has(x, { TOK, 0, i - 1 }) || (client_reached(x) && client_tokens > (size_t)(i - (M - 1) - 1));
					if (in && rows_reached(x, g))
						can.push_back(x);
				}
				// those that lack a shard's partial sums go; at the last stage, of a step whose head runs, those of
				// the head of the shards whose partner the node's shard is too: held, or made of no state by a node on
				// the shard it reaches (another shard's partner, which this one takes the partial sum of, goes if it
				// lacks its own). Unless the node has the step's token or reaches a node or client that has it: it
				// stands for the head's sum (a node with it runs the step without the head)
				for (bool out_ = true; out_ && !can.empty();) {
					out_ = false;
					for (size_t a = 0; a < can.size(); a++) {
						const int x = can[a];
						const bool head = g == lay.G - 1 && steps.final(i) && !has(x, { TOK, 0, i }) &&
								  !(client_reached(x) && client_tokens > (size_t)(i - (M - 1)));
						bool ok = true;
						for (int kk = 0; kk < lay.P && ok; kk++) {
							const int q2 = lay.shard(g, kk);
							if (q2 == on(x) || allreduces(q2, i) == 0 || has(x, { PART, q2, i }))
								continue;
							ok = false;
							for (int y : can)
								ok = ok || (on(y) == q2 && reach_(x, y));
						}
						for (int q2 : head ? lay.head_served(on(x)) : std::vector<int>{}) {
							if (!ok)
								break;
							if (has(x, { HEAD, q2, i }))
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
					give(x, { PART, on(x), i });
					if (!lay.last_stage(on(x)))
						give(x, { HID, g, i });
					else if (steps.final(i))
						give(x, { TOK, 0, i });
				}
			}
	}
	out.to.assign(S, -2);
	for (int x = 0; x < N; x++)
		if (on(x) >= 0)
			out.to[on(x)] = std::max(out.to[on(x)], done[x]);
	return out;
}

// The judge's times. The fixed point says what the frozen run can do, not when: these say by when, each
// the longest a legitimate way to it takes, from the run's facts: the protocol's periods as they are set, the
// links' delay and rate, the compute side's times, the storage's rate and time an operation, the sizes of
// what a node gets. A checkpoint is charged its storage's work and its read, and its bytes on the links; a
// state, its snapshot and its bytes. None is fixed, so they hold at any speed of the storage, the links and
// the compute side; with datagrams lost, a question is asked again as often as it takes but for a chance in
// a million (no time holds for every draw of a loss).
Simulation::Times Simulation::times() const
{
	const Settings &s = set;
	Times t;
	// sizes: a checkpoint is at most a request's state at its last step with every token it can carry (D1:
	// 16 bytes, 8 a token, the state's bytes); a state sent whole is a checkpoint less its tokens. A step has
	// a token (decoding) or a chunk of the prompt, at most Tm
	int requests = 0, Tm = 1;
	for (const auto &[k, r] : refs) {
		const int32_t last = r.last();
		t.checkpoint = std::max(t.checkpoint, 16 + 8 * (size_t)(last + 1) + state_bytes(r.steps.pos(last) + r.steps.T(last)));
		for (int32_t i = 0; i < r.steps.M(); i++)
			Tm = std::max(Tm, r.steps.T(i));
		requests++;
	}
	// b bytes from a node to another cross four links at most (up, the core's two, down), each its delay and
	// the bytes at the slower rate, longer by the jitter; also behind a copy on the sender's link up and one
	// on the receiver's link down for each of the other k - 1 nodes that may want the same of the sender at
	// the same time
	const double rate = std::min(net.cfg.rate_mbit, net.cfg.core_mbit) * 1e6;
	auto cross = [&](double b, int k) {
		const double bits = (b + sizeof(MsgHeader)) * 8;
		return s_ns((4 * (net.cfg.delay_ms / 1e3 + bits / rate) + 2 * (k - 1) * bits / (net.cfg.rate_mbit * 1e6)) * (1 + net.cfg.jitter));
	};
	const int per_shard = (lay.N + lay.S - 1) / lay.S, per_stage = (lay.N + lay.G - 1) / lay.G;
	// a question and its answer, each a datagram of a packet, lost at random or late (as good as lost while
	// it is late): asked again until both come, as often as it takes but for a chance in a million
	const double fail = 1 - (1 - net.cfg.loss) * (1 - net.cfg.loss) * (1 - net.cfg.late) * (1 - net.cfg.late);
	for (double p = fail; fail < 1 && p > 1e-6; p *= fail)
		t.tries++;
	// find: a node silent for gone_ms is gone; one not heard from for two poll periods is asked through
	// others; what is asked and does not come is asked again after wait_in_ms and the value's trip, and a
	// record not had comes the next poll period
	t.find = ms_ns(s.gone_ms + 2 * s.poll_ms) + t.tries * ms_ns(s.poll_ms + s.wait_in_ms + s.trip_ms);
	// read: a storage does one thing at a time. It ends what it is doing (a write, of a checkpoint at most),
	// then the reads asked before (one a request for each shard it gives checkpoints of, D2: those it stores by
	// the layout and the one it is on; with holders_give, also every shard its storage holds a checkpoint of
	// now, wherever it got it), then this one; each its latency and its bytes at its rate. No checkpoints, none
	// read
	size_t gives = 1;
	for (int n = 0; n < lay.N; n++) {
		std::set<int> qs(lay.stores[n].begin(), lay.stores[n].end());
		if (s.holders_give) {
			for (const auto &[key, v] : nodes[n].store.flash)
				qs.insert(std::get<1>(key));
			for (const auto &[key, v] : nodes[n].store.unwritten)
				qs.insert(std::get<1>(key));
		}
		gives = std::max(gives, qs.size() + 1);
	}
	t.ops = 1 + requests * (int)gives;
	t.snapshot = (uint64_t)(2.0 * (double)t.checkpoint / host.mem_gbs);	// the device's memory, as the runtime charges it
	if (host.storage.on() && s.checkpoint_every > 0)
		t.read = host.storage.ns(t.ops, t.ops * t.checkpoint);
	// a step of T tokens: its input and its all-reduces' partial sums, pushed whole to every node of a stage, or in
	// slices (allreduce_in_slices, of what is added after a node's own bytes): then a node's link down takes from each
	// of a shard's nodes that push a slice (two, as many as the shard has) a slice of each other shard's partial sum
	// and each other slice of the sum, its own bytes before it; a pusher's link up a slice for each node of the other
	// shards and its slice of the sum
	const int ar = n_allreduces(lay.shard(lay.G - 1, 0), true);
	auto partial = [&](int T) { return (double)host.partial_bytes * T; };
	auto own = [&](int T) { return (double)std::min(host.own_bytes, host.partial_bytes) * T; };
	auto slice = [&](int T) { return (partial(T) - own(T)) / lay.P; };
	auto input = [&](int T) { return (double)host.hidden_bytes * T; };
	auto sliced = [&](int T) { return allreduce_in_slices(lay, link, set, (size_t)partial(T), (size_t)own(T)); };
	auto values = [&](int T) {
		const int P = lay.P;
		const int copies = std::max(1, std::min(per_shard, std::max(s.pushers, 2)));
		const double a = slice(T), sum = own(T) + a;
		return input(T) + ar * (sliced(T) ? std::max(per_shard * (P - 1) * a + sum, copies * (P - 1) * (a + sum)) : (P - 1) * partial(T));
	};
	// pulls: a step's values that did not come (their push lost, or sent while a node was gone or cut off). Of
	// each, after its push's time, nothing come: it is asked about after its wait (quiet_ms for an all-reduce's
	// partial sum, wait_in_ms for the input), a datagram, and the answer, a datagram (larger than one, the value
	// is not in it: the record of a node that has it); once the link has been quiet for quiet_ms its pieces are
	// pulled from that node, a datagram, and come. (Pieces of it lost, others come, are pulled by piece: sooner.) In
	// slices, an all-reduce's two in turn: a slice of a partial sum, then a slice of the sum. The head's partial sum of
	// a node of another stage, its input lost: pulled by its partner, which has the node pull the input; then the
	// partner's partial sum, pulled by the last stage (its own bests and those of the shards whose partner it is)
	const int served = (lay.G - 1 + lay.P - 1) / lay.P;	// the most stages a shard is the partner of
	auto pull = [&](uint64_t wait, double b) { return 2 * cross(b, 1) + wait + ms_ns(s.quiet_ms) + 3 * cross(link.datagram_max, 1); };
	auto pulls = [&](int T) {
		const uint64_t q = ms_ns(s.quiet_ms);
		const uint64_t a = sliced(T) ? pull(q, slice(T)) + pull(q, own(T) + slice(T)) : pull(q, partial(T));
		return ar * a + pull(ms_ns(s.wait_in_ms), input(T)) +
		       (lay.G > 1 ? pull(q, 8) + pull(0, (double)host.head_in_bytes) + pull(q, 8.0 * (1 + lay.P * served)) : 0);
	};
	// step: its pieces (Simulation::piece_ns), the head's all-reduce's included, on the slowest node, after a step
	// of each other request (one CPU; theirs taken as chunks), a snapshot and its rows of the tables; its values
	// over the links, a compute side's answer for each piece; its all-reduces in slices, each a trip more and an
	// answer more (the slices' sums, added, go after the slices); with datagrams lost or late, every one of its
	// values pulled (far more than are lost)
	double slowest = 1;
	for (double x : slow)
		slowest = std::max(slowest, x);
	auto compute = [&](int T) { return piece_ns(T) / 1e9 * (ar + 1) * slowest; };
	// the head, of a step whose head runs, with more than one stage: the last stage's input to it to each other stage
	// from its partner (a multicast to each), a shard's rows on the slowest node, each such stage's shards' bests back
	// to its partner, the partners' partial sums to the last stage, an answer each
	const uint64_t head = lay.G > 1 ? s_ns(host.head_ms / 1e3 * slowest) + cross((double)host.head_in_bytes, 1) +
						  cross(8.0, lay.P * served) + cross(8.0 * (1 + lay.P * served), lay.P - 1) +
						  3 * ms_ns(host.cb_ms)
					: 0;
	// a node of stage 0 that does not hold the tables has a step's rows first: a question and its answer a table
	// (Simulation::rows_ns)
	auto rows = [&](int T) {
		return cross(12 + 4.0 * T * host.rows_embd, 1) + cross(8 + (double)T * host.rows_embd * host.row_embd_bytes, 1) +
		       cross(12 + 4.0 * T * host.rows_ple, 1) + cross(8 + (double)T * host.rows_ple * host.row_ple_bytes, 1);
	};
	auto step = [&](int T) {
		uint64_t x = s_ns(compute(T) + (requests - 1) * compute(Tm)) + t.snapshot + rows(T) + head +
			     cross(values(T), per_stage) + (ar + 1) * ms_ns(host.cb_ms) + (sliced(T) ? ar * (cross(0, 1) + ms_ns(host.cb_ms)) : 0);
		return x + (net.cfg.loss > 0 || net.cfg.late > 0 ? pulls(T) : 0);
	};
	t.pulls = pulls(Tm);
	t.step = step(Tm);
	t.decode = step(1);
	// get: a node without a state has one from a checkpoint (read), or from a node of its shard (a snapshot);
	// then its bytes come over the links (wanted at once by the nodes of every shard its holder gives checkpoints of), and the
	// compute side takes it. A checkpoint's pieces leave the giver's link up only once what else it sends has
	// left it (D3): they wait behind the values the giver pushes meanwhile, a step's at most once a step's
	// compute, the most a node pushes being as the one node of its shard (its partial sums to the stage, with a
	// copy to each node of it in another domain, or in slices a slice to each node of the other shards and its
	// slice of the sum, its own bytes before it, to the stage; what the stage hands on to each node of the next
	// stage's shard), and behind
	// one step's of them when they begin
	const bool several = lay.several_domains();
	auto pushed = [&](int T) {	// on the link up, seconds
		const double to_stage = 1 + (several ? per_stage - 1 : 0);
		const double b = ar * (sliced(T) ? per_shard * (lay.P - 1) * slice(T) + to_stage * (own(T) + slice(T)) : partial(T) * to_stage) +
				 input(T) * per_shard;
		return (b + std::ceil(b / link.datagram_max) * sizeof(MsgHeader)) * 8 / (net.cfg.rate_mbit * 1e6);
	};
	double behind_values = 0, most = 0;	// the share of the time the values take, a step's
	for (int T : { 1, Tm }) {
		if (compute(T) > 0)
			behind_values = std::max(behind_values, pushed(T) / compute(T));
		most = std::max(most, pushed(T));
	}
	// a node's state carries the values its giver keeps (transfer_values): of the steps kept, each all-reduce's sum, its own
	// latest partial sum and what its stage hands on (chunks_kept of the prompt's chunks, steps_kept tokens)
	const double kept = std::max((double)s.chunks_kept * ((ar + 1) * partial(Tm) + input(Tm)),
				     (double)s.steps_kept * ((ar + 1) * partial(1) + input(1)));
	const uint64_t read_in = cross((double)t.checkpoint, (int)gives * per_shard),
		       node_in = cross((double)t.checkpoint + kept, (int)gives * per_shard);
	t.get_read = t.read + read_in + (uint64_t)((double)read_in * behind_values);
	t.get_node = t.snapshot + node_in + (uint64_t)((double)node_in * behind_values);
	t.get = std::max(t.get_read, t.get_node) + s_ns(most) + ms_ns(host.cb_ms);
	// go_on: found, got, a step's values pulled (those sent while a fault lasted; asked again as a question
	// is), and the steps computed again before the last stage is further on: those since the state got (at
	// most chunks_kept of the prompt and steps_kept decoding: beyond, the values they need are gone, and the
	// chain is broken, not whole) and one on each stage after
	t.go_on = t.find + t.get + t.tries * t.pulls + (uint64_t)(s.chunks_kept + lay.G) * t.step + (uint64_t)s.steps_kept * t.decode;
	// broken: found (a shard gone), a node assigned to it (its shard read from storage, or fetched and read as
	// it comes), seen to hold nothing, and the checkpoint the nodes that wait on it wait for got (one being read
	// says its state usable meanwhile, C6, and a node that needs its values does not find its dead end before it
	// has it)
	t.broken = t.find + ms_ns(std::max(host.fetch_ms, host.load_ms)) + t.get;
	// The other checks' times. tick: what is due is done at the protocol's next tick. trip: a datagram (a
	// record, a question, an answer, a poll) from an endpoint to another: four links, behind what was sent
	// before it on its path, and behind what its sender may have queued on its link up and its receiver on
	// its link down at once: a checkpoint for each node of the shards a node gives checkpoints of (as get),
	// and each request's step's values for each node of a stage (as step)
	t.tick = ms_ns(s.tick_ms);
	auto behind = [&](double bytes) { return s_ns(2 * bytes * 8 / (net.cfg.rate_mbit * 1e6) * (1 + net.cfg.jitter)); };
	const double copies = (double)gives * per_shard * (t.checkpoint + sizeof(MsgHeader));
	// a path's datagrams keep their order: one comes no sooner than what was sent before it on its path, which
	// the network carries as one message of a datagram or a bundle of a value's pieces (FakeNet::BUNDLE bytes, a
	// header each piece but the first) at most
	const double bundle = std::max<double>(link.datagram_max, FakeNet::BUNDLE + (std::ceil((double)FakeNet::BUNDLE / link.datagram_max) - 1) * sizeof(MsgHeader));
	t.trip = cross(bundle, 1) + behind(copies + (double)requests * per_stage * (values(Tm) + sizeof(MsgHeader)));
	// heal: two endpoints that could not talk can again. A node that waited on the other hears its record
	// within a poll period and a tick, and the record's trip; asks again after wait_in_ms and a tick, the
	// question's and the answer's trips. A client decides by the answers to the poll it sent a period and a
	// tick before: its decision is informed once that poll came to the node after it
	t.heal = ms_ns(2 * s.poll_ms + s.wait_in_ms) + 3 * t.tick + 3 * t.trip;
	// picture: a client decides by the answers to the poll it sent a period and a tick before, and the
	// assignment it sends then takes two trips through a node; a node it can talk to again is in its picture
	// once the answer to its next poll has come, two trips after it was sent
	t.picture = ms_ns(s.poll_ms) + t.tick + 4 * t.trip;
	// pass: a request computed once from its start: its prompt's chunks through every stage, each a step
	// behind the one before, then each token through every stage, and behind each of its checkpoints' copies
	// (in the prompt after every chunks_kept chunks, at its last step and every checkpoint_every tokens after)
	for (const auto &[k, r] : refs) {
		const uint64_t in_prompt = s.prompt_checkpoints ? (uint64_t)((r.steps.M() - 1) / std::max(s.chunks_kept, 1)) : 0;
		const uint64_t checkpoints = s.checkpoint_every > 0 ? in_prompt + 1 + (uint64_t)(r.n_gen / s.checkpoint_every) : 0;
		t.pass = std::max(t.pass, (uint64_t)(r.steps.M() + lay.G) * t.step + (uint64_t)r.n_gen * (uint64_t)lay.G * t.decode +
						  checkpoints * behind(copies));
	}
	return t;
}

// Every second (the judge's times are seconds and more: a second later says the same). A request whose
// chain the fixed point cannot take to its last step on every shard is broken: its client must recompute
// it within Times::broken, counted from when the last fault began or ended, or a node last loaded a shard
// it is short of, unless it reaches no node.
// One whose chain is whole must go on: its progress (the farthest step of the last stage's shards)
// must move within Times::go_on of when it moved or the chain became whole, unless a fault began or ended
// in that time, or it is at the request's last step (nothing is left to do).
void Simulation::judge_tick()
{
	at(now + 1000000000ULL, [this] { judge_tick(); });
	if (!judge || frozen || stop_at >= 0)
		return;
	const Times tm = times();
	std::set<uint32_t> seen;
	for (size_t i = 0; i < clients.size(); i++) {
		const ClientProtocol *c = clients[i].c.get();
		if (!c || c->done() || !seen.insert(c->req_id).second)
			continue;
		const int32_t last = refs.at(c->req_id).last();
		const Reach fp = fixed_point(c->req_id, c->attempt);
		bool whole = true;
		int64_t progress = -1;
		for (int q = 0; q < lay.S; q++) {
			whole = whole && fp.to[q] == last;
			if (lay.last_stage(q))
				progress = std::max<int64_t>(progress, fp.from[q]);
		}
		Watch &w = watch[c->req_id];
		if (c->attempt != w.attempt) {
			w = Watch{};
			w.attempt = c->attempt;
			w.moved_at = now;
		}
		// with n_pre a request not yet given its first token may wait while one before it (by key,
		// then id) is unfinished; the first of them all never may, so all go on in turn
		bool may_wait = false;
		for (size_t j = 0; j < clients.size() && set.n_pre > 0 && c->out.empty() && !may_wait; j++) {
			const ClientProtocol *o = clients[j].c.get();
			may_wait = o && !o->done() && o->req_id != c->req_id &&
				   (o->req.key != c->req.key ? o->req.key < c->req.key : o->req_id < c->req_id);
		}
		if (progress != w.progress || may_wait) {
			w.progress = progress;
			w.moved_at = now;
		}
		bool reaches = false;
		for (int x = 0; x < lay.N && !reaches; x++)
			reaches = net.reachable(lay.N + (int)i, x);
		char buf[200];
		if (whole && (w.broken_since || !w.whole_since))
			w.whole_since = now;
		if (whole)
			w.broken_since = 0;
		else if (!w.broken_since)
			w.broken_since = now;
		for (int x = 0; x < lay.N && !whole; x++)	// a shard it is short of being assigned: the time runs
			if (running(x) && nodes[x].compute.loading && fp.to[nodes[x].compute.shard] != last)
				w.assigning = now;		// from when the last read ends (a failed fetch is tried again)
		const uint64_t since = std::max({ w.broken_since, last_fault, w.assigning });	// broken, and the run as it is
		if (!whole && reaches && now - since >= tm.broken && !w.told) {
			std::string short_of;
			for (int q = 0; q < lay.S; q++)
				if (fp.to[q] != last)
					short_of += " " + std::to_string(q) + ":" + std::to_string(fp.from[q]) + "->" + std::to_string(fp.to[q]);
			snprintf(buf, sizeof(buf), "at %.3f request %u: its chain broken for %.0f s (the simulation's judge), no recomputation;%s",
				 now / 1e9, c->req_id, (now - since) / 1e9, short_of.c_str());
			stalls.push_back(buf);
			note(buf);
			w.told = true;
		}
		if (whole && progress < last && now - std::max(w.moved_at, w.whole_since) >= tm.go_on && now - last_fault >= tm.go_on &&
		    !w.told) {
			snprintf(buf, sizeof(buf), "at %.3f request %u: its chain whole (the simulation's judge), no progress for %.0f s",
				 now / 1e9, c->req_id, (now - std::max(w.moved_at, w.whole_since)) / 1e9);
			stalls.push_back(buf);
			note(buf);
			w.told = true;
		}
	}
}
